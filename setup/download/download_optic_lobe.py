"""
Download SWC skeletons from neuPrint optic-lobe:v1.0.1 in parallel.

Pipeline:
1. Query all neuron types and count neurons per type
2. Keep only types with >= MIN_PER_CLASS neurons (default: 100 to capture all thresholds)
3. Fetch ALL neurons from those types
4. Save ONLY SWC files
5. Compute stats: number of skeleton points per type

Run (download all neurons needed for any threshold experiment):
    python setup/download/download_optic_lobe.py --num-workers 8 --min-per-class 100

Run (original behaviour, >=300 only):
    python setup/download/download_optic_lobe.py --num-workers 8 --min-per-class 300
"""

import argparse
import multiprocessing as mp
import re
from pathlib import Path

import pandas as pd
from neuprint import Client, fetch_custom, fetch_skeleton

# Repo root = two levels up from setup/download/
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def sanitize_neuron_type(name: str) -> str:
    """Replace filesystem-unsafe characters so type names are safe in filenames."""
    return re.sub(r'[^A-Za-z0-9_\-]', '_', str(name))


# =========================
# CONFIG
# =========================

DATASET = "optic-lobe:v1.1"
SERVER = "neuprint.janelia.org"

_DEFAULT_WORKING_DIR = Path(
    "/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data"
)
# Set by main() after args are parsed; needed by multiprocessing workers
WORKING_DIR  = _DEFAULT_WORKING_DIR
SKELETON_DIR = WORKING_DIR / "skeletons"
MEDULLA_TYPES_CSV = REPO_ROOT / "medulla_neuron_list.csv"


# =========================
# QUERY: GET ALL NEURONS FOR SELECTED TYPES WITH >= 300 IN DATASET
# =========================

QUERY_ALL_FOR_TYPES = """
MATCH (n:Neuron)
WHERE exists(n.type) AND exists(n.pre)
AND n.type IN $types
RETURN n.type AS type, n.bodyId AS bodyId, n.pre AS pre_count
ORDER BY type, pre_count DESC
"""


# =========================
# TOKEN
# =========================

def _read_token() -> str:
    p = REPO_ROOT / "token.txt"
    return p.read_text().strip() if p.exists() else ""


def _make_client() -> Client:
    # /api/dbmeta/datasets returns 500 on this server, so pre-populate the
    # dataset cache to skip that validation call entirely.
    Client.DATASETS_CACHE[f"https://{SERVER}"] = {DATASET: {}}
    return Client(SERVER, dataset=DATASET, token=_read_token())


# =========================
# GLOBAL CLIENT (for multiprocessing)
# =========================

_NEUPRINT_CLIENT = None


def _init_worker():
    global _NEUPRINT_CLIENT
    _NEUPRINT_CLIENT = _make_client()


# =========================
# DOWNLOAD ONE NEURON
# =========================

def _download_one(row):
    cell_type, body_id = row
    body_id = int(body_id)

    safe_type = sanitize_neuron_type(cell_type)
    swc_path = SKELETON_DIR / f"{safe_type}_{body_id}.swc"

    if swc_path.exists():
        return body_id, "skipped", None

    try:
        skel = fetch_skeleton(body_id, heal=True)
        skel.to_csv(swc_path, sep=" ", index=False, header=False)
        return body_id, "ok", len(skel)

    except Exception as e:
        return body_id, "error", str(e)


# =========================
# MAIN
# =========================

def main():
    global WORKING_DIR, SKELETON_DIR

    p = argparse.ArgumentParser()
    p.add_argument("--num-workers",    type=int, default=8)
    p.add_argument("--min-per-class",  type=int, default=100,
                   help="Minimum neurons per type to download (default: 100). "
                        "Set to 100 to fetch all neurons needed for any threshold experiment.")
    p.add_argument("--out-dir",        default=None,
                   help="Root output directory (default: OAK path). "
                        "Skeletons saved to <out-dir>/skeletons/. "
                        "Use this if you don't have OAK access.")
    p.add_argument("--limit-types",    type=int, default=None,
                   help="limit number of types for debugging")
    p.add_argument("--limit-neurons",  type=int, default=None,
                   help="limit neurons total for debugging")
    args = p.parse_args()

    # Override OAK path if --out-dir is specified
    if args.out_dir is not None:
        WORKING_DIR  = Path(args.out_dir)
        SKELETON_DIR = WORKING_DIR / "skeletons"

    SKELETON_DIR.mkdir(parents=True, exist_ok=True)
    WORKING_DIR.mkdir(parents=True, exist_ok=True)

    client = _make_client()

    # =========================
    # STEP 1: LOAD MEDULLA TYPES AND FILTER TO >= MIN_PER_CLASS IN NEUPRINT
    # =========================
    min_count = args.min_per_class
    print(f"[step 1] loading medulla neuron types from medulla_neuron_list.csv ...")
    print(f"[step 1] min-per-class threshold: {min_count}")
    medulla_types = pd.read_csv(MEDULLA_TYPES_CSV, header=None)[0].tolist()
    print(f"[step 1] {len(medulla_types)} medulla types in CSV")

    types_literal = "[" + ", ".join(f'"{t}"' for t in medulla_types) + "]"
    counts_df = fetch_custom(f"""
        MATCH (n:Neuron)
        WHERE exists(n.type) AND n.type IN {types_literal}
        WITH n.type AS type, count(n) AS num_neurons
        WHERE num_neurons >= {min_count}
        RETURN type, num_neurons
        ORDER BY num_neurons DESC
    """, client=client)

    types = counts_df["type"].tolist()
    print(f"[step 1] {len(types)} types have >= {min_count} neurons in neuPrint")
    for _, row in counts_df.iterrows():
        print(f"  {row['type']}: {row['num_neurons']} neurons")

    if args.limit_types:
        types = types[:args.limit_types]

    print(f"[step 1] downloading {len(types)} types")

    # =========================
    # STEP 2: FETCH ALL NEURONS IN THOSE TYPES
    # =========================
    print("[step 2] fetching all neurons for selected types...")

    types_literal = "[" + ", ".join(f'"{t}"' for t in types) + "]"
    results = fetch_custom(
        QUERY_ALL_FOR_TYPES.replace("$types", types_literal),
        client=client,
    )

    if args.limit_neurons:
        results = results.head(args.limit_neurons)

    print(f"[step 2] total neurons to download: {len(results)}")

    rows = list(zip(results["type"].tolist(), results["bodyId"].tolist()))

    # =========================
    # STEP 3: DOWNLOAD SWCs IN PARALLEL
    # =========================
    print(f"[step 3] downloading with {args.num_workers} workers...")

    counts = {"ok": 0, "skipped": 0, "error": 0}
    errors = []

    with mp.Pool(args.num_workers, initializer=_init_worker) as pool:
        for i, (body_id, status, payload) in enumerate(
            pool.imap_unordered(_download_one, rows, chunksize=4)
        ):
            counts[status] += 1
            if status == "error":
                errors.append((body_id, payload))

            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(rows)} {counts}")

    print(f"[done] {counts}")

    if errors:
        err_path = WORKING_DIR / "download_errors.txt"
        with err_path.open("w") as f:
            for bid, e in errors:
                f.write(f"{bid}\t{e}\n")
        print(f"[errors] {len(errors)} -> {err_path}")

    # =========================
    # STEP 4: COMPUTE STATS FROM SWC
    # =========================
    print("[step 4] computing per-type skeleton sizes...")

    type_counts = {}

    for cell_type, body_id in rows:
        safe_type = sanitize_neuron_type(cell_type)
        swc_path = SKELETON_DIR / f"{safe_type}_{body_id}.swc"

        if not swc_path.exists():
            continue

        try:
            # SWC has no header; each row = node
            df = pd.read_csv(swc_path, sep=" ", header=None)
            n_nodes = len(df)

            type_counts.setdefault(cell_type, [])
            type_counts[cell_type].append(n_nodes)

        except Exception as e:
            print(f"[warn] failed reading {swc_path}: {e}")

    # summarize
    summary = []
    for t, vals in type_counts.items():
        summary.append({
            "type": t,
            "num_neurons": len(vals),
            "avg_nodes": sum(vals) / len(vals),
            "min_nodes": min(vals),
            "max_nodes": max(vals),
        })

    summary_df = pd.DataFrame(summary).sort_values(
        by="num_neurons", ascending=False
    )

    out_path = WORKING_DIR / "optic_lobe_swc_stats.csv"
    summary_df.to_csv(out_path, index=False)

    print(f"[stats] wrote {out_path}")
    print(summary_df.head(10))


if __name__ == "__main__":
    main()