"""
Download SWC skeletons from neuPrint optic-lobe:v1.0.1 in parallel.

Pipeline:
1. Query all neuron types and count neurons per type
2. Keep only types with >= 300 neurons
3. Fetch ALL neurons from those types
4. Save ONLY SWC files
5. Compute stats: number of skeleton points per type

Run:
    python download/download_skeletons_optic_lobe.py --num-workers 8
"""

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neuprint import Client, fetch_custom, fetch_skeleton  # noqa: E402
from utils.utils import sanitize_neuron_type  # noqa: E402


# =========================
# CONFIG
# =========================

DATASET = "optic-lobe:v1.1"
SERVER = "neuprint.janelia.org"

WORKING_DIR = Path(
    "/oak/stanford/groups/trc/data/Janina/MedullaClassifier/optic_lobe_v1_1"
)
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
    p = argparse.ArgumentParser()
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--limit-types", type=int, default=None,
                   help="limit number of types for debugging")
    p.add_argument("--limit-neurons", type=int, default=None,
                   help="limit neurons total for debugging")
    args = p.parse_args()

    SKELETON_DIR.mkdir(parents=True, exist_ok=True)
    WORKING_DIR.mkdir(parents=True, exist_ok=True)

    client = _make_client()

    # =========================
    # STEP 1: LOAD MEDULLA TYPES AND FILTER TO >= 300 IN NEUPRINT
    # =========================
    # --- TEMPORARILY COMMENTED OUT for single-file test ---
    # print("[step 1] loading medulla neuron types from medulla_neuron_list.csv...")
    # medulla_types = pd.read_csv(MEDULLA_TYPES_CSV)["type"].tolist()
    # print(f"[step 1] {len(medulla_types)} medulla types in CSV")

    # # Check how many neurons each type has in neuPrint and keep only >= 300
    # counts_df = fetch_custom("""
    #     MATCH (n:Neuron)
    #     WHERE exists(n.type) AND n.type IN $types
    #     WITH n.type AS type, count(n) AS num_neurons
    #     WHERE num_neurons >= 300
    #     RETURN type, num_neurons
    #     ORDER BY num_neurons DESC
    # """, dict(types=medulla_types))

    # types = counts_df["type"].tolist()
    # print(f"[step 1] {len(types)} types have >= 300 neurons in neuPrint")
    # for _, row in counts_df.iterrows():
    #     print(f"  {row['type']}: {row['num_neurons']}")

    # if args.limit_types:
    #     types = types[:args.limit_types]

    # print(f"[step 1] downloading {len(types)} types")

    # =========================
    # STEP 2: FETCH ALL NEURONS IN THOSE TYPES
    # =========================
    # --- TEMPORARILY COMMENTED OUT for single-file test ---
    # print("[step 2] fetching all neurons for selected types...")

    # results = fetch_custom(
    #     QUERY_ALL_FOR_TYPES,
    #     dict(types=types)
    # )

    # if args.limit_neurons:
    #     results = results.head(args.limit_neurons)

    # print(f"[step 2] total neurons to download: {len(results)}")

    # rows = list(zip(results["type"].tolist(), results["bodyId"].tolist()))

    # --- TEMPORARY: download just 1 SWC file to test the pipeline ---
    # Mi1 is a canonical, abundant medulla neuron — good sanity check.
    # Replace the body ID below if you want to test a different neuron.
    print("[TEST MODE] Fetching 1 Mi1 body ID from dataset...")
    test_df = fetch_custom(
        "MATCH (n:Neuron) WHERE n.type = 'Mi1' RETURN n.bodyId AS bodyId LIMIT 1",
        client=client,
    )
    rows = [("Mi1", test_df["bodyId"].iloc[0])]
    print(f"[TEST MODE] Using body ID {rows[0][1]}")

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