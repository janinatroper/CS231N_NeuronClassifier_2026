"""
Add soma_side (left/right) to flywire_optic_lobe_neurons.csv from CAVE.

Queries the FlyWire cell_info annotation table and joins on root_id.
Updates the CSV in-place, adding a 'soma_side' column ('left' or 'right').

Run on Sherlock (login node, needs internet + FlyWire token):
    python setup/add_soma_side.py

Requires flywire_token.txt in repo root.
"""
import os
import pandas as pd

try:
    import caveclient
except ImportError:
    raise ImportError("Run: pip install --user caveclient")

TOKEN_FILE = 'flywire_token.txt'
DATASTACK  = 'flywire_fafb_public'
CSV_PATH   = 'flywire_optic_lobe_neurons.csv'


def read_token(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"FlyWire token not found: {path}\n"
            "Get it from: https://global.daf-apis.com/auth/api/v1/token"
        )
    return open(path).read().strip()


def main():
    token  = read_token(TOKEN_FILE)
    client = caveclient.CAVEclient(DATASTACK, auth_token=token)
    print(f"Connected | mat version: {client.materialize.version}")

    # ── Load existing neuron CSV ──────────────────────────────────────────────
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} neurons from {CSV_PATH}")
    root_ids = df['body_id'].astype(str).tolist()

    # ── Find which table has soma_side ────────────────────────────────────────
    # Print available tables so we can confirm the right one
    tables = client.materialize.get_tables()
    cell_tables = [t for t in tables if 'cell' in t.lower() or 'neuron' in t.lower()
                   or 'optic' in t.lower() or 'type' in t.lower()]
    print(f"\nCandidate tables: {cell_tables}")
    print(f"All tables: {tables}\n")

    # ── Query cell_info for soma side ─────────────────────────────────────────
    # Try 'cell_info' first — standard FlyWire table with side/soma_side
    table_name = 'cell_info' if 'cell_info' in tables else tables[0]
    print(f"Querying table: {table_name}")

    info = client.materialize.query_table(table_name)
    print(f"Columns: {info.columns.tolist()}")
    print(f"Sample:\n{info.head(3)}\n")

    # ── Identify the side column ──────────────────────────────────────────────
    side_col = None
    for candidate in ['side', 'soma_side', 'hemisphere']:
        if candidate in info.columns:
            side_col = candidate
            break

    if side_col is None:
        print("[ERROR] Could not find a side/soma_side/hemisphere column.")
        print(f"Available columns: {info.columns.tolist()}")
        return

    print(f"Using column: '{side_col}'")
    print(f"Values: {info[side_col].value_counts().to_dict()}")

    # ── Identify the root_id column ───────────────────────────────────────────
    id_col = None
    for candidate in ['pt_root_id', 'root_id', 'id']:
        if candidate in info.columns:
            id_col = candidate
            break

    if id_col is None:
        print(f"[ERROR] No root_id column found. Columns: {info.columns.tolist()}")
        return

    print(f"Using ID column: '{id_col}'")

    # ── Build lookup: root_id → soma_side ────────────────────────────────────
    info[id_col] = info[id_col].astype(str)
    side_map = dict(zip(info[id_col], info[side_col]))

    # ── Join onto neuron CSV ──────────────────────────────────────────────────
    df['soma_side'] = df['body_id'].astype(str).map(side_map)

    n_found   = df['soma_side'].notna().sum()
    n_missing = df['soma_side'].isna().sum()
    print(f"\nMatched {n_found}/{len(df)} neurons")
    print(f"Missing: {n_missing}")
    print(f"Side counts:\n{df['soma_side'].value_counts()}")

    # ── Save ──────────────────────────────────────────────────────────────────
    df.to_csv(CSV_PATH, index=False)
    print(f"\nSaved updated CSV → {CSV_PATH}")
    print(f"Columns: {df.columns.tolist()}")


if __name__ == '__main__':
    main()
