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

    # ── Get all available tables ──────────────────────────────────────────────
    tables = client.materialize.get_tables()
    print(f"Available tables: {tables}\n")

    # ── Strategy 1: try neuron_information_v2 for explicit side label ─────────
    side_map = None
    if 'neuron_information_v2' in tables:
        print("Trying neuron_information_v2 for explicit side label...")
        info = client.materialize.query_table('neuron_information_v2')
        print(f"Columns: {info.columns.tolist()}")

        side_col = next((c for c in ['side', 'soma_side', 'hemisphere']
                         if c in info.columns), None)
        id_col   = next((c for c in ['pt_root_id', 'root_id']
                         if c in info.columns), None)

        if side_col and id_col:
            print(f"Found side column '{side_col}' | ID column '{id_col}'")
            print(f"Values: {info[side_col].value_counts().to_dict()}")
            info[id_col] = info[id_col].astype(str)
            side_map = dict(zip(info[id_col], info[side_col]))

    # ── Strategy 2: derive side from soma x-coordinate ───────────────────────
    # hierarchical_neuron_annotations has pt_position = [x, y, z] in 4nm voxels
    # FlyWire FAFB midline is at roughly x = 450,000 voxels
    # right optic lobe: x > 450000, left optic lobe: x < 450000
    if side_map is None:
        print("No explicit side column found — deriving from soma x-coordinate...")
        MIDLINE_X = 450000   # 4nm voxel units; FlyWire FAFB midline

        info = client.materialize.query_table('hierarchical_neuron_annotations')
        id_col = 'pt_root_id'
        info[id_col] = info[id_col].astype(str)

        # pt_position is a list [x, y, z] — extract x
        info['soma_x'] = info['pt_position'].apply(lambda p: p[0])
        info['soma_side'] = info['soma_x'].apply(
            lambda x: 'right' if x > MIDLINE_X else 'left'
        )

        print(f"Midline x threshold: {MIDLINE_X}")
        print(f"Side distribution: {info['soma_side'].value_counts().to_dict()}")
        side_map = dict(zip(info[id_col], info['soma_side']))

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
