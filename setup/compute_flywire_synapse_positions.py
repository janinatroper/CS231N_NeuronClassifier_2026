"""
Fetch pre/post synapse centroids for every FlyWire optic-lobe neuron.

Queries CAVE (FlyWire's connectome database) in batches and saves:
    flywire_synapse_positions.csv
        root_id, post_x, post_y, post_z, pre_x, pre_y, pre_z

Coordinates are in nanometres (FlyWire 4 nm voxel space).

Also prints normalization stats to paste into preprocessing.py.

Install dependency first (login node):
    pip install --user caveclient

Run once on the login node (needs internet + FlyWire token):
    python setup/compute_flywire_synapse_positions.py

Takes ~1-2 hours for the full dataset.

FlyWire token: https://global.daf-apis.com/auth/api/v1/token
Save it to flywire_token.txt in the repo root.
"""
import os
import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import caveclient
except ImportError:
    raise ImportError(
        "caveclient not installed. Run: pip install --user caveclient"
    )

TOKEN_FILE  = 'flywire_token.txt'
DATASTACK   = 'flywire_fafb_public'    # public FlyWire materialization
SYN_TABLE   = 'synapses_nt_v1'       # synapse annotation table
CSV_IN      = 'flywire_optic_lobe_neurons.csv'
CSV_OUT     = 'flywire_synapse_positions.csv'
BATCH_SIZE  = 50    # root_ids per query — reduce if timeouts occur


def read_token(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"FlyWire token not found: {path}\n"
            "Get your token from: https://global.daf-apis.com/auth/api/v1/token\n"
            "Save it to flywire_token.txt"
        )
    with open(path) as f:
        return f.read().strip()


def iter_batches(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def main():
    # ── Connect ───────────────────────────────────────────────────────────────
    token  = read_token(TOKEN_FILE)
    client = caveclient.CAVEclient(DATASTACK, auth_token=token)
    print(f"Connected to FlyWire CAVE | datastack: {DATASTACK}")
    print(f"Materialization version: {client.materialize.version}")

    # ── Load neuron list ──────────────────────────────────────────────────────
    df       = pd.read_csv(CSV_IN)
    root_ids = df['body_id'].astype(str).tolist()
    print(f"Fetching synapses for {len(root_ids)} neurons in batches of {BATCH_SIZE}...")

    # ── Query in batches ──────────────────────────────────────────────────────
    rows = []
    batches = list(iter_batches(root_ids, BATCH_SIZE))

    for batch in tqdm(batches, desc="batches"):
        batch_int = [int(r) for r in batch]

        try:
            # Pre-synaptic sites: this neuron is the sender
            # pre_pt_position is an array column — each cell is [x, y, z]
            pre_syns = client.materialize.query_table(
                SYN_TABLE,
                filter_in_dict={'pre_pt_root_id': batch_int},
                select_columns=['pre_pt_root_id', 'pre_pt_position'],
            )

            # Post-synaptic sites: this neuron is the receiver
            post_syns = client.materialize.query_table(
                SYN_TABLE,
                filter_in_dict={'post_pt_root_id': batch_int},
                select_columns=['post_pt_root_id', 'post_pt_position'],
            )
        except Exception as e:
            print(f"\n[WARN] Batch failed: {e} — skipping {len(batch)} neurons")
            continue

        for root_id in batch_int:
            # Pre-synaptic centroid (outputs)
            pre_rows = pre_syns[pre_syns['pre_pt_root_id'] == root_id]
            if len(pre_rows) > 0:
                # each cell in pre_pt_position is [x, y, z] — stack into (N, 3)
                pre_coords = np.vstack(pre_rows['pre_pt_position'].values)
                pre_cent   = pre_coords.mean(axis=0).astype(float)
            else:
                pre_cent = np.full(3, np.nan)

            # Post-synaptic centroid (inputs)
            post_rows = post_syns[post_syns['post_pt_root_id'] == root_id]
            if len(post_rows) > 0:
                post_coords = np.vstack(post_rows['post_pt_position'].values)
                post_cent   = post_coords.mean(axis=0).astype(float)
            else:
                post_cent = np.full(3, np.nan)

            rows.append({
                'root_id': root_id,
                'post_x': post_cent[0], 'post_y': post_cent[1], 'post_z': post_cent[2],
                'pre_x':  pre_cent[0],  'pre_y':  pre_cent[1],  'pre_z':  pre_cent[2],
            })

    # ── Save ──────────────────────────────────────────────────────────────────
    out = pd.DataFrame(rows)

    # Fill NaN centroids with column mean (neurons with no synapses in table)
    for col in ['post_x', 'post_y', 'post_z', 'pre_x', 'pre_y', 'pre_z']:
        out[col] = out[col].fillna(out[col].mean())

    out.to_csv(CSV_OUT, index=False)
    n_missing = len(root_ids) - len(out)
    print(f"\nSaved {len(out)} rows → {CSV_OUT}  ({n_missing} neurons missing)")

    # ── Print normalization stats to paste into preprocessing.py ──────────────
    post_mean  = out[['post_x', 'post_y', 'post_z']].mean().values
    post_scale = out[['post_x', 'post_y', 'post_z']].std().values
    pre_mean   = out[['pre_x',  'pre_y',  'pre_z']].mean().values
    pre_scale  = out[['pre_x',  'pre_y',  'pre_z']].std().values

    print("\n── Paste these into preprocessing.py ─────────────────────────────────")
    print(f"_FLYWIRE_POST_SYN_MEAN  = np.array([{post_mean[0]:.1f}, {post_mean[1]:.1f}, {post_mean[2]:.1f}], dtype=np.float32)")
    print(f"_FLYWIRE_POST_SYN_SCALE = np.array([{post_scale[0]:.1f}, {post_scale[1]:.1f}, {post_scale[2]:.1f}], dtype=np.float32)")
    print(f"_FLYWIRE_PRE_SYN_MEAN   = np.array([{pre_mean[0]:.1f}, {pre_mean[1]:.1f}, {pre_mean[2]:.1f}], dtype=np.float32)")
    print(f"_FLYWIRE_PRE_SYN_SCALE  = np.array([{pre_scale[0]:.1f}, {pre_scale[1]:.1f}, {pre_scale[2]:.1f}], dtype=np.float32)")
    print("──────────────────────────────────────────────────────────────────────")


if __name__ == '__main__':
    main()
