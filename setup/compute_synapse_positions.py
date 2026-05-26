# -*- coding: utf-8 -*-
"""
Fetch pre/post synapse centroids for every neuPrint optic-lobe neuron.

Queries neuprint.janelia.org in batches and saves:
    neuprint_synapse_positions.csv
        body_id, post_x, post_y, post_z, pre_x, pre_y, pre_z

Also prints normalization stats to paste into preprocessing.py.

Run once on the login node (needs internet):
    python compute_synapse_positions.py

Takes ~30-60 min for 29k neurons.
"""
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from neuprint import Client, NeuronCriteria as NC, fetch_synapses

TOKEN_FILE  = 'token.txt'
SERVER      = 'neuprint.janelia.org'
DATASET     = 'optic-lobe:v1.1'
CSV_IN      = 'neuprint_optic_lobe_neurons.csv'
CSV_OUT     = 'neuprint_synapse_positions.csv'
BATCH_SIZE  = 100   # neurons per API call — lower if timeouts occur


def read_token(path='token.txt'):
    with open(path) as f:
        return f.read().strip()


def iter_batches(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def main():
    # ── Connect ───────────────────────────────────────────────────────────────
    token  = read_token(TOKEN_FILE)
    client = Client(SERVER, dataset=DATASET, token=token)
    print(f"Connected to {SERVER} | dataset: {DATASET}")

    # ── Load neuron list ──────────────────────────────────────────────────────
    df       = pd.read_csv(CSV_IN)
    body_ids = df['body_id'].astype(int).tolist()
    print(f"Fetching synapses for {len(body_ids)} neurons in batches of {BATCH_SIZE}...")

    # ── Query in batches ──────────────────────────────────────────────────────
    rows = []
    batches = list(iter_batches(body_ids, BATCH_SIZE))

    for batch in tqdm(batches, desc="batches"):
        try:
            syns = fetch_synapses(NC(bodyId=batch), client=client)
        except Exception as e:
            print(f"\n[WARN] Batch failed: {e} — skipping {len(batch)} neurons")
            continue

        if syns is None or len(syns) == 0:
            continue

        for body_id, grp in syns.groupby('bodyId'):
            pre  = grp[grp['type'] == 'pre'][['x', 'y', 'z']]
            post = grp[grp['type'] == 'post'][['x', 'y', 'z']]

            pre_cent  = pre.mean().values.astype(float)  if len(pre)  > 0 else np.full(3, np.nan)
            post_cent = post.mean().values.astype(float) if len(post) > 0 else np.full(3, np.nan)

            rows.append({
                'body_id': int(body_id),
                'post_x': post_cent[0], 'post_y': post_cent[1], 'post_z': post_cent[2],
                'pre_x':  pre_cent[0],  'pre_y':  pre_cent[1],  'pre_z':  pre_cent[2],
            })

    # ── Save ──────────────────────────────────────────────────────────────────
    out = pd.DataFrame(rows)

    # Fill any NaN centroids with the column mean (neurons with no synapses)
    for col in ['post_x', 'post_y', 'post_z', 'pre_x', 'pre_y', 'pre_z']:
        out[col] = out[col].fillna(out[col].mean())

    out.to_csv(CSV_OUT, index=False)
    n_missing = len(body_ids) - len(out)
    print(f"\nSaved {len(out)} rows → {CSV_OUT}  ({n_missing} neurons missing)")

    # ── Print normalization stats for preprocessing.py ────────────────────────
    post_mean  = out[['post_x', 'post_y', 'post_z']].mean().values
    post_scale = out[['post_x', 'post_y', 'post_z']].std().values
    pre_mean   = out[['pre_x',  'pre_y',  'pre_z']].mean().values
    pre_scale  = out[['pre_x',  'pre_y',  'pre_z']].std().values

    print("\n── Paste these into preprocessing.py ─────────────────────────────────")
    print(f"_NEUPRINT_POST_SYN_MEAN  = np.array([{post_mean[0]:.1f}, {post_mean[1]:.1f}, {post_mean[2]:.1f}], dtype=np.float32)")
    print(f"_NEUPRINT_POST_SYN_SCALE = np.array([{post_scale[0]:.1f}, {post_scale[1]:.1f}, {post_scale[2]:.1f}], dtype=np.float32)")
    print(f"_NEUPRINT_PRE_SYN_MEAN   = np.array([{pre_mean[0]:.1f}, {pre_mean[1]:.1f}, {pre_mean[2]:.1f}], dtype=np.float32)")
    print(f"_NEUPRINT_PRE_SYN_SCALE  = np.array([{pre_scale[0]:.1f}, {pre_scale[1]:.1f}, {pre_scale[2]:.1f}], dtype=np.float32)")
    print("──────────────────────────────────────────────────────────────────────")


if __name__ == '__main__':
    main()
