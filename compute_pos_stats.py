"""
Computes _POS_MEAN and _POS_SCALE for type-6 (endpoint) terminal centroids
across the entire SWC dataset. Run once on Sherlock, paste output into preprocessing.py.
"""
import numpy as np
import pandas as pd
import os
from tqdm import tqdm

import argparse
_p = argparse.ArgumentParser()
_p.add_argument("--swc-dir", default="swc_data")
_args = _p.parse_args()
SWC_DIR = _args.swc_dir

swc_files = [f for f in os.listdir(SWC_DIR) if f.endswith('.swc')]
print(f"Found {len(swc_files)} SWC files")

centroids = []
skipped = 0

for fname in tqdm(swc_files, desc="Reading SWC files"):
    fpath = os.path.join(SWC_DIR, fname)
    try:
        df = pd.read_csv(fpath, sep=r'\s+', comment='#', header=None, engine='c')
        if len(df.columns) < 7:
            skipped += 1
            continue

        endpoints = df[df.iloc[:, 1] == 6]
        if len(endpoints) > 0:
            xyz = endpoints.iloc[:, 2:5].values.astype(np.float32)
            centroids.append(np.mean(xyz, axis=0))
        else:
            # Fall back to soma (root node) if no type-6 nodes
            root = df[df.iloc[:, 6] == -1]
            if len(root) > 0:
                centroids.append(root.iloc[0, 2:5].values.astype(np.float32))
            else:
                skipped += 1
    except Exception:
        skipped += 1

centroids = np.array(centroids)
print(f"\nComputed centroids for {len(centroids)} neurons ({skipped} skipped)")

mean = centroids.mean(axis=0)
std  = centroids.std(axis=0)

print(f"\n_POS_MEAN  = np.array([{mean[0]:.1f}, {mean[1]:.1f}, {mean[2]:.1f}], dtype=np.float32)")
print(f"_POS_SCALE = np.array([{std[0]:.1f},  {std[1]:.1f},  {std[2]:.1f}], dtype=np.float32)")
print(f"\nPer-axis ranges in dataset:")
print(f"  x: [{centroids[:,0].min():.0f}, {centroids[:,0].max():.0f}]")
print(f"  y: [{centroids[:,1].min():.0f}, {centroids[:,1].max():.0f}]")
print(f"  z: [{centroids[:,2].min():.0f}, {centroids[:,2].max():.0f}]")
