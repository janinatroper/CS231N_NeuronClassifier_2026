"""
Computes position stats (mean, std) for terminal centroids and soma positions
across an SWC dataset. Handles both 6-col and 7-col SWC formats.

Run once on Sherlock, paste output into preprocessing.py:
    python compute_pos_stats.py --swc-dir /path/to/skeletons
"""
import argparse
import os
import sys
import numpy as np
from tqdm import tqdm

# Add repo root to path so we can import preprocessing
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import _read_swc, _leaf_xyz

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--swc-dir", default="swc_data")
    args = p.parse_args()

    swc_files = [f for f in os.listdir(args.swc_dir) if f.endswith('.swc')]
    print(f"Found {len(swc_files)} SWC files in {args.swc_dir}")

    term_centroids = []
    soma_centroids = []
    skipped = 0

    for fname in tqdm(swc_files, desc="Reading SWC files"):
        fpath = os.path.join(args.swc_dir, fname)
        try:
            xyz, parents, types = _read_swc(fpath)
            if len(xyz) == 0:
                skipped += 1
                continue

            # Terminal centroid
            endpoints = _leaf_xyz(xyz, parents, types)
            term_centroids.append(np.mean(endpoints, axis=0))

            # Soma (root node)
            root_mask = (parents == -1)
            if root_mask.any():
                soma_centroids.append(xyz[root_mask][0])
            else:
                skipped += 1

        except Exception:
            skipped += 1

    term_centroids = np.array(term_centroids)
    soma_centroids = np.array(soma_centroids)

    print(f"\nComputed stats for {len(term_centroids)} neurons ({skipped} skipped)")

    # Terminal stats
    t_mean = term_centroids.mean(axis=0)
    t_std  = term_centroids.std(axis=0)
    print(f"\n# ── paste into preprocessing.py ──────────────────────────")
    print(f"_OPTIC_TERM_MEAN  = np.array([{t_mean[0]:.1f}, {t_mean[1]:.1f}, {t_mean[2]:.1f}], dtype=np.float32)")
    print(f"_OPTIC_TERM_SCALE = np.array([{t_std[0]:.1f}, {t_std[1]:.1f}, {t_std[2]:.1f}], dtype=np.float32)")

    # Soma stats
    s_mean = soma_centroids.mean(axis=0)
    s_std  = soma_centroids.std(axis=0)
    print(f"_OPTIC_SOMA_MEAN  = np.array([{s_mean[0]:.1f}, {s_mean[1]:.1f}, {s_mean[2]:.1f}], dtype=np.float32)")
    print(f"_OPTIC_SOMA_SCALE = np.array([{s_std[0]:.1f}, {s_std[1]:.1f}, {s_std[2]:.1f}], dtype=np.float32)")

    print(f"\n# Per-axis coordinate ranges:")
    for label, arr in [("terminal", term_centroids), ("soma", soma_centroids)]:
        print(f"  {label}  x:[{arr[:,0].min():.0f}, {arr[:,0].max():.0f}]  "
              f"y:[{arr[:,1].min():.0f}, {arr[:,1].max():.0f}]  "
              f"z:[{arr[:,2].min():.0f}, {arr[:,2].max():.0f}]")

    # Also print GLOBAL_SPAN suggestion
    all_xyz = np.vstack([term_centroids, soma_centroids])
    suggested_span = np.percentile(
        np.abs(term_centroids - t_mean).max(axis=1), 95
    )
    print(f"\n# Suggested GLOBAL_SPAN (95th percentile neuron half-width): {suggested_span:.0f}")


if __name__ == "__main__":
    main()
