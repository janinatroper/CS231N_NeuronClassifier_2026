"""
Computes position stats (mean, std) for terminal centroids and soma positions.
Handles both 6-col (neuprint) and 7-col (flywire) SWC formats automatically.

Run once per dataset, paste output into preprocessing.py:
    python compute_pos_stats.py --dataset neuprint   # neuPrint_optic_lobe_data
    python compute_pos_stats.py --dataset flywire    # flyWire_optic_lobe_data
    python compute_pos_stats.py --swc-dir /custom/path
"""
import argparse
import os
import sys
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import _read_swc, _leaf_xyz

_OAK_BASE = "/oak/stanford/groups/trc/data/Janina/MedullaClassifier"
DATASET_DIRS = {
    "neuprint": f"{_OAK_BASE}/neuPrint_optic_lobe_data/skeletons",  # 6-col, files in skeletons/
    "flywire":  f"{_OAK_BASE}/flyWire_optic_lobe_data",             # 7-col, files directly here
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["neuprint", "flywire"], default=None,
                   help="Use preset oak path for this dataset")
    p.add_argument("--swc-dir", default=None,
                   help="Override: custom path to skeleton directory")
    args = p.parse_args()

    if args.swc_dir:
        swc_dir = args.swc_dir
    elif args.dataset:
        swc_dir = DATASET_DIRS[args.dataset]
    else:
        p.error("Provide either --dataset or --swc-dir")

    print(f"Dataset  : {args.dataset or 'custom'}")
    print(f"Directory: {swc_dir}")

    swc_files = [f for f in os.listdir(swc_dir) if f.endswith('.swc')]
    print(f"Found {len(swc_files)} SWC files")

    term_centroids = []
    soma_centroids = []
    skipped = 0

    for fname in tqdm(swc_files, desc="Reading SWC files"):
        fpath = os.path.join(swc_dir, fname)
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
