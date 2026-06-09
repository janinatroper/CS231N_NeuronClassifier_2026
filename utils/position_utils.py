"""
position_utils.py — Standalone position vector utility for neuron classification.

Loads synapse centroid CSVs and returns normalized 6-dim position vectors
that can be concatenated to any shape-based model (PointCloud, CNN, etc.).

Position vector layout:
    [post_x_norm, post_y_norm, post_z_norm,  ← input synapse centroid (where neuron receives)
      pre_x_norm,  pre_y_norm,  pre_z_norm]  ← output synapse centroid (where neuron sends)

Usage:
    from position_utils import PositionEncoder

    # neuPrint
    enc = PositionEncoder('neuprint_synapse_positions.csv', dataset='neuprint')
    pos = enc.get(body_id=46214)          # numpy (6,)
    batch = enc.get_batch([46214, 12345]) # numpy (N, 6)

    # FlyWire
    enc = PositionEncoder('flywire_synapse_positions.csv', dataset='flywire')
    pos = enc.get(root_id=720575940621039145)

    # PyTorch tensor (for training loop)
    import torch
    pos_t = torch.tensor(batch).float()   # (N, 6)
"""

import numpy as np
import pandas as pd


# ── Normalization stats ────────────────────────────────────────────────────────
# Computed from the full neuPrint / FlyWire optic lobe datasets.
# Applied as: norm = (value - mean) / scale   (z-score per axis)

_STATS = {
    'neuprint': {
        # coordinates in nanometres (neuPrint hemibrain space)
        'id_col':     'body_id',
        'post_mean':  np.array([17922.0, 33887.1, 33564.4], dtype=np.float32),
        'post_scale': np.array([ 5144.7,  8826.7,  3919.1], dtype=np.float32),
        'pre_mean':   np.array([19403.6, 33397.9, 34772.9], dtype=np.float32),
        'pre_scale':  np.array([ 5180.9,  8326.1,  4005.2], dtype=np.float32),
    },
    'flywire': {
        # coordinates in 4 nm voxel units (FlyWire FAFB space)
        'id_col':     'root_id',
        'post_mean':  np.array([523187.6, 274213.4, 182816.0], dtype=np.float32),
        'post_scale': np.array([246446.3,  56003.4,  35212.9], dtype=np.float32),
        'pre_mean':   np.array([523246.5, 271822.6, 188334.8], dtype=np.float32),
        'pre_scale':  np.array([235586.6,  53328.2,  34010.0], dtype=np.float32),
    },
}

# Returned when a neuron is not found in the CSV (safe zero vector)
_ZERO = np.zeros(6, dtype=np.float32)


class PositionEncoder:
    """
    Loads a synapse positions CSV and returns normalized 6-dim position vectors.

    Parameters
    ----------
    csv_path : str
        Path to neuprint_synapse_positions.csv or flywire_synapse_positions.csv
    dataset  : str
        'neuprint' or 'flywire' — selects normalization stats and ID column
    """

    def __init__(self, csv_path: str, dataset: str):
        if dataset not in _STATS:
            raise ValueError(f"dataset must be 'neuprint' or 'flywire', got '{dataset}'")

        self.stats   = _STATS[dataset]
        self.id_col  = self.stats['id_col']
        self.dataset = dataset

        # Load CSV — key by neuron ID
        df = pd.read_csv(csv_path)
        if dataset == 'neuprint':
            df[self.id_col] = df[self.id_col].astype(int)
        else:
            df[self.id_col] = df[self.id_col].astype(str).str.strip()

        self.lookup = df.set_index(self.id_col).to_dict('index')
        print(f"[PositionEncoder] Loaded {len(self.lookup)} neurons "
              f"from '{csv_path}' (dataset={dataset})")

    def _normalize(self, row: dict) -> np.ndarray:
        """Normalize one row → 6-dim float32 vector."""
        post = np.array([row['post_x'], row['post_y'], row['post_z']], dtype=np.float32)
        pre  = np.array([row['pre_x'],  row['pre_y'],  row['pre_z']],  dtype=np.float32)

        post_norm = (post - self.stats['post_mean'])  / (self.stats['post_scale'] + 1e-8)
        pre_norm  = (pre  - self.stats['pre_mean'])   / (self.stats['pre_scale']  + 1e-8)

        return np.concatenate([post_norm, pre_norm])   # (6,)

    def get(self, neuron_id) -> np.ndarray:
        """
        Return normalized position vector for one neuron.

        Parameters
        ----------
        neuron_id : int (neuPrint body_id) or str (FlyWire root_id)

        Returns
        -------
        np.ndarray, shape (6,), dtype float32
            Zero vector if neuron not found in CSV.
        """
        key = int(neuron_id) if self.dataset == 'neuprint' else str(neuron_id)
        row = self.lookup.get(key)
        if row is None:
            return _ZERO.copy()
        return self._normalize(row)

    def get_batch(self, neuron_ids) -> np.ndarray:
        """
        Return normalized position vectors for a list of neurons.

        Parameters
        ----------
        neuron_ids : list of int or str

        Returns
        -------
        np.ndarray, shape (N, 6), dtype float32
            Rows with missing neurons are zero vectors.
        """
        return np.stack([self.get(nid) for nid in neuron_ids], axis=0)


# ── Quick test ─────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys

    csv  = sys.argv[1] if len(sys.argv) > 1 else 'neuprint_synapse_positions.csv'
    ds   = sys.argv[2] if len(sys.argv) > 2 else 'neuprint'

    enc  = PositionEncoder(csv, dataset=ds)

    # grab first 3 IDs from the CSV to demo
    demo_ids = list(enc.lookup.keys())[:3]
    batch    = enc.get_batch(demo_ids)

    print(f"\nExample position vectors (shape {batch.shape}):")
    for nid, vec in zip(demo_ids, batch):
        print(f"  {nid}: {np.round(vec, 3)}")
