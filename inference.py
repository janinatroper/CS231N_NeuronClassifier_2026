"""
inference.py — Run neuPrint-trained model(s) on FlyWire (or any) SWC skeletons.

Supports shape_only and shape_pos checkpoints. Auto-detects model type from checkpoint.

Position note for shape_pos on FlyWire:
  The neuPrint shape_pos model was trained on synapse centroids (pre + post).
  FlyWire inference uses soma + terminal-branch centroid as a proxy position
  (extracted from the SWC file, normalized by FlyWire dataset stats).
  The shape branch transfers cleanly; the position branch is an approximation.

Usage — run one model:
    python inference.py \\
        --checkpoint ~/Desktop/shape_only_final_model.pt \\
        --swc-dir /path/to/flywire/swcs \\
        --dataset flywire \\
        --out-dir ~/Desktop/fw_inference

Usage — run both models and compare:
    python inference.py \\
        --checkpoint ~/Desktop/shape_only_final_model.pt \\
                     ~/Desktop/shape_pos_final_model.pt \\
        --swc-dir /path/to/flywire/swcs \\
        --dataset flywire \\
        --type-csv visual_neuron_types.csv \\
        --out-dir ~/Desktop/fw_inference
"""
import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

# ── local imports ─────────────────────────────────────────────────────────────
from preprocessing import (preprocess_neuron,
                            extract_soma_position, extract_terminal_position,
                            extract_synapse_position,
                            GLOBAL_SPAN_NEUPRINT, GLOBAL_SPAN_FLYWIRE)
import model     as model_shape        # shape_only: Neuron3DCNN(voxels)
import model_pos as model_shapepos     # shape_pos:  Neuron3DCNN(voxels, pos)

DATASET_SPANS = {
    'neuprint': GLOBAL_SPAN_NEUPRINT,
    'flywire':  GLOBAL_SPAN_FLYWIRE,
}

# FlyWire midline flip: True because FlyWire has both hemispheres
DATASET_FLIP = {
    'neuprint': False,
    'flywire':  True,
}


# ─── load checkpoint ──────────────────────────────────────────────────────────

def load_model(checkpoint_path, device):
    """
    Load checkpoint, rebuild correct model class, return
    (model, class_names, model_type).
    """
    ckpt = torch.load(checkpoint_path, map_location=device)

    if not (isinstance(ckpt, dict) and 'model_state' in ckpt):
        raise ValueError(
            f"Unrecognised checkpoint format in {checkpoint_path}. "
            "Expected a dict with 'model_state' (saved by train_optic_lobe_cv.py)."
        )

    model_type  = ckpt.get('model_type', 'shape_only')
    num_classes = ckpt.get('num_classes')
    class_names = ckpt.get('class_names')

    if num_classes is None:
        raise ValueError(f"Checkpoint missing 'num_classes': {checkpoint_path}")

    if model_type == 'shape_pos':
        net = model_shapepos.Neuron3DCNN(num_classes=num_classes)
    else:
        net = model_shape.Neuron3DCNN(num_classes=num_classes)

    net.load_state_dict(ckpt['model_state'])
    net.to(device)
    net.eval()

    print(f"  Loaded: {model_type}  |  {num_classes} classes  "
          f"|  trained on {ckpt.get('dataset','?')}  "
          f"|  epochs={ckpt.get('epochs','?')}")

    return net, class_names, model_type


# ─── position extraction (shape_pos only) ────────────────────────────────────

def build_synapse_lookup(synapse_csv, dataset):
    """Load synapse CSV into a dict keyed by neuron ID.

    Key type matches what extract_synapse_position expects:
      neuPrint → int  (extract_synapse_position does int(neuron_id))
      FlyWire  → str  (extract_synapse_position does str(neuron_id))
    """
    id_col = 'body_id' if dataset == 'neuprint' else 'root_id'
    df     = pd.read_csv(synapse_csv)
    if dataset == 'neuprint':
        df[id_col] = df[id_col].astype(int)   # int keys — matches int(neuron_id)
    else:
        df[id_col] = df[id_col].astype(str).str.strip()  # str keys for FlyWire
    return df.set_index(id_col).to_dict('index')


def get_position(swc_path, neuron_id, cache_dir, flip_midline,
                 pos_dataset, synapse_lookup, dataset):
    """
    Return 6-dim normalized position vector.

    If synapse_lookup is provided: use pre/post synapse centroids (preferred).
    Otherwise fall back to soma + terminal centroid from the SWC.
    """
    if synapse_lookup is not None:
        pos = extract_synapse_position(neuron_id, synapse_lookup, dataset=dataset)
        if pos.sum() != 0:   # found in lookup
            return pos

    # Fallback: skeleton-derived soma + terminal
    soma     = extract_soma_position(swc_path,
                                     cache_dir=cache_dir,
                                     flip_midline=flip_midline,
                                     dataset=pos_dataset)
    terminal = extract_terminal_position(swc_path,
                                         cache_dir=cache_dir,
                                         flip_midline=flip_midline,
                                         dataset=pos_dataset)
    return np.concatenate([soma, terminal])   # (6,)


# ─── single-neuron inference ──────────────────────────────────────────────────

def predict_one(swc_path, neuron_id, net, class_names, model_type,
                device, global_span, flip_midline, pos_dataset,
                cache_dir, synapse_lookup, dataset, top_k, bbox_norm=False):
    """Voxelize (+ position for shape_pos) and return top-k predictions."""
    voxels = preprocess_neuron(swc_path, grid_size=64,
                               cache_dir=cache_dir, global_span=global_span,
                               bbox_norm=bbox_norm)
    if voxels.sum() == 0:
        return None

    vox_t = torch.tensor(voxels).unsqueeze(0).unsqueeze(0).float().to(device)

    with torch.no_grad():
        if model_type == 'shape_pos':
            pos   = get_position(swc_path, neuron_id, cache_dir,
                                 flip_midline, pos_dataset, synapse_lookup, dataset)
            pos_t = torch.tensor(pos).unsqueeze(0).float().to(device)
            logits = net(vox_t, pos_t)
        else:
            logits = net(vox_t)

        probs = F.softmax(logits, dim=1)[0]

    k       = min(top_k, len(class_names))
    top_idx = probs.topk(k).indices.cpu().numpy()
    return [(i + 1, class_names[idx], float(probs[idx]))
            for i, idx in enumerate(top_idx)]


# ─── batch inference for one model ───────────────────────────────────────────

def run_one_model(swc_files, swc_dir, net, class_names, model_type,
                  device, global_span, flip_midline, pos_dataset,
                  cache_dir, synapse_lookup, dataset, top_k, true_type_map,
                  bbox_norm=False):
    """Run inference for all SWCs with one model. Returns DataFrame."""
    rows, failed = [], []

    pos_src = 'synapse centroids' if synapse_lookup else 'soma+terminal (fallback)'
    if model_type == 'shape_pos':
        print(f"    Position source: {pos_src}")

    for fname in tqdm(swc_files, desc=f'  [{model_type}]'):
        swc_path  = os.path.join(swc_dir, fname)
        stem      = fname.replace('.swc', '')
        true_type = true_type_map.get(stem)

        # neuPrint filenames are '{type}_{body_id}.swc' (e.g. 'C2_46214.swc')
        # We need just the body_id part for the synapse lookup
        if dataset == 'neuprint':
            neuron_id = stem.rsplit('_', 1)[-1]  # '46214'
        else:
            neuron_id = stem   # FlyWire: stem is already the root_id

        preds = predict_one(swc_path, neuron_id, net, class_names, model_type,
                            device, global_span, flip_midline,
                            pos_dataset, cache_dir, synapse_lookup, dataset, top_k,
                            bbox_norm=bbox_norm)
        if preds is None:
            failed.append(fname)
            continue

        row = {'filename': fname, 'root_id': stem, 'true_type': true_type}
        for rank, cls, conf in preds:
            row[f'pred_top{rank}'] = cls
            row[f'conf_top{rank}'] = round(conf, 4)
        rows.append(row)

    if failed:
        print(f"    Skipped {len(failed)} empty/unreadable files.")

    return pd.DataFrame(rows)


# ─── evaluation ───────────────────────────────────────────────────────────────

def evaluate(df, model_type, top_k, lines):
    """Compute and print accuracy. Appends results to lines list."""
    labeled = df[df['true_type'].notna()].copy()
    lines.append(f"\n{'='*55}")
    lines.append(f"Model: {model_type}  ({len(labeled)} labeled neurons)")
    lines.append(f"{'='*55}")

    if labeled.empty:
        lines.append("  No true types available — skipping evaluation.")
        return

    n = len(labeled)
    for k in range(1, top_k + 1):
        if f'pred_top{k}' not in labeled.columns:
            break
        correct = sum(
            labeled['true_type'].iloc[i] in
            [labeled[f'pred_top{j}'].iloc[i] for j in range(1, k + 1)]
            for i in range(n)
        )
        lines.append(f"  Top-{k} accuracy: {correct/n:.3f}  ({correct}/{n})")

    lines.append(f"\n  Per-class top-1 accuracy (≥5 test neurons):")
    per_class = (labeled.groupby('true_type')
                 .apply(lambda g: (g['pred_top1'] == g['true_type']).mean()))
    counts = labeled['true_type'].value_counts()
    summary = (pd.concat([per_class.rename('top1'), counts.rename('n')], axis=1)
               .query('n >= 5')
               .sort_values('top1'))
    lines.append(summary.to_string())


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Run neuPrint-trained shape_only / shape_pos on new SWC skeletons."
    )
    p.add_argument('--checkpoint', nargs='+', required=True,
                   help='One or two .pt checkpoint files '
                        '(shape_only and/or shape_pos)')
    p.add_argument('--swc-dir',    required=True,
                   help='Directory containing .swc skeleton files')
    p.add_argument('--sample-csv', default=None,
                   help='Optional: restrict inference to neurons listed in this CSV '
                        '(must have a "filename" column). '
                        'Generated by setup/sample_flywire_for_inference.py.')
    p.add_argument('--dataset',    default='flywire',
                   choices=['neuprint', 'flywire'],
                   help='Coordinate system of the SWC files (default: flywire)')
    p.add_argument('--type-csv',    default=None,
                   help='Path to visual_neuron_types.csv for evaluation')
    p.add_argument('--synapse-csv', default=None,
                   help='Synapse positions CSV (flywire_synapse_positions.csv or '
                        'neuprint_synapse_positions.csv). Used by shape_pos. '
                        'Falls back to soma+terminal if not provided.')
    p.add_argument('--out-dir',    default='inference_results',
                   help='Output folder (created if absent)')
    p.add_argument('--cache-dir',  default='voxel_cache_inference',
                   help='Voxel cache directory')
    p.add_argument('--top-k',      type=int, default=5,
                   help='Top-k predictions per neuron (default: 5)')
    p.add_argument('--cpu',        action='store_true',
                   help='Force CPU even if GPU available')
    p.add_argument('--bbox-norm',  action='store_true',
                   help='Normalize each neuron to its own bounding box instead of '
                        'a fixed global span. Must match the flag used during training.')
    args = p.parse_args()

    os.makedirs(args.out_dir,  exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    device      = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    global_span = DATASET_SPANS[args.dataset]
    flip_midline = DATASET_FLIP[args.dataset]
    # position normalization dataset tag used by preprocessing.py
    pos_dataset = 'flywire' if args.dataset == 'flywire' else 'optic_lobe'

    print(f"Device       : {device}")
    print(f"Dataset      : {args.dataset}  (span={global_span}, flip={flip_midline})")
    print(f"SWC dir      : {args.swc_dir}")
    print(f"Output dir   : {args.out_dir}")

    # True type lookup — initialized early so sample CSV block can update it
    true_type_map = {}

    # SWC files — optionally restricted to sample CSV
    if args.sample_csv and os.path.exists(args.sample_csv):
        sample_df = pd.read_csv(args.sample_csv, dtype={'root_id': str})
        swc_files = sample_df['filename'].tolist()
        print(f"Sample CSV   : {args.sample_csv} → {len(swc_files)} neurons "
              f"({sample_df['type'].nunique()} types)")
        # Populate true_type_map from sample CSV if type column present
        if 'type' in sample_df.columns:
            extra = dict(zip(sample_df['filename'].str.replace('.swc',''),
                             sample_df['type']))
            true_type_map.update(extra)
    else:
        swc_files = sorted(f for f in os.listdir(args.swc_dir) if f.endswith('.swc'))
        print(f"SWC files    : {len(swc_files)} (full directory)")

    if not swc_files:
        raise FileNotFoundError(f"No SWC files to process.")
    print()

    if args.type_csv and os.path.exists(args.type_csv):
        meta  = pd.read_csv(args.type_csv)
        # Key by filename stem (works for both neuPrint and FlyWire CSVs)
        stems = meta['filename'].str.replace('.swc', '', regex=False)
        true_type_map = dict(zip(stems, meta['type']))
        print(f"Known types  : {len(true_type_map)} neurons from {args.type_csv}")

    # Synapse lookup for shape_pos
    synapse_lookup = None
    if args.synapse_csv and os.path.exists(args.synapse_csv):
        synapse_lookup = build_synapse_lookup(args.synapse_csv, args.dataset)
        print(f"Synapse CSV  : {len(synapse_lookup)} neurons from {args.synapse_csv}")
    else:
        print("Synapse CSV  : not provided — shape_pos will use soma+terminal fallback")
    print()

    pos_source = ('synapse centroids' if synapse_lookup
                  else 'soma+terminal fallback (no synapse CSV provided)')
    report_lines = [
        "NeuronClassifier — Cross-Dataset Inference",
        f"Source dataset : {args.dataset}",
        f"SWC dir        : {args.swc_dir}",
        f"Neurons        : {len(swc_files)}",
        f"Position source: {pos_source}",
    ]

    all_dfs = {}

    for ckpt_path in args.checkpoint:
        print(f"Loading checkpoint: {ckpt_path}")
        net, class_names, model_type = load_model(ckpt_path, device)

        print(f"Running inference ({model_type}) ...")
        df = run_one_model(
            swc_files      = swc_files,
            swc_dir        = args.swc_dir,
            net            = net,
            class_names    = class_names,
            model_type     = model_type,
            device         = device,
            global_span    = global_span,
            flip_midline   = flip_midline,
            pos_dataset    = pos_dataset,
            cache_dir      = args.cache_dir,
            synapse_lookup = synapse_lookup,
            dataset        = args.dataset,
            top_k          = args.top_k,
            true_type_map  = true_type_map,
            bbox_norm      = args.bbox_norm,
        )

        # Save per-model CSV
        out_csv = os.path.join(args.out_dir, f'{model_type}_predictions.csv')
        df.to_csv(out_csv, index=False)
        print(f"  Saved: {out_csv}")

        evaluate(df, model_type, args.top_k, report_lines)
        all_dfs[model_type] = df

    # If both models ran, add agreement column to a combined CSV
    if 'shape_only' in all_dfs and 'shape_pos' in all_dfs:
        combined = all_dfs['shape_only'][['filename', 'root_id', 'true_type',
                                          'pred_top1', 'conf_top1']].copy()
        combined = combined.rename(columns={'pred_top1': 'shape_only_pred',
                                            'conf_top1': 'shape_only_conf'})
        sp = all_dfs['shape_pos'][['root_id', 'pred_top1', 'conf_top1']].rename(
            columns={'pred_top1': 'shape_pos_pred', 'conf_top1': 'shape_pos_conf'})
        combined = combined.merge(sp, on='root_id', how='left')
        combined['models_agree'] = (combined['shape_only_pred'] == combined['shape_pos_pred'])

        agreement = combined['models_agree'].mean()
        report_lines.append(f"\n{'='*55}")
        report_lines.append("Model agreement")
        report_lines.append(f"{'='*55}")
        report_lines.append(f"  Both models predict same top-1 class: "
                            f"{agreement:.3f} ({combined['models_agree'].sum()}/{len(combined)})")

        combined_path = os.path.join(args.out_dir, 'combined_predictions.csv')
        combined.to_csv(combined_path, index=False)
        print(f"\nSaved combined: {combined_path}")

    # Save report
    report_path = os.path.join(args.out_dir, 'inference_report.txt')
    report_text = '\n'.join(report_lines)
    with open(report_path, 'w') as f:
        f.write(report_text)
    print(f"\n{report_text}")
    print(f"\nSaved report : {report_path}")


if __name__ == '__main__':
    main()
