#!/usr/bin/env python3
"""Upload neuPrint skeletons organized into per-type subdirs (avoids 10k/dir HF limit)."""
from huggingface_hub import HfApi, CommitOperationAdd
import os
from collections import defaultdict

SKELETON_DIR = "/oak/stanford/groups/trc/data/Janina/MedullaClassifier/neuPrint_optic_lobe_data/skeletons"
REPO_ID = "janinat/neuPrint_optic_lobe_dataset"

api = HfApi()

# Group files by cell type (filename format: {type}_{bodyId}.swc)
by_type = defaultdict(list)
for fname in sorted(os.listdir(SKELETON_DIR)):
    if fname.endswith('.swc'):
        cell_type = fname.rsplit('_', 1)[0]
        by_type[cell_type].append(fname)

print(f"Found {sum(len(v) for v in by_type.values())} files across {len(by_type)} cell types")

# One commit per cell type → each subdir stays well under 10k
for i, (cell_type, files) in enumerate(sorted(by_type.items()), 1):
    print(f"[{i}/{len(by_type)}] {cell_type} ({len(files)} files)...", end=" ", flush=True)
    try:
        operations = [
            CommitOperationAdd(
                path_in_repo=f"skeletons/{cell_type}/{fname}",
                path_or_fileobj=os.path.join(SKELETON_DIR, fname),
            )
            for fname in files
        ]
        api.create_commit(
            repo_id=REPO_ID,
            repo_type="dataset",
            operations=operations,
            commit_message=f"Add {cell_type} ({len(files)} files)",
        )
        print("✓")
    except Exception as e:
        print(f"FAILED: {e}")

print("\nDone! https://huggingface.co/datasets/janinat/neuPrint_optic_lobe_dataset")
