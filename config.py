# -*- coding: utf-8 -*-
"""
config.py — Centralized path configuration for NeuronClassifier.

Edit OAK_BASE to match your storage location before running.
All other paths are derived automatically.
"""
import os

# ── Storage root ──────────────────────────────────────────────────────────────
OAK_BASE = "/oak/stanford/groups/trc/data/Janina/MedullaClassifier"

# ── neuPrint skeleton data ────────────────────────────────────────────────────
NEUPRINT_DATA_DIR    = os.path.join(OAK_BASE, "neuPrint_optic_lobe_data")
NEUPRINT_SKEL_DIR    = os.path.join(NEUPRINT_DATA_DIR, "skeletons")
NEUPRINT_CACHE_DIR   = os.path.join(NEUPRINT_DATA_DIR, "voxel_cache")
NEUPRINT_RESULTS_DIR = os.path.join(NEUPRINT_DATA_DIR, "results")

# ── FlyWire skeleton data ─────────────────────────────────────────────────────
FLYWIRE_DATA_DIR    = os.path.join(OAK_BASE, "flyWire_optic_lobe_data")
FLYWIRE_SKEL_DIR    = FLYWIRE_DATA_DIR          # SWC files live directly here
FLYWIRE_CACHE_DIR   = os.path.join(FLYWIRE_DATA_DIR, "voxel_cache")
FLYWIRE_RESULTS_DIR = os.path.join(FLYWIRE_DATA_DIR, "results")

# ── neuPrint API ──────────────────────────────────────────────────────────────
NEUPRINT_SERVER  = "https://neuprint.janelia.org"
NEUPRINT_DATASET = "hemibrain:v1.2.1"
NEUPRINT_TOKEN_FILE = os.path.join(os.path.dirname(__file__), "token.txt")
