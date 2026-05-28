#!/bin/bash
# Stop execution if any script fails
set -e

echo "=========================================="
echo "Step 1: Running Data Warmup (Preprocessing)"
echo "=========================================="
python3 warmup.py

echo ""
echo "=========================================="
echo "Step 2: Running Model Training"
echo "=========================================="
python3 train.py

echo ""
echo "=========================================="
echo "Pipeline execution finished successfully!"
echo "=========================================="
