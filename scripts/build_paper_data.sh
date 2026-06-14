#!/bin/bash

set -e

echo "========================================"
echo "Building EUQTri-DTI paper-mode data"
echo "========================================"

echo ""
echo "[1] Build paper-mode pairs.csv"
python src/build_pairs.py --mode paper

echo ""
echo "[2] Generate 2D molecular images"
python src/build_mol_images.py --dataset davis
python src/build_mol_images.py --dataset kiba
python src/build_mol_images.py --dataset drugbank

echo ""
echo "[3] Generate 3D molecular graphs"
python src/build_mol_graphs.py --dataset davis
python src/build_mol_graphs.py --dataset kiba
python src/build_mol_graphs.py --dataset drugbank

echo ""
echo "[4] Repair failed 3D graphs if graph_failed.csv exists"

if [ -f processed/kiba/graph_failed.csv ]; then
    python src/fix_failed_graphs.py --dataset kiba
fi

if [ -f processed/drugbank/graph_failed.csv ]; then
    python src/fix_failed_graphs.py --dataset drugbank
fi

echo ""
echo "[5] Check paper-mode data"
bash scripts/01_check_paper_data.sh

echo ""
echo "Paper-mode data building finished."