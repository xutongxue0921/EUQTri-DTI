#!/bin/bash

set -e

echo "========================================"
echo "Checking EUQTri-DTI paper-mode data"
echo "========================================"

echo ""
echo "[1] Check pair files"
echo "Davis pairs:"
wc -l processed/davis/pairs.csv

echo "KIBA pairs:"
wc -l processed/kiba/pairs.csv

echo "DrugBank pairs:"
wc -l processed/drugbank/pairs.csv

echo ""
echo "[2] Check 2D molecular images"
echo "Davis images:"
find processed/davis/images -name "*.png" | wc -l

echo "KIBA images:"
find processed/kiba/images -name "*.png" | wc -l

echo "DrugBank images:"
find processed/drugbank/images -name "*.png" | wc -l

echo ""
echo "[3] Check 3D molecular graphs"
echo "Davis graphs:"
find processed/davis/graphs -name "*.pt" | wc -l

echo "KIBA graphs:"
find processed/kiba/graphs -name "*.pt" | wc -l

echo "DrugBank graphs:"
find processed/drugbank/graphs -name "*.pt" | wc -l

echo ""
echo "========================================"
echo "Expected paper-mode counts"
echo "========================================"
echo "Davis pairs csv lines:     25773  = 25772 samples + header"
echo "KIBA pairs csv lines:      116351 = 116350 samples + header"
echo "DrugBank pairs csv lines:  33063  = 33062 samples + header"
echo ""
echo "Davis images / graphs:     68 / 68"
echo "KIBA images / graphs:      2068 / 2068"
echo "DrugBank images / graphs:  5832 / 5832"
echo ""
echo "Check finished."