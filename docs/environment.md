# Environment

This document describes the recommended environment for running EUQTri-DTI.

## Python Version

The code was tested with Python 3.8.

A recommended conda environment can be created as follows:

```bash
conda create -n euqtri_dti python=3.8
conda activate euqtri_dti
```

## Core Dependencies

The core Python dependencies are listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## RDKit

RDKit is required for SMILES parsing, 2D molecular image generation, molecular conformer generation, and graph construction.

The recommended installation method is through conda:

```bash
conda install -c conda-forge rdkit
```

If RDKit is already available in the environment, this step can be skipped.

## PyTorch

PyTorch is required for model training and graph tensor loading.

The appropriate PyTorch version should be installed according to the local CUDA environment. Please refer to the official PyTorch installation instructions for the correct command.

For CPU-only testing, PyTorch can also be installed without CUDA support.

## Server Environment Used in This Project

The preprocessing scripts were tested on a Linux server under an existing conda environment. The following components were confirmed to work:

```text
Python 3.8
PyTorch
RDKit
pandas
scikit-learn
Pillow
```

## Notes

The generated molecular images, molecular graphs, model checkpoints, and experimental results are not tracked by Git. They should be generated locally or on the server using the provided scripts.

To check whether the paper-mode data have been correctly prepared, run:

```bash
bash scripts/check_paper_data.sh
```
