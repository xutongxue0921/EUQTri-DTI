# EUQTri-DTI

Official implementation of **EUQTri-DTI**, a multimodal deep learning framework with a joint uncertainty quantification scheme for drug--target interaction (DTI) prediction.

EUQTri-DTI integrates **1D protein sequences**, **2D molecular images**, and **3D molecular graphs** to learn complementary drug--target representations. The model provides uncertainty-aware predictions by combining evidential uncertainty and predictive entropy.

---

## Overview

EUQTri-DTI contains four main components:

* modality-specific encoders for protein sequences, 2D molecular images, and 3D molecular graphs;
* multimodal drug representation learning from 2D and 3D molecular features;
* bidirectional drug--protein cross-attention for interaction-aware feature learning;
* evidential prediction and joint uncertainty quantification for reliable DTI prediction.

The default data preprocessing and experimental settings follow the manuscript protocol.

---

## Repository Structure

```text
EUQTri_DTI/
├── dataset/                  # Raw datasets; not tracked by Git
├── processed/                # Processed paper-mode data; not tracked by Git
├── processed_dedup/          # Optional deduplicated data; not tracked by Git
├── splits/                   # Generated split files; not tracked by Git
│
├── src/                      # Data preprocessing utilities
│   ├── build_pairs.py
│   ├── build_mol_images.py
│   ├── build_mol_graphs.py
│   ├── fix_failed_graphs.py
│   ├── check_raw_data.py
│   ├── check_pairs.py
│   └── check_duplicates.py
│
├── scripts/                  # Data checking, training, prediction, and analysis
│   ├── check_data.py
│   ├── build_splits.py
│   ├── check_splits.py
│   ├── train_dti.py
│   ├── summarize_results.py
│   ├── save_predictions.py
│   ├── analyze_uncertainty.py
│   ├── build_paper_data.sh
│   └── check_paper_data.sh
│
├── docs/                     # Additional documentation
├── configs/                  # Configuration files
├── results/                  # Experimental results; not tracked by Git
├── checkpoints/              # Model checkpoints; not tracked by Git
├── logs/                     # Training logs; not tracked by Git
├── analysis/                 # Generated analysis files; not tracked by Git
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Requirements

Install the required packages with:

```bash
pip install -r requirements.txt
```

Main dependencies include:

```text
Python >= 3.8
PyTorch >= 1.12
NumPy
Pandas
scikit-learn
Pillow
RDKit
```

A CUDA-enabled GPU is recommended for training. PyTorch should be installed according to the local CUDA version. RDKit can be installed either from `conda-forge` or from `rdkit-pypi`; `conda-forge` is recommended for large-scale molecular preprocessing.

The exact package versions used in the experiments are provided in `requirements.txt`.

---

## Data Preparation

Raw datasets should be placed under:

```text
dataset/
```

Processed data are stored under:

```text
processed/
```

Detailed preprocessing procedures are provided in:

```text
docs/data_preparation.md
```

### Build paper-mode data

```bash
bash scripts/build_paper_data.sh
```

This script builds interaction-pair files, generates 2D molecular images, generates 3D molecular graphs, repairs failed graphs when needed, and checks the processed data.

The processed data should have the following structure:

```text
processed/
├── drugbank/
│   ├── pairs.csv
│   ├── images/
│   └── graphs/
├── davis/
│   ├── pairs.csv
│   ├── images/
│   └── graphs/
└── kiba/
    ├── pairs.csv
    ├── images/
    └── graphs/
```

### Check processed data

```bash
python scripts/check_data.py --dataset DrugBank --processed-root processed --feature-check count
python scripts/check_data.py --dataset Davis --processed-root processed --feature-check count
python scripts/check_data.py --dataset KIBA --processed-root processed --feature-check count
```




Expected paper-mode interaction-pair statistics are:

| Dataset  | Interaction Pairs | Positives | Negatives |
| -------- | ----------------: | --------: | --------: |
| DrugBank |            33,062 |    16,531 |    16,531 |
| Davis    |            25,772 |     7,320 |    18,452 |
| KIBA     |           116,350 |    22,154 |    94,196 |

Processed feature-construction statistics are:

| Dataset  | Unique Drugs in `pairs.csv` | Unique Targets in `pairs.csv` |
| -------- | --------------------------: | ----------------------------: |
| DrugBank |                       6,148 |                         4,085 |
| Davis    |                          68 |                           379 |
| KIBA     |                       2,068 |                           225 |

For DrugBank, the manuscript-level drug count and the processed `pairs.csv` feature-construction count describe different statistical scopes. The interaction-pair and label counts are kept consistent with the manuscript setting.

---

## Data Splits

Generate train/validation/test split files with:

```bash
python scripts/build_splits.py \
  --processed-root processed \
  --out-root splits \
  --seed 2021 \
  --overwrite
```

This generates split files such as:

```text
splits/drugbank/random_seed2021.json
splits/drugbank/drug_coldstart_seed2021.json
splits/drugbank/target_coldstart_seed2021.json
splits/davis/random_seed2021.json
splits/kiba/random_seed2021.json
```

Check the generated split files with:

```bash
python scripts/check_splits.py \
  --processed-root processed \
  --split-root splits \
  --seed 2021
```

The random-split setting uses an 8:1:1 train/validation/test split.

DrugBank additionally supports cold-start evaluation settings used in the revised manuscript. In the drug cold-start setting, drugs in the test set are unseen during training and validation. In the target cold-start setting, targets in the test set are unseen during training and validation.

---

## Training

The main training script is:

```text
scripts/train_dti.py
```

The training loss follows the manuscript objective:

```text
L = L_EDL + beta_1 L_aux^2D + beta_2 L_aux^3D
```

where `L_EDL` is the evidential learning loss with Dirichlet KL regularization, and `L_aux^2D` and `L_aux^3D` are auxiliary cross-entropy losses for the 2D and 3D drug branches.

### Example: DrugBank random split

```bash
python scripts/train_dti.py \
  --csv processed/drugbank/pairs.csv \
  --split_json splits/drugbank/random_seed2021.json \
  --out_dir results/drugbank_random_seed2021 \
  --epochs 100 \
  --batch_size 128 \
  --workers 4 \
  --lr 2e-4 \
  --wd 1e-2 \
  --seed 2021
```

### Five training seeds on a fixed split

```bash
for seed in 2021 2022 2023 2024 2025
do
  python scripts/train_dti.py \
    --csv processed/drugbank/pairs.csv \
    --split_json splits/drugbank/random_seed2021.json \
    --out_dir results/drugbank_random_seed${seed} \
    --epochs 100 \
    --batch_size 128 \
    --workers 4 \
    --lr 2e-4 \
    --wd 1e-2 \
    --seed ${seed}
done
```

The same command format can be applied to Davis, KIBA, and DrugBank cold-start settings by replacing `--csv`, `--split_json`, and `--out_dir`.

For example, the DrugBank drug cold-start split uses:

```text
--csv processed/drugbank/pairs.csv
--split_json splits/drugbank/drug_coldstart_seed2021.json
--out_dir results/drugbank_drug_coldstart_seed${seed}
```

The DrugBank target cold-start split uses:

```text
--csv processed/drugbank/pairs.csv
--split_json splits/drugbank/target_coldstart_seed2021.json
--out_dir results/drugbank_target_coldstart_seed${seed}
```

Davis uses:

```text
--csv processed/davis/pairs.csv
--split_json splits/davis/random_seed2021.json
--out_dir results/davis_random_seed${seed}
```

KIBA uses:

```text
--csv processed/kiba/pairs.csv
--split_json splits/kiba/random_seed2021.json
--out_dir results/kiba_random_seed${seed}
```

The split file is fixed for each dataset setting, while `--seed` controls model initialization and training randomness.

---

## Result Summarization

After running multiple seeds, summarize the results with:

```bash
python scripts/summarize_results.py \
  --results-root results \
  --out-dir analysis
```

This generates:

```text
analysis/all_runs.csv
analysis/summary_results.csv
```

`all_runs.csv` stores the metrics of each individual run.
`summary_results.csv` reports the mean and standard deviation across seeds.

---

## Prediction Export

Per-sample predictions can be exported from a trained checkpoint using:

```text
scripts/save_predictions.py
```

Example:

```bash
python scripts/save_predictions.py \
  --csv processed/drugbank/pairs.csv \
  --split_json splits/drugbank/random_seed2021.json \
  --checkpoint results/drugbank_random_seed2021/best_euqtri_dti_seed2021.pt \
  --out_csv results/drugbank_random_seed2021/predictions_euqtri_dti_seed2021.csv \
  --split test \
  --batch_size 128 \
  --workers 4 \
  --uq_lambda 0.5
```

The prediction file contains sample-level labels, predicted probabilities, predicted classes, and uncertainty scores:

```text
pair_id
drug_id
target_id
label
prob
pred
U_E
U_A
U_total
```

where `U_E` is evidential uncertainty, `U_A` is predictive entropy, and:

```text
U_total = lambda * U_E + (1 - lambda) * U_A
```

The value of `lambda` is controlled by `--uq_lambda`.

---

## Uncertainty Analysis

Uncertainty analysis can be performed using:

```text
scripts/analyze_uncertainty.py
```

Example:

```bash
python scripts/analyze_uncertainty.py \
  --pred_csv results/drugbank_random_seed2021/predictions_euqtri_dti_seed2021.csv \
  --out_dir analysis/uncertainty/drugbank_random_seed2021 \
  --uq_lambda 0.5
```

This generates:

```text
*_basic_summary.csv
*_outcome_summary.csv
*_error_detection.csv
*_retained_accuracy_curve.csv
```

The analysis includes:

* basic prediction summary;
* TP / TN / FP / FN outcome-specific uncertainty statistics;
* error-detection AUROC and AUPR using `U_E`, `U_A`, and `U_total`;
* retained accuracy curves based on uncertainty ranking.

---

## Output

Each training run saves the best checkpoint and final evaluation metrics under the specified output directory.

Example:

```text
results/drugbank_random_seed2021/
├── best_euqtri_dti_seed2021.pt
└── metrics_euqtri_dti_seed2021.json
```

The reported metrics include:

```text
ACC
Precision
Recall
F1-score
ROC-AUC
PR-AUC
Mean_Uncertainty
Mean_Entropy
```

`Mean_Uncertainty` denotes the mean evidential uncertainty, and `Mean_Entropy` denotes the mean predictive entropy.

Prediction and uncertainty analysis scripts can additionally generate:

```text
predictions_euqtri_dti_seed2021.csv
analysis/summary_results.csv
analysis/uncertainty/
```

---

## Optional Deduplicated Data

For additional data checking, duplicated drug--target pairs can be removed by:

```bash
python src/build_pairs.py --mode dedup
```

The output is saved under:

```text
processed_dedup/
```

This mode is optional and is not used as the default paper-mode setting.

---

## Git Tracking Policy

Large data files and generated outputs are not tracked by Git.

The following directories should be excluded from version control:

```text
dataset/
processed/
processed_dedup/
splits/
results/
checkpoints/
logs/
analysis/
scripts/archive/
```

The repository tracks source code, scripts, configuration files, documentation, and README files. All split files can be regenerated using the provided scripts and random seed.

---

## Citation

The citation information will be updated after publication.

```bibtex
@article{EUQTriDTI,
  title   = {EUQTri-DTI: Multimodal Deep Learning with a Joint Uncertainty Quantification Scheme for Drug--Target Interaction Prediction},
  author  = {Xu, Xingyu and Xie, Huilin and Chen, Yun},
  journal = {To appear},
  year    = {2026}
}
```

