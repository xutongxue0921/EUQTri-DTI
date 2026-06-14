#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build data splits for EUQTri-DTI.

This script generates split JSON files compatible with the current training code.
Each split JSON contains top-level keys:

    train
    val
    test

The values are row indices of pairs.csv. The training script can directly load
these indices through --split_json.

Default outputs:

    splits/drugbank/random_seed2021.json
    splits/drugbank/drug_coldstart_seed2021.json
    splits/davis/random_seed2021.json
    splits/kiba/random_seed2021.json

Usage:

    python scripts/build_splits.py --processed-root processed --out-root splits --seed 2021

After building splits, run check_splits.py before training.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import pandas as pd


DATASET_NAME_MAP = {
    "drugbank": "drugbank",
    "davis": "davis",
    "kiba": "kiba",
}


EXPECTED_PAPER = {
    "drugbank": {
        "pairs": 33062,
        "positives": 16531,
        "negatives": 16531,
        "unique_drugs": 5832,
        "targets": 4085,
    },
    "davis": {
        "pairs": 25772,
        "positives": 7320,
        "negatives": 18452,
        "unique_drugs": 68,
        "targets": 379,
    },
    "kiba": {
        "pairs": 116350,
        "positives": 22154,
        "negatives": 94196,
        "unique_drugs": 2068,
        "targets": 225,
    },
}


DRUG_COLS = [
    "drug_id",
    "drug",
    "drug_name",
    "compound_id",
    "ligand_id",
    "molecule_id",
]

TARGET_COLS = [
    "target_id",
    "target",
    "protein_id",
    "protein",
    "uniprot_id",
    "gene_id",
]

LABEL_COLS = [
    "label",
    "y",
    "Y",
    "interaction",
    "binary_label",
]

PAIR_ID_COLS = [
    "pair_id",
    "pair",
    "id",
]


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def print_ok(msg: str) -> None:
    print(f"[OK] {msg}")


def print_warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def normalize_dataset_name(name: str) -> str:
    key = name.strip().lower()
    if key not in DATASET_NAME_MAP:
        raise ValueError(
            f"Unknown dataset: {name}. Expected one of: DrugBank, Davis, KIBA"
        )
    return DATASET_NAME_MAP[key]


def display_dataset_name(key: str) -> str:
    if key == "drugbank":
        return "DrugBank"
    if key == "davis":
        return "Davis"
    if key == "kiba":
        return "KIBA"
    return key


def read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8-sig")


def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    columns = list(df.columns)

    for c in candidates:
        if c in columns:
            return c

    lower_map = {c.lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]

    return None


def normalize_label_value(x) -> int:
    if pd.isna(x):
        raise ValueError("Missing label found.")

    if isinstance(x, (int, float)) and not isinstance(x, bool):
        if float(x) == 1.0:
            return 1
        if float(x) == 0.0:
            return 0

    s = str(x).strip().lower()

    mapping = {
        "1": 1,
        "0": 0,
        "true": 1,
        "false": 0,
        "yes": 1,
        "no": 0,
        "positive": 1,
        "negative": 0,
        "pos": 1,
        "neg": 0,
        "interaction": 1,
        "noninteraction": 0,
        "non-interaction": 0,
    }

    if s not in mapping:
        raise ValueError(f"Invalid binary label: {x!r}")

    return mapping[s]


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    s = train_ratio + val_ratio + test_ratio
    if abs(s - 1.0) > 1e-8:
        raise ValueError(
            f"train_ratio + val_ratio + test_ratio must be 1.0, got {s}"
        )
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("All split ratios must be positive.")


def split_indices_stratified(
    labels: List[int],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Stratified row-level random split.

    This preserves the positive/negative ratio approximately in train/val/test.
    """
    validate_ratios(train_ratio, val_ratio, test_ratio)

    rng = random.Random(seed)

    label_to_indices: Dict[int, List[int]] = {}
    for idx, y in enumerate(labels):
        label_to_indices.setdefault(int(y), []).append(idx)

    train, val, test = [], [], []

    for label, idxs in sorted(label_to_indices.items()):
        idxs = list(idxs)
        rng.shuffle(idxs)

        n = len(idxs)
        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))

        test_part = idxs[:n_test]
        val_part = idxs[n_test:n_test + n_val]
        train_part = idxs[n_test + n_val:]

        train.extend(train_part)
        val.extend(val_part)
        test.extend(test_part)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    return train, val, test

def split_indices_by_drug_coldstart(
        df: pd.DataFrame,
        drug_col: str,
        label_col: str,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        seed: int,
) -> Tuple[List[int], List[int], List[int], Dict]:
    """
    Drug cold-start split.

    Step 1:
        Split unique drugs into training-drug pool and held-out test-drug pool.

    Step 2:
        All pairs associated with held-out drugs are assigned to test.

    Step 3:
        Train and validation sets are sampled only from the training-drug pool.

    This guarantees:
        drugs(test) ∩ drugs(train) = empty
        drugs(test) ∩ drugs(val)   = empty
    """

    if train_ratio <= 0 or val_ratio <= 0:
        raise ValueError("train_ratio and val_ratio must be positive for drug cold-start.")

    if test_ratio <= 0 or test_ratio >= 1:
        raise ValueError("test_ratio must be in (0, 1) for drug cold-start.")

    rng = random.Random(seed)

    all_drugs = sorted(str(x) for x in df[drug_col].dropna().unique().tolist())
    rng.shuffle(all_drugs)

    n_total_drugs = len(all_drugs)
    n_test_drugs = int(round(n_total_drugs * test_ratio))

    if n_test_drugs <= 0:
        n_test_drugs = 1

    test_drugs = set(all_drugs[:n_test_drugs])
    train_val_drugs = set(all_drugs[n_test_drugs:])

    test_indices = []
    train_val_indices = []

    for idx, row in df.iterrows():
        d = str(row[drug_col])
        if d in test_drugs:
            test_indices.append(int(idx))
        else:
            train_val_indices.append(int(idx))

    if not test_indices:
        raise RuntimeError("Drug cold-start test split is empty.")

    if not train_val_indices:
        raise RuntimeError("Drug cold-start train/val pool is empty.")

    remaining_total = train_ratio + val_ratio
    val_fraction_within_train_pool = val_ratio / remaining_total

    label_to_indices: Dict[int, List[int]] = {}

    for idx in train_val_indices:
        y = normalize_label_value(df.loc[idx, label_col])
        label_to_indices.setdefault(y, []).append(idx)

    train_indices, val_indices = [], []

    for label, idxs in sorted(label_to_indices.items()):
        idxs = list(idxs)
        rng.shuffle(idxs)

        n = len(idxs)
        n_val = int(round(n * val_fraction_within_train_pool))

        val_part = idxs[:n_val]
        train_part = idxs[n_val:]

        val_indices.extend(val_part)
        train_indices.extend(train_part)

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    train_drugs = set(str(df.loc[i, drug_col]) for i in train_indices)
    val_drugs = set(str(df.loc[i, drug_col]) for i in val_indices)
    test_drugs_in_pairs = set(str(df.loc[i, drug_col]) for i in test_indices)

    leakage_train_test = sorted(train_drugs & test_drugs_in_pairs)
    leakage_val_test = sorted(val_drugs & test_drugs_in_pairs)

    if leakage_train_test:
        raise RuntimeError(
            f"Drug leakage detected between train and test: {leakage_train_test[:10]}"
        )

    if leakage_val_test:
        raise RuntimeError(
            f"Drug leakage detected between val and test: {leakage_val_test[:10]}"
        )

    meta_extra = {
        "drug_split": {
            "total_unique_drugs": n_total_drugs,
            "held_out_test_drugs": len(test_drugs),
            "train_val_drugs": len(train_val_drugs),
            "train_unique_drugs": len(train_drugs),
            "val_unique_drugs": len(val_drugs),
            "test_unique_drugs": len(test_drugs_in_pairs),
            "train_test_drug_overlap": 0,
            "val_test_drug_overlap": 0,
        }
    }

    return train_indices, val_indices, test_indices, meta_extra


def count_labels(labels: List[int], indices: List[int]) -> Dict[str, int]:
    pos = sum(1 for i in indices if labels[i] == 1)
    neg = sum(1 for i in indices if labels[i] == 0)
    return {
        "total": len(indices),
        "positive": int(pos),
        "negative": int(neg),
    }


def check_no_overlap(train: List[int], val: List[int], test: List[int]) -> None:
    train_set = set(train)
    val_set = set(val)
    test_set = set(test)

    if train_set & val_set:
        raise RuntimeError("Overlap detected between train and val.")
    if train_set & test_set:
        raise RuntimeError("Overlap detected between train and test.")
    if val_set & test_set:
        raise RuntimeError("Overlap detected between val and test.")


def check_all_indices_covered(
    n_rows: int,
    train: List[int],
    val: List[int],
    test: List[int],
    allow_partial: bool,
) -> None:
    all_indices = set(train) | set(val) | set(test)

    if not all_indices:
        raise RuntimeError("No indices were assigned to split.")

    if min(all_indices) < 0 or max(all_indices) >= n_rows:
        raise RuntimeError("Split contains out-of-range row indices.")

    if not allow_partial and len(all_indices) != n_rows:
        missing = n_rows - len(all_indices)
        raise RuntimeError(
            f"Split does not cover all rows. Missing {missing} rows."
        )


def build_meta(
    dataset_key: str,
    split_type: str,
    seed: int,
    pairs_path: Path,
    df: pd.DataFrame,
    labels: List[int],
    train: List[int],
    val: List[int],
    test: List[int],
    drug_col: str,
    target_col: str,
    label_col: str,
    pair_id_col: Optional[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    extra: Optional[Dict] = None,
) -> Dict:
    expected = EXPECTED_PAPER.get(dataset_key, {})

    meta = {
        "dataset": display_dataset_name(dataset_key),
        "dataset_key": dataset_key,
        "split_type": split_type,
        "seed": seed,
        "split_unit": "row_index",
        "pairs_csv": str(pairs_path),
        "columns": {
            "drug": drug_col,
            "target": target_col,
            "label": label_col,
            "pair_id": pair_id_col,
        },
        "ratios_requested": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
        "num_rows": int(len(df)),
        "expected_paper_counts": expected,
        "overall_label_counts": count_labels(labels, list(range(len(labels)))),
        "split_counts": {
            "train": count_labels(labels, train),
            "val": count_labels(labels, val),
            "test": count_labels(labels, test),
        },
        "unique_counts": {
            "drugs_total": int(df[drug_col].nunique()),
            "targets_total": int(df[target_col].nunique()),
            "drugs_train": int(df.iloc[train][drug_col].nunique()),
            "drugs_val": int(df.iloc[val][drug_col].nunique()),
            "drugs_test": int(df.iloc[test][drug_col].nunique()),
            "targets_train": int(df.iloc[train][target_col].nunique()),
            "targets_val": int(df.iloc[val][target_col].nunique()),
            "targets_test": int(df.iloc[test][target_col].nunique()),
        },
    }

    if extra:
        meta.update(extra)

    return meta


def save_split_json(
    out_path: Path,
    train: List[int],
    val: List[int],
    test: List[int],
    meta: Dict,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "train": [int(x) for x in train],
        "val": [int(x) for x in val],
        "test": [int(x) for x in test],
        "meta": meta,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print_ok(f"Saved split: {out_path}")


def load_dataset(
    processed_root: Path,
    dataset_key: str,
    pairs_name: str,
) -> Tuple[pd.DataFrame, Path, str, str, str, Optional[str], List[int]]:
    dataset_dir = processed_root / dataset_key
    pairs_path = dataset_dir / pairs_name

    if not pairs_path.exists():
        raise FileNotFoundError(f"pairs.csv not found: {pairs_path}")

    df = read_csv(pairs_path)

    drug_col = find_col(df, DRUG_COLS)
    target_col = find_col(df, TARGET_COLS)
    label_col = find_col(df, LABEL_COLS)
    pair_id_col = find_col(df, PAIR_ID_COLS)

    missing = []
    if drug_col is None:
        missing.append("drug_id")
    if target_col is None:
        missing.append("target_id")
    if label_col is None:
        missing.append("label")

    if missing:
        raise ValueError(
            f"{pairs_path} missing required columns: {', '.join(missing)}"
        )

    labels = [normalize_label_value(x) for x in df[label_col].tolist()]

    return df, pairs_path, drug_col, target_col, label_col, pair_id_col, labels


def build_random_split_for_dataset(
    dataset_key: str,
    processed_root: Path,
    out_root: Path,
    pairs_name: str,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    overwrite: bool,
) -> None:
    dataset_name = display_dataset_name(dataset_key)

    print_header(f"Building random split: {dataset_name}")

    df, pairs_path, drug_col, target_col, label_col, pair_id_col, labels = load_dataset(
        processed_root=processed_root,
        dataset_key=dataset_key,
        pairs_name=pairs_name,
    )

    train, val, test = split_indices_stratified(
        labels=labels,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    check_no_overlap(train, val, test)
    check_all_indices_covered(
        n_rows=len(df),
        train=train,
        val=val,
        test=test,
        allow_partial=False,
    )

    meta = build_meta(
        dataset_key=dataset_key,
        split_type="random",
        seed=seed,
        pairs_path=pairs_path,
        df=df,
        labels=labels,
        train=train,
        val=val,
        test=test,
        drug_col=drug_col,
        target_col=target_col,
        label_col=label_col,
        pair_id_col=pair_id_col,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    out_path = out_root / dataset_key / f"random_seed{seed}.json"

    if out_path.exists() and not overwrite:
        print_warn(f"Split already exists, skip: {out_path}")
        return

    save_split_json(out_path, train, val, test, meta)

    print_split_summary(meta)


def build_drug_coldstart_for_drugbank(
    processed_root: Path,
    out_root: Path,
    pairs_name: str,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    overwrite: bool,
) -> None:
    dataset_key = "drugbank"

    print_header("Building drug cold-start split: DrugBank")

    df, pairs_path, drug_col, target_col, label_col, pair_id_col, labels = load_dataset(
        processed_root=processed_root,
        dataset_key=dataset_key,
        pairs_name=pairs_name,
    )

    train, val, test, extra = split_indices_by_drug_coldstart(
        df=df,
        drug_col=drug_col,
        label_col=label_col,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    check_no_overlap(train, val, test)
    check_all_indices_covered(
        n_rows=len(df),
        train=train,
        val=val,
        test=test,
        allow_partial=False,
    )

    meta = build_meta(
        dataset_key=dataset_key,
        split_type="drug_coldstart",
        seed=seed,
        pairs_path=pairs_path,
        df=df,
        labels=labels,
        train=train,
        val=val,
        test=test,
        drug_col=drug_col,
        target_col=target_col,
        label_col=label_col,
        pair_id_col=pair_id_col,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        extra=extra,
    )

    out_path = out_root / dataset_key / f"drug_coldstart_seed{seed}.json"

    if out_path.exists() and not overwrite:
        print_warn(f"Split already exists, skip: {out_path}")
        return

    save_split_json(out_path, train, val, test, meta)

    print_split_summary(meta)


def print_split_summary(meta: Dict) -> None:
    print("\nSplit summary:")
    print(f"  dataset:    {meta['dataset']}")
    print(f"  split_type: {meta['split_type']}")
    print(f"  seed:       {meta['seed']}")
    print(f"  num_rows:   {meta['num_rows']}")

    for part in ["train", "val", "test"]:
        c = meta["split_counts"][part]
        print(
            f"  {part:<5}: total={c['total']:<7} "
            f"pos={c['positive']:<7} neg={c['negative']:<7}"
        )

    if "drug_split" in meta:
        ds = meta["drug_split"]
        print("  drug cold-start:")
        print(f"    total_unique_drugs:     {ds['total_unique_drugs']}")
        print(f"    held_out_test_drugs:    {ds['held_out_test_drugs']}")
        print(f"    train_val_drugs:        {ds['train_val_drugs']}")
        print(f"    train_test_overlap:     {ds['train_test_drug_overlap']}")
        print(f"    val_test_overlap:       {ds['val_test_drug_overlap']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build split JSON files for EUQTri-DTI."
    )

    parser.add_argument(
        "--processed-root",
        default="processed",
        help="Root directory of processed datasets. Default: processed",
    )

    parser.add_argument(
        "--out-root",
        default="splits",
        help="Output root directory for split JSON files. Default: splits",
    )

    parser.add_argument(
        "--pairs-name",
        default="pairs.csv",
        help="Pair file name under each processed dataset folder. Default: pairs.csv",
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["DrugBank", "Davis", "KIBA"],
        help="Datasets to split. Default: DrugBank Davis KIBA",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2021,
        help="Random seed. Default: 2021",
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train ratio for random split. Default: 0.8",
    )

    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation ratio for random split. Default: 0.1",
    )

    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Test ratio for random split and held-out drug ratio for drug cold-start. Default: 0.1",
    )

    parser.add_argument(
        "--drug-coldstart-test-ratio",
        type=float,
        default=0.2,
        help=(
            "Held-out drug ratio for DrugBank drug cold-start. "
            "Default: 0.2, consistent with the manuscript description."
        ),
    )

    parser.add_argument(
        "--no-random",
        action="store_true",
        help="Do not build random splits.",
    )

    parser.add_argument(
        "--no-drug-coldstart",
        action="store_true",
        help="Do not build DrugBank drug cold-start split.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing split JSON files.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    processed_root = Path(args.processed_root)
    out_root = Path(args.out_root)

    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    dataset_keys = [normalize_dataset_name(x) for x in args.datasets]

    print_header("EUQTri-DTI split builder")
    print(f"processed_root: {processed_root}")
    print(f"out_root:       {out_root}")
    print(f"seed:           {args.seed}")
    print(f"datasets:       {', '.join(display_dataset_name(x) for x in dataset_keys)}")

    if not args.no_random:
        for dataset_key in dataset_keys:
            build_random_split_for_dataset(
                dataset_key=dataset_key,
                processed_root=processed_root,
                out_root=out_root,
                pairs_name=args.pairs_name,
                seed=args.seed,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                overwrite=args.overwrite,
            )

    if not args.no_drug_coldstart:
        if "drugbank" in dataset_keys:
            # For drug cold-start, the manuscript uses about 80% drugs as
            # training-drug pool and 20% drugs as held-out test-drug pool.
            #
            # We therefore use:
            #   held-out test drugs = drug_coldstart_test_ratio
            #   train/val pairs are sampled only from the remaining drug pool.
            #
            # The pair-level train/val split inside the training-drug pool uses
            # the relative train:val ratio from train_ratio:val_ratio.
            cold_train_ratio = 1.0 - args.drug_coldstart_test_ratio - args.val_ratio
            if cold_train_ratio <= 0:
                # This value is only used for metadata and validation.
                # The actual train/val split is sampled inside the training-drug pool.
                cold_train_ratio = args.train_ratio

            build_drug_coldstart_for_drugbank(
                processed_root=processed_root,
                out_root=out_root,
                pairs_name=args.pairs_name,
                seed=args.seed,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.drug_coldstart_test_ratio,
                overwrite=args.overwrite,
            )
        else:
            print_warn(
                "DrugBank is not included in --datasets, so drug cold-start split is skipped."
            )

    print_header("Done")
    print("Next step:")
    print("  python scripts/check_splits.py --processed-root processed --split-root splits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
