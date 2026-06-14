```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Check split JSON files for EUQTri-DTI.

This script checks whether the generated split files are valid and compatible
with the training script.

It verifies:
1. split JSON file exists;
2. train / val / test keys exist;
3. train / val / test are non-empty;
4. indices are valid row indices of pairs.csv;
5. train / val / test do not overlap;
6. all rows in pairs.csv are covered by the split;
7. label counts are reported;
8. DrugBank drug cold-start split has no drug leakage.

Usage:

    python scripts/check_splits.py --processed-root processed --split-root splits

Optional:

    python scripts/check_splits.py --processed-root processed --split-root splits --dataset DrugBank
    python scripts/check_splits.py --processed-root processed --split-root splits --split-type random
    python scripts/check_splits.py --processed-root processed --split-root splits --seed 2021
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


DATASET_KEYS = ["drugbank", "davis", "kiba"]

EXPECTED_SPLITS = {
    "drugbank": ["random", "drug_coldstart"],
    "davis": ["random"],
    "kiba": ["random"],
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


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def print_ok(msg: str) -> None:
    print(f"[OK] {msg}")


def print_warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def print_fail(msg: str) -> None:
    print(f"[FAIL] {msg}")


def normalize_dataset_name(name: str) -> str:
    key = name.strip().lower()
    if key in ["drugbank", "drug_bank", "drug-bank"]:
        return "drugbank"
    if key == "davis":
        return "davis"
    if key == "kiba":
        return "kiba"
    raise ValueError(f"Unknown dataset: {name}")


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


def load_pairs(
    processed_root: Path,
    dataset_key: str,
    pairs_name: str,
) -> Tuple[pd.DataFrame, Path, str, str, str, List[int]]:
    dataset_dir = processed_root / dataset_key
    pairs_path = dataset_dir / pairs_name

    if not pairs_path.exists():
        raise FileNotFoundError(f"pairs.csv not found: {pairs_path}")

    df = read_csv(pairs_path)

    drug_col = find_col(df, DRUG_COLS)
    target_col = find_col(df, TARGET_COLS)
    label_col = find_col(df, LABEL_COLS)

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

    return df, pairs_path, drug_col, target_col, label_col, labels


def load_split_json(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        sp = json.load(f)

    for key in ["train", "val", "test"]:
        if key not in sp:
            raise ValueError(f"{path} missing key: {key}")

    return sp


def ensure_index_list(values, name: str) -> List[int]:
    if not isinstance(values, list):
        raise ValueError(f"{name} must be a list.")

    out = []
    for x in values:
        if isinstance(x, int):
            out.append(x)
        elif isinstance(x, str) and x.strip().isdigit():
            out.append(int(x.strip()))
        else:
            raise ValueError(f"{name} contains a non-index value: {x!r}")

    return out


def check_nonempty(train: List[int], val: List[int], test: List[int]) -> List[str]:
    failures = []

    if len(train) == 0:
        failures.append("train split is empty")
    if len(val) == 0:
        failures.append("val split is empty")
    if len(test) == 0:
        failures.append("test split is empty")

    return failures


def check_overlap(train: List[int], val: List[int], test: List[int]) -> List[str]:
    failures = []

    train_set = set(train)
    val_set = set(val)
    test_set = set(test)

    tv = train_set & val_set
    tt = train_set & test_set
    vt = val_set & test_set

    if tv:
        failures.append(f"train/val overlap: {len(tv)}")
    if tt:
        failures.append(f"train/test overlap: {len(tt)}")
    if vt:
        failures.append(f"val/test overlap: {len(vt)}")

    return failures


def check_index_range(
    n_rows: int,
    train: List[int],
    val: List[int],
    test: List[int],
) -> List[str]:
    failures = []

    all_idx = train + val + test

    if not all_idx:
        failures.append("split contains no indices")
        return failures

    bad = [i for i in all_idx if i < 0 or i >= n_rows]

    if bad:
        failures.append(f"out-of-range indices: {len(bad)}, examples={bad[:10]}")

    return failures


def check_coverage(
    n_rows: int,
    train: List[int],
    val: List[int],
    test: List[int],
) -> List[str]:
    failures = []

    union = set(train) | set(val) | set(test)

    if len(union) != n_rows:
        missing = n_rows - len(union)
        failures.append(
            f"split does not cover all rows: covered={len(union)}, "
            f"n_rows={n_rows}, missing={missing}"
        )

    return failures


def count_labels(labels: List[int], indices: List[int]) -> Dict[str, int]:
    pos = sum(1 for i in indices if labels[i] == 1)
    neg = sum(1 for i in indices if labels[i] == 0)
    return {
        "total": int(len(indices)),
        "positive": int(pos),
        "negative": int(neg),
    }


def check_expected_paper_counts(
    dataset_key: str,
    df: pd.DataFrame,
    labels: List[int],
    drug_col: str,
    target_col: str,
) -> List[str]:
    failures = []

    expected = EXPECTED_PAPER.get(dataset_key)
    if expected is None:
        return failures

    pair_count = len(df)
    pos = sum(1 for x in labels if x == 1)
    neg = sum(1 for x in labels if x == 0)
    unique_drugs = df[drug_col].nunique()
    unique_targets = df[target_col].nunique()

    checks = [
        ("pair count", pair_count, expected["pairs"]),
        ("positive count", pos, expected["positives"]),
        ("negative count", neg, expected["negatives"]),
        ("unique drugs", unique_drugs, expected["unique_drugs"]),
        ("unique targets", unique_targets, expected["targets"]),
    ]

    for name, actual, exp in checks:
        if int(actual) != int(exp):
            failures.append(f"{name}: actual={actual}, expected={exp}")

    return failures


def check_random_ratio(
    dataset_key: str,
    train: List[int],
    val: List[int],
    test: List[int],
) -> List[str]:
    failures = []

    n = len(train) + len(val) + len(test)
    if n == 0:
        failures.append("cannot check ratio because split is empty")
        return failures

    train_ratio = len(train) / n
    val_ratio = len(val) / n
    test_ratio = len(test) / n

    # Allow tiny rounding differences caused by integer split sizes.
    tolerance = 0.01

    if abs(train_ratio - 0.8) > tolerance:
        failures.append(f"{dataset_key} random train ratio is {train_ratio:.4f}, expected about 0.8")
    if abs(val_ratio - 0.1) > tolerance:
        failures.append(f"{dataset_key} random val ratio is {val_ratio:.4f}, expected about 0.1")
    if abs(test_ratio - 0.1) > tolerance:
        failures.append(f"{dataset_key} random test ratio is {test_ratio:.4f}, expected about 0.1")

    return failures


def check_drug_coldstart_leakage(
    df: pd.DataFrame,
    drug_col: str,
    train: List[int],
    val: List[int],
    test: List[int],
) -> Tuple[List[str], Dict[str, int]]:
    failures = []

    train_drugs = set(str(x) for x in df.iloc[train][drug_col].tolist())
    val_drugs = set(str(x) for x in df.iloc[val][drug_col].tolist())
    test_drugs = set(str(x) for x in df.iloc[test][drug_col].tolist())

    train_test_overlap = train_drugs & test_drugs
    val_test_overlap = val_drugs & test_drugs

    if train_test_overlap:
        failures.append(
            f"drug leakage train/test: {len(train_test_overlap)}, "
            f"examples={sorted(train_test_overlap)[:10]}"
        )

    if val_test_overlap:
        failures.append(
            f"drug leakage val/test: {len(val_test_overlap)}, "
            f"examples={sorted(val_test_overlap)[:10]}"
        )

    summary = {
        "train_unique_drugs": len(train_drugs),
        "val_unique_drugs": len(val_drugs),
        "test_unique_drugs": len(test_drugs),
        "train_test_drug_overlap": len(train_test_overlap),
        "val_test_drug_overlap": len(val_test_overlap),
    }

    return failures, summary


def split_file_path(
    split_root: Path,
    dataset_key: str,
    split_type: str,
    seed: int,
) -> Path:
    return split_root / dataset_key / f"{split_type}_seed{seed}.json"


def print_split_counts(labels: List[int], train: List[int], val: List[int], test: List[int]) -> None:
    for name, idxs in [("train", train), ("val", val), ("test", test)]:
        c = count_labels(labels, idxs)
        print(
            f"  {name:<5}: total={c['total']:<7} "
            f"pos={c['positive']:<7} neg={c['negative']:<7}"
        )


def check_one_split(
    processed_root: Path,
    split_root: Path,
    dataset_key: str,
    split_type: str,
    seed: int,
    pairs_name: str,
    skip_expected: bool,
) -> bool:
    dataset_name = display_dataset_name(dataset_key)
    path = split_file_path(split_root, dataset_key, split_type, seed)

    print_header(f"Checking split: {dataset_name} / {split_type} / seed {seed}")

    failures = []

    df, pairs_path, drug_col, target_col, label_col, labels = load_pairs(
        processed_root=processed_root,
        dataset_key=dataset_key,
        pairs_name=pairs_name,
    )

    print_ok(f"pairs.csv: {pairs_path}")
    print_ok(f"rows: {len(df)}")
    print_ok(f"drug column: {drug_col}")
    print_ok(f"target column: {target_col}")
    print_ok(f"label column: {label_col}")

    sp = load_split_json(path)
    print_ok(f"split file: {path}")

    train = ensure_index_list(sp["train"], "train")
    val = ensure_index_list(sp["val"], "val")
    test = ensure_index_list(sp["test"], "test")

    failures.extend(check_nonempty(train, val, test))
    failures.extend(check_overlap(train, val, test))
    failures.extend(check_index_range(len(df), train, val, test))
    failures.extend(check_coverage(len(df), train, val, test))

    if not skip_expected:
        failures.extend(
            check_expected_paper_counts(
                dataset_key=dataset_key,
                df=df,
                labels=labels,
                drug_col=drug_col,
                target_col=target_col,
            )
        )

    if split_type == "random":
        failures.extend(check_random_ratio(dataset_key, train, val, test))

    print("\nSplit counts:")
    print_split_counts(labels, train, val, test)

    print("\nUnique counts:")
    print(f"  drugs total:    {df[drug_col].nunique()}")
    print(f"  targets total:  {df[target_col].nunique()}")
    print(f"  drugs train:    {df.iloc[train][drug_col].nunique()}")
    print(f"  drugs val:      {df.iloc[val][drug_col].nunique()}")
    print(f"  drugs test:     {df.iloc[test][drug_col].nunique()}")
    print(f"  targets train:  {df.iloc[train][target_col].nunique()}")
    print(f"  targets val:    {df.iloc[val][target_col].nunique()}")
    print(f"  targets test:   {df.iloc[test][target_col].nunique()}")

    if split_type == "drug_coldstart":
        leakage_failures, drug_summary = check_drug_coldstart_leakage(
            df=df,
            drug_col=drug_col,
            train=train,
            val=val,
            test=test,
        )
        failures.extend(leakage_failures)

        print("\nDrug cold-start leakage check:")
        print(f"  train unique drugs:        {drug_summary['train_unique_drugs']}")
        print(f"  val unique drugs:          {drug_summary['val_unique_drugs']}")
        print(f"  test unique drugs:         {drug_summary['test_unique_drugs']}")
        print(f"  train/test drug overlap:   {drug_summary['train_test_drug_overlap']}")
        print(f"  val/test drug overlap:     {drug_summary['val_test_drug_overlap']}")

    if failures:
        print("\nFinal result: FAILED")
        for f in failures:
            print_fail(f)
        return False

    print("\nFinal result: PASSED")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check EUQTri-DTI split JSON files."
    )

    parser.add_argument(
        "--processed-root",
        default="processed",
        help="Root directory of processed datasets. Default: processed",
    )

    parser.add_argument(
        "--split-root",
        default="splits",
        help="Root directory of split JSON files. Default: splits",
    )

    parser.add_argument(
        "--pairs-name",
        default="pairs.csv",
        help="Pair file name under each processed dataset folder. Default: pairs.csv",
    )

    parser.add_argument(
        "--dataset",
        default="all",
        help="Dataset to check: DrugBank, Davis, KIBA, or all. Default: all",
    )

    parser.add_argument(
        "--split-type",
        default="all",
        help="Split type to check: random, drug_coldstart, or all. Default: all",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2021,
        help="Random seed used in split filename. Default: 2021",
    )

    parser.add_argument(
        "--skip-expected",
        action="store_true",
        help="Skip paper-mode expected-count checks.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    processed_root = Path(args.processed_root)
    split_root = Path(args.split_root)

    if args.dataset.strip().lower() == "all":
        dataset_keys = DATASET_KEYS
    else:
        dataset_keys = [normalize_dataset_name(args.dataset)]

    print_header("EUQTri-DTI split checker")
    print(f"processed_root: {processed_root}")
    print(f"split_root:     {split_root}")
    print(f"seed:           {args.seed}")
    print(f"datasets:       {', '.join(display_dataset_name(x) for x in dataset_keys)}")
    print(f"split_type:     {args.split_type}")

    all_passed = True

    for dataset_key in dataset_keys:
        if args.split_type.strip().lower() == "all":
            split_types = EXPECTED_SPLITS[dataset_key]
        else:
            split_types = [args.split_type.strip().lower()]

        for split_type in split_types:
            ok = check_one_split(
                processed_root=processed_root,
                split_root=split_root,
                dataset_key=dataset_key,
                split_type=split_type,
                seed=args.seed,
                pairs_name=args.pairs_name,
                skip_expected=args.skip_expected,
            )
            all_passed = all_passed and ok

    print_header("Summary")

    if all_passed:
        print("All requested split checks passed.")
        return 0

    print("Some split checks failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
```
