#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Final data consistency checker for EUQTri-DTI.

This script checks:
1. pairs.csv exists
2. required columns exist
3. labels are valid binary labels
4. pair / positive / negative counts match paper-mode statistics
5. unique drug and target counts are checked
6. 2D image files exist for drugs in pairs.csv
7. 3D graph files exist for drugs in pairs.csv
8. failed_graphs.csv is reported if present

Example:
    python scripts/check_data.py --dataset DrugBank
    python scripts/check_data.py --dataset Davis
    python scripts/check_data.py --dataset KIBA

If feature filenames are not exactly based on drug_id, use:
    python scripts/check_data.py --dataset DrugBank --feature-check count

If you only want to check pairs.csv:
    python scripts/check_data.py --dataset DrugBank --feature-check off
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd


# -------------------------------------------------------------------------
# Paper-mode expected statistics
# -------------------------------------------------------------------------

EXPECTED_PAPER: Dict[str, Dict[str, int]] = {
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


# -------------------------------------------------------------------------
# Flexible column names
# -------------------------------------------------------------------------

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

SMILES_COLS = [
    "smiles",
    "SMILES",
    "canonical_smiles",
    "drug_smiles",
]

SEQ_COLS = [
    "protein_sequence",
    "target_sequence",
    "sequence",
    "protein_seq",
    "seq",
]

LABEL_COLS = [
    "label",
    "y",
    "Y",
    "interaction",
    "binary_label",
]


IMAGE_DIR_CANDIDATES = [
    "images_2d",
    "2d_images",
    "drug_images",
    "molecular_images",
    "images",
]

GRAPH_DIR_CANDIDATES = [
    "graphs_3d",
    "3d_graphs",
    "drug_graphs",
    "molecular_graphs",
    "graphs",
]

IMAGE_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}

GRAPH_EXTS = {
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
    ".npz",
    ".npy",
    ".json",
    ".csv",
}


# -------------------------------------------------------------------------
# Utility functions
# -------------------------------------------------------------------------

def norm_dataset_name(name: str) -> str:
    return name.strip().lower()


def dataset_display_name(name: str) -> str:
    key = norm_dataset_name(name)
    if key == "drugbank":
        return "DrugBank"
    if key == "davis":
        return "Davis"
    if key == "kiba":
        return "KIBA"
    return name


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


def sanitize_id(value: object) -> str:
    """
    Convert drug/target id to a filename-friendly string.

    This is used only for feature-file matching.
    """
    if pd.isna(value):
        return ""

    s = str(value).strip()

    # Handle values accidentally read as float strings, e.g. 123.0
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]

    # Replace characters that are unsafe in filenames
    s = re.sub(r'[\\/:*?"<>|\s]+', "_", s)

    return s


def value_to_str(value: object) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip()
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    return s


def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """
    Find a column by flexible names.
    Case-sensitive first, then case-insensitive.
    """
    columns = list(df.columns)

    for c in candidates:
        if c in columns:
            return c

    lower_map = {c.lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]

    return None


def read_pairs_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8-sig")


def normalize_labels(series: pd.Series) -> Tuple[pd.Series, List[object]]:
    """
    Normalize labels to 0/1.

    Accepts:
    - numeric 0/1
    - strings such as positive/negative, true/false, yes/no
    """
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

    normalized = []
    invalid = []

    for x in series:
        if pd.isna(x):
            normalized.append(pd.NA)
            invalid.append(x)
            continue

        if isinstance(x, (int, float)) and not isinstance(x, bool):
            if float(x) == 1.0:
                normalized.append(1)
            elif float(x) == 0.0:
                normalized.append(0)
            else:
                normalized.append(pd.NA)
                invalid.append(x)
            continue

        s = str(x).strip().lower()
        if s in mapping:
            normalized.append(mapping[s])
        else:
            normalized.append(pd.NA)
            invalid.append(x)

    return pd.Series(normalized, index=series.index, dtype="Int64"), invalid


def find_first_existing_dir(base: Path, candidates: List[str]) -> Optional[Path]:
    for name in candidates:
        p = base / name
        if p.exists() and p.is_dir():
            return p
    return None


def collect_feature_stems(feature_dir: Path, exts: Set[str]) -> Set[str]:
    """
    Recursively collect file stems.

    Both raw stem and sanitized stem are stored to make matching more tolerant.
    """
    stems: Set[str] = set()

    for p in feature_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in exts:
            continue

        stem = p.stem.strip()
        stems.add(stem)
        stems.add(sanitize_id(stem))

    return stems


def check_feature_files(
    name: str,
    feature_dir: Optional[Path],
    drug_ids: List[str],
    exts: Set[str],
    feature_check: str,
) -> Tuple[bool, int, int]:
    """
    Check whether 2D/3D feature files exist.

    feature_check:
    - exact: every drug_id should match a feature file stem
    - count: only compare file count with unique drug count
    - off: skip checking
    """
    if feature_check == "off":
        print_warn(f"{name} feature check is skipped.")
        return True, 0, 0

    if feature_dir is None:
        print_fail(f"{name} directory is missing.")
        return False, 0, len(drug_ids)

    stems = collect_feature_stems(feature_dir, exts)
    unique_drugs = sorted(set(drug_ids))

    if feature_check == "count":
        if len(stems) >= len(unique_drugs):
            print_ok(
                f"{name} files: found {len(stems)} file stems, "
                f"unique drugs in pairs.csv = {len(unique_drugs)}."
            )
            return True, len(stems), 0
        else:
            print_fail(
                f"{name} files may be incomplete: found {len(stems)} file stems, "
                f"but unique drugs in pairs.csv = {len(unique_drugs)}."
            )
            return False, len(stems), len(unique_drugs) - len(stems)

    missing = []
    for drug_id in unique_drugs:
        raw_id = value_to_str(drug_id)
        safe_id = sanitize_id(drug_id)

        if raw_id not in stems and safe_id not in stems:
            missing.append(raw_id)

    if missing:
        print_fail(
            f"{name} missing for {len(missing)} / {len(unique_drugs)} unique drugs."
        )
        print("       Examples:", ", ".join(missing[:10]))
        return False, len(stems), len(missing)

    print_ok(
        f"{name} files matched all {len(unique_drugs)} unique drugs "
        f"under {feature_dir}."
    )
    return True, len(stems), 0


def compare_expected(
    actual: int,
    expected: Optional[int],
    name: str,
    failures: List[str],
) -> None:
    if expected is None:
        print_ok(f"{name}: {actual}")
        return

    if actual == expected:
        print_ok(f"{name}: {actual}")
    else:
        print_fail(f"{name}: actual {actual}, expected {expected}")
        failures.append(f"{name}: actual {actual}, expected {expected}")


# -------------------------------------------------------------------------
# Main checking logic
# -------------------------------------------------------------------------

def run_check(args: argparse.Namespace) -> int:
    dataset_key = norm_dataset_name(args.dataset)
    dataset_name = dataset_display_name(args.dataset)

    processed_root = Path(args.processed_root)
    dataset_dir = processed_root / dataset_name

    # If folder name differs in case, try lower-case fallback.
    if not dataset_dir.exists():
        lower_dir = processed_root / dataset_key
        if lower_dir.exists():
            dataset_dir = lower_dir

    pairs_path = dataset_dir / args.pairs_name

    failures: List[str] = []

    print_header(f"EUQTri-DTI data check: {dataset_name}")
    print(f"Processed root: {processed_root}")
    print(f"Dataset dir:    {dataset_dir}")
    print(f"Mode:           {args.mode}")
    print(f"Feature check:  {args.feature_check}")

    # ------------------------------------------------------------------
    # 1. Check pairs.csv
    # ------------------------------------------------------------------
    print_header("1. Checking pairs.csv")

    if not pairs_path.exists():
        print_fail(f"pairs.csv not found: {pairs_path}")
        return 1

    print_ok(f"pairs.csv found: {pairs_path}")

    df = read_pairs_csv(pairs_path)

    if df.empty:
        print_fail("pairs.csv is empty.")
        return 1

    print_ok(f"pairs.csv loaded with shape {df.shape}")

    drug_col = find_col(df, DRUG_COLS)
    target_col = find_col(df, TARGET_COLS)
    smiles_col = find_col(df, SMILES_COLS)
    seq_col = find_col(df, SEQ_COLS)
    label_col = find_col(df, LABEL_COLS)

    required_cols = {
        "drug id": drug_col,
        "target id": target_col,
        "SMILES": smiles_col,
        "protein sequence": seq_col,
        "label": label_col,
    }

    for desc, col in required_cols.items():
        if col is None:
            print_fail(f"Required column missing: {desc}")
            failures.append(f"missing column: {desc}")
        else:
            print_ok(f"{desc} column: {col}")

    if failures:
        print_header("Summary")
        for f in failures:
            print_fail(f)
        return 1

    # ------------------------------------------------------------------
    # 2. Missing values
    # ------------------------------------------------------------------
    print_header("2. Checking missing values")

    for desc, col in required_cols.items():
        assert col is not None
        missing_count = int(df[col].isna().sum())
        if missing_count == 0:
            print_ok(f"No missing values in {desc} column.")
        else:
            print_fail(f"{missing_count} missing values in {desc} column.")
            failures.append(f"missing values in {desc}: {missing_count}")

    # ------------------------------------------------------------------
    # 3. Label check
    # ------------------------------------------------------------------
    print_header("3. Checking labels")

    assert label_col is not None
    labels, invalid_labels = normalize_labels(df[label_col])

    if invalid_labels:
        print_fail(f"Invalid labels found: {invalid_labels[:10]}")
        failures.append("invalid labels")
    else:
        print_ok("All labels are valid binary labels.")

    positive_count = int((labels == 1).sum())
    negative_count = int((labels == 0).sum())
    pair_count = int(len(df))

    print(f"Pairs:     {pair_count}")
    print(f"Positive:  {positive_count}")
    print(f"Negative:  {negative_count}")

    if positive_count + negative_count != pair_count:
        print_fail(
            "Positive + negative count does not equal total pair count. "
            "Please check missing or invalid labels."
        )
        failures.append("label count mismatch")

    # ------------------------------------------------------------------
    # 4. Expected paper-mode statistics
    # ------------------------------------------------------------------
    print_header("4. Checking expected paper-mode statistics")

    expected = EXPECTED_PAPER.get(dataset_key) if args.mode == "paper" else None

    if args.mode == "paper" and expected is None:
        print_warn(f"No expected paper-mode statistics configured for {dataset_name}.")

    if args.skip_expected:
        print_warn("Expected-count check is skipped by --skip-expected.")
    elif expected is not None:
        compare_expected(pair_count, expected.get("pairs"), "pair count", failures)
        compare_expected(
            positive_count,
            expected.get("positives"),
            "positive count",
            failures,
        )
        compare_expected(
            negative_count,
            expected.get("negatives"),
            "negative count",
            failures,
        )
    else:
        print_warn("Expected-count check is not applied.")

    # ------------------------------------------------------------------
    # 5. Unique drug and target counts
    # ------------------------------------------------------------------
    print_header("5. Checking unique drug and target counts")

    assert drug_col is not None
    assert target_col is not None

    drug_ids = [value_to_str(x) for x in df[drug_col].tolist()]
    target_ids = [value_to_str(x) for x in df[target_col].tolist()]

    unique_drugs = len(set(drug_ids))
    unique_targets = len(set(target_ids))

    if not args.skip_expected and expected is not None:
        compare_expected(
            unique_drugs,
            expected.get("unique_drugs"),
            "unique drugs in pairs.csv",
            failures,
        )
        compare_expected(
            unique_targets,
            expected.get("targets"),
            "unique targets in pairs.csv",
            failures,
        )
    else:
        print_ok(f"unique drugs in pairs.csv: {unique_drugs}")
        print_ok(f"unique targets in pairs.csv: {unique_targets}")

    # Duplicate pair check: report only, do not fail by default.
    duplicate_pair_count = int(df.duplicated(subset=[drug_col, target_col]).sum())
    if duplicate_pair_count == 0:
        print_ok("No duplicated drug-target pairs.")
    else:
        print_warn(
            f"Found {duplicate_pair_count} duplicated drug-target pairs. "
            "This may be acceptable only if it is intended by the construction mode."
        )
        if args.fail_on_duplicates:
            failures.append(f"duplicated drug-target pairs: {duplicate_pair_count}")

    # ------------------------------------------------------------------
    # 6. Feature file checks
    # ------------------------------------------------------------------
    print_header("6. Checking 2D images and 3D graphs")

    image_dir = find_first_existing_dir(dataset_dir, IMAGE_DIR_CANDIDATES)
    graph_dir = find_first_existing_dir(dataset_dir, GRAPH_DIR_CANDIDATES)

    if image_dir is not None:
        print_ok(f"2D image directory: {image_dir}")
    else:
        print_warn(
            "2D image directory not found. Tried: "
            + ", ".join(IMAGE_DIR_CANDIDATES)
        )

    if graph_dir is not None:
        print_ok(f"3D graph directory: {graph_dir}")
    else:
        print_warn(
            "3D graph directory not found. Tried: "
            + ", ".join(GRAPH_DIR_CANDIDATES)
        )

    ok_img, _, _ = check_feature_files(
        name="2D image",
        feature_dir=image_dir,
        drug_ids=drug_ids,
        exts=IMAGE_EXTS,
        feature_check=args.feature_check,
    )

    ok_graph, _, _ = check_feature_files(
        name="3D graph",
        feature_dir=graph_dir,
        drug_ids=drug_ids,
        exts=GRAPH_EXTS,
        feature_check=args.feature_check,
    )

    if not ok_img:
        failures.append("2D image feature check failed")

    if not ok_graph:
        failures.append("3D graph feature check failed")

    # ------------------------------------------------------------------
    # 7. failed_graphs.csv
    # ------------------------------------------------------------------
    print_header("7. Checking failed_graphs.csv")

    failed_graph_path = dataset_dir / "failed_graphs.csv"

    if failed_graph_path.exists():
        failed_df = read_pairs_csv(failed_graph_path)
        n_failed = len(failed_df)

        if n_failed == 0:
            print_ok("failed_graphs.csv exists but is empty.")
        else:
            print_warn(f"failed_graphs.csv contains {n_failed} records.")
            print(f"File: {failed_graph_path}")

            show_cols = [c for c in ["drug_id", "smiles", "reason"] if c in failed_df.columns]
            if show_cols:
                print("Examples:")
                print(failed_df[show_cols].head(10).to_string(index=False))

            if args.fail_on_failed_graphs:
                failures.append(f"failed graphs: {n_failed}")
    else:
        print_ok("No failed_graphs.csv found. This is acceptable if all graphs were built.")

    # ------------------------------------------------------------------
    # 8. Summary
    # ------------------------------------------------------------------
    print_header("Summary")

    print(f"Dataset:              {dataset_name}")
    print(f"pairs.csv:            {pairs_path}")
    print(f"pairs:                {pair_count}")
    print(f"positive:             {positive_count}")
    print(f"negative:             {negative_count}")
    print(f"unique drugs:         {unique_drugs}")
    print(f"unique targets:       {unique_targets}")
    print(f"duplicated pairs:     {duplicate_pair_count}")

    if failures:
        print("\nFinal result: FAILED")
        for f in failures:
            print_fail(f)
        return 1

    print("\nFinal result: PASSED")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check EUQTri-DTI processed data consistency."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset name: DrugBank, Davis, or KIBA.",
    )

    parser.add_argument(
        "--processed-root",
        default="data/processed",
        help="Root directory of processed data. Default: data/processed",
    )

    parser.add_argument(
        "--pairs-name",
        default="pairs.csv",
        help="Name of the pair file. Default: pairs.csv",
    )

    parser.add_argument(
        "--mode",
        default="paper",
        choices=["paper", "dedup"],
        help="Data mode. Default: paper",
    )

    parser.add_argument(
        "--feature-check",
        default="exact",
        choices=["exact", "count", "off"],
        help=(
            "Feature checking mode. "
            "'exact' requires each drug_id to match a feature filename stem; "
            "'count' only compares file count and unique drug count; "
            "'off' skips feature checks. Default: exact"
        ),
    )

    parser.add_argument(
        "--skip-expected",
        action="store_true",
        help="Skip expected paper-mode count checks.",
    )

    parser.add_argument(
        "--fail-on-duplicates",
        action="store_true",
        help="Treat duplicated drug-target pairs as an error.",
    )

    parser.add_argument(
        "--fail-on-failed-graphs",
        action="store_true",
        help="Treat non-empty failed_graphs.csv as an error.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exit_code = run_check(args)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()