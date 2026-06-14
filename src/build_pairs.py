import argparse
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"

DATASETS = ["davis", "kiba", "drugbank"]


def safe_name(x):
    """
    Convert drug_id into a safe file name.
    Examples:
        CHEMBL1087421 -> CHEMBL1087421
        complex ids with special characters -> replaced by "_"
    """
    x = str(x)
    x = re.sub(r"[^A-Za-z0-9_.-]+", "_", x)
    return x


def make_standard_pairs(df, dataset_name, out_dir, dedup_pairs=False):
    """
    Convert raw dataframe into the unified format required by EUQTri-DTI.

    Required input columns:
        drug_id, target_id, smiles, sequence, label

    Output columns:
        pair_id, drug_id, target_id, label, smiles, sequence, seq_len,
        image_path, drug_point_path, uniprot_id, drug_graph_path
    """
    df = df.copy()

    df["drug_id"] = df["drug_id"].astype(str)
    df["target_id"] = df["target_id"].astype(str)
    df["smiles"] = df["smiles"].astype(str)
    df["sequence"] = df["sequence"].astype(str)
    df["label"] = df["label"].astype(int)

    # Remove clearly invalid rows
    df = df[df["smiles"].str.strip().str.len() > 0]
    df = df[df["sequence"].str.strip().str.len() > 0]
    df = df[df["label"].isin([0, 1])]

    # Optional duplicate handling.
    # This is NOT enabled in paper mode, because the submitted manuscript
    # reports the original DrugBank statistics.
    if dedup_pairs:
        label_nunique = (
            df.groupby(["drug_id", "target_id"])["label"]
            .nunique()
            .reset_index(name="label_nunique")
        )

        conflict_pairs = label_nunique[
            label_nunique["label_nunique"] > 1
        ][["drug_id", "target_id"]]

        if len(conflict_pairs) > 0:
            before = len(df)
            df = df.merge(
                conflict_pairs.assign(_conflict=1),
                on=["drug_id", "target_id"],
                how="left",
            )
            df = df[df["_conflict"].isna()].drop(columns=["_conflict"])
            after = len(df)
            print(f"[{dataset_name}] removed conflict pairs: {before - after}")

        before_dedup = len(df)
        df = df.drop_duplicates(subset=["drug_id", "target_id"], keep="first")
        after_dedup = len(df)

        if before_dedup != after_dedup:
            print(f"[{dataset_name}] removed duplicated pairs: {before_dedup - after_dedup}")

    df = df.reset_index(drop=True)

    image_dir = out_dir / "images"
    graph_dir = out_dir / "graphs"
    image_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for i, row in df.iterrows():
        drug_id = str(row["drug_id"])
        target_id = str(row["target_id"])
        drug_file_id = safe_name(drug_id)

        pair_id = f"{dataset_name}_{i:06d}"

        image_path = image_dir / f"{drug_file_id}.png"
        graph_path = graph_dir / f"{drug_file_id}.pt"

        rows.append({
            "pair_id": pair_id,
            "drug_id": drug_id,
            "target_id": target_id,
            "label": int(row["label"]),
            "smiles": row["smiles"],
            "sequence": row["sequence"],
            "seq_len": len(row["sequence"]),
            "image_path": str(image_path),
            "drug_point_path": "",
            "uniprot_id": target_id,
            "drug_graph_path": str(graph_path),
        })

    out_df = pd.DataFrame(rows)

    out_path = out_dir / "pairs.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("=" * 100)
    print(f"[{dataset_name}] saved: {out_path}")
    print(f"pairs: {len(out_df)}")
    print(f"drugs: {out_df['drug_id'].nunique()}")
    print(f"targets: {out_df['target_id'].nunique()}")
    print("label counts:")
    print(out_df["label"].value_counts().sort_index())
    print("columns:")
    print(list(out_df.columns))


def build_davis(processed_dir, dedup_pairs=False):
    in_path = DATASET_DIR / "davis_dataset" / "davis_total_cid_unid.csv"
    out_dir = processed_dir / "davis"

    if not in_path.exists():
        raise FileNotFoundError(f"Cannot find Davis file: {in_path}")

    df = pd.read_csv(in_path)

    std = pd.DataFrame({
        "drug_id": df["cid"],
        "target_id": df["uid"],
        "smiles": df["smiles"],
        "sequence": df["seq"],
        "label": df["label"],
    })

    make_standard_pairs(
        std,
        dataset_name="davis",
        out_dir=out_dir,
        dedup_pairs=dedup_pairs,
    )


def build_kiba(processed_dir, dedup_pairs=False):
    in_path = DATASET_DIR / "KIBA_dataset" / "KIBA_total_cid_unid.csv"
    out_dir = processed_dir / "kiba"

    if not in_path.exists():
        raise FileNotFoundError(f"Cannot find KIBA file: {in_path}")

    df = pd.read_csv(in_path)

    std = pd.DataFrame({
        "drug_id": df["cid"],
        "target_id": df["uid"],
        "smiles": df["smiles"],
        "sequence": df["seq"],
        "label": df["label"],
    })

    make_standard_pairs(
        std,
        dataset_name="kiba",
        out_dir=out_dir,
        dedup_pairs=dedup_pairs,
    )


def build_drugbank(processed_dir, dedup_pairs=False):
    """
    DrugBank has two aligned raw files:
        total_cid_unid_csv.csv: cid, Uniprot ID, label
        metadata.csv: cid, smile, uid, seq

    In paper mode, we keep the original row-wise data to reproduce the manuscript
    statistics:
        33062 pairs, 16531 positive, 16531 negative.

    In dedup mode, duplicated drug-target pairs are removed and the output is saved
    under processed_dedup/.
    """
    label_path = DATASET_DIR / "drugbank_dataset" / "total_cid_unid_csv.csv"
    meta_path = DATASET_DIR / "drugbank_dataset" / "metadata.csv"
    out_dir = processed_dir / "drugbank"

    if not label_path.exists():
        raise FileNotFoundError(f"Cannot find DrugBank label file: {label_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Cannot find DrugBank metadata file: {meta_path}")

    label_df = pd.read_csv(label_path)
    meta_df = pd.read_csv(meta_path)

    if len(label_df) != len(meta_df):
        raise ValueError(
            f"DrugBank label/meta row numbers do not match: "
            f"{len(label_df)} vs {len(meta_df)}"
        )

    # Row-wise alignment is used to reproduce the submitted manuscript.
    std = pd.DataFrame({
        "drug_id": label_df["cid"],
        "target_id": label_df["Uniprot ID"],
        "smiles": meta_df["smile"],
        "sequence": meta_df["seq"],
        "label": label_df["label"],
    })

    # Sanity check: label table and metadata table should be row-wise matched.
    cid_match_ratio = (
        label_df["cid"].astype(str).reset_index(drop=True)
        == meta_df["cid"].astype(str).reset_index(drop=True)
    ).mean()

    uid_match_ratio = (
        label_df["Uniprot ID"].astype(str).reset_index(drop=True)
        == meta_df["uid"].astype(str).reset_index(drop=True)
    ).mean()

    print(f"[drugbank] row-wise cid match ratio: {cid_match_ratio:.4f}")
    print(f"[drugbank] row-wise uid match ratio: {uid_match_ratio:.4f}")

    if cid_match_ratio < 0.99 or uid_match_ratio < 0.99:
        print("[drugbank] WARNING: label table and metadata table may not be row-wise aligned.")

    make_standard_pairs(
        std,
        dataset_name="drugbank",
        out_dir=out_dir,
        dedup_pairs=dedup_pairs,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all"] + DATASETS,
        help="Dataset to build. Default: all.",
    )
    parser.add_argument(
        "--mode",
        default="paper",
        choices=["paper", "dedup"],
        help=(
            "paper: reproduce the submitted manuscript dataset statistics; "
            "dedup: remove duplicated drug-target pairs and save to processed_dedup/"
        ),
    )

    args = parser.parse_args()

    if args.mode == "paper":
        processed_dir = ROOT / "processed"
        dedup_pairs = False
    else:
        processed_dir = ROOT / "processed_dedup"
        dedup_pairs = True

    print(f"ROOT: {ROOT}")
    print(f"DATASET_DIR: {DATASET_DIR}")
    print(f"MODE: {args.mode}")
    print(f"PROCESSED_DIR: {processed_dir}")

    datasets = DATASETS if args.dataset == "all" else [args.dataset]

    for dataset_name in datasets:
        if dataset_name == "davis":
            build_davis(processed_dir, dedup_pairs=dedup_pairs)
        elif dataset_name == "kiba":
            build_kiba(processed_dir, dedup_pairs=dedup_pairs)
        elif dataset_name == "drugbank":
            build_drugbank(processed_dir, dedup_pairs=dedup_pairs)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

    print("\n全部 pairs.csv 已生成。")


if __name__ == "__main__":
    main()