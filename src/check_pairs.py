from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"

DATASETS = ["davis", "kiba", "drugbank"]

REQUIRED_COLUMNS = [
    "pair_id",
    "drug_id",
    "target_id",
    "label",
    "smiles",
    "sequence",
    "seq_len",
    "image_path",
    "drug_point_path",
    "uniprot_id",
    "drug_graph_path",
]


def check_one_dataset(dataset_name):
    print("=" * 100)
    print(f"检查数据集: {dataset_name}")

    pair_path = PROCESSED_DIR / dataset_name / "pairs.csv"

    if not pair_path.exists():
        print(f"❌ 找不到文件: {pair_path}")
        return

    df = pd.read_csv(pair_path)

    print(f"文件: {pair_path}")
    print(f"行数: {len(df)}")
    print(f"列数: {len(df.columns)}")

    # 1. 检查列
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in REQUIRED_COLUMNS]

    if missing_cols:
        print(f"❌ 缺少列: {missing_cols}")
    else:
        print("✅ 必要列完整")

    if extra_cols:
        print(f"额外列: {extra_cols}")

    # 2. 基本统计
    print(f"drug 数量: {df['drug_id'].nunique()}")
    print(f"target 数量: {df['target_id'].nunique()}")

    print("label 分布:")
    print(df["label"].value_counts().sort_index())

    # 3. 检查 label
    bad_labels = df[~df["label"].isin([0, 1])]
    if len(bad_labels) > 0:
        print(f"❌ 非 0/1 label 数量: {len(bad_labels)}")
    else:
        print("✅ label 只有 0/1")

    # 4. 检查空值
    important_cols = ["pair_id", "drug_id", "target_id", "label", "smiles", "sequence"]
    null_counts = df[important_cols].isna().sum()
    print("关键列空值数量:")
    print(null_counts)

    if null_counts.sum() == 0:
        print("✅ 关键列没有空值")
    else:
        print("❌ 关键列存在空值")

    # 5. 检查空字符串
    for col in ["pair_id", "drug_id", "target_id", "smiles", "sequence"]:
        empty_count = (df[col].astype(str).str.strip() == "").sum()
        if empty_count > 0:
            print(f"❌ {col} 空字符串数量: {empty_count}")

    # 6. 检查 pair_id 是否重复
    dup_pair = df["pair_id"].duplicated().sum()
    if dup_pair == 0:
        print("✅ pair_id 没有重复")
    else:
        print(f"❌ pair_id 重复数量: {dup_pair}")

    # 7. 检查 drug-target pair 是否重复
    dup_dt = df[["drug_id", "target_id"]].duplicated().sum()
    if dup_dt == 0:
        print("✅ drug-target pair 没有重复")
    else:
        print(f"⚠️ drug-target pair 重复数量: {dup_dt}")

    # 8. 检查 seq_len 是否正确
    real_len = df["sequence"].astype(str).str.len()
    mismatch_len = (real_len != df["seq_len"]).sum()
    if mismatch_len == 0:
        print("✅ seq_len 与 sequence 长度一致")
    else:
        print(f"❌ seq_len 不一致数量: {mismatch_len}")

    # 9. 检查 image/graph 文件夹是否存在
    image_dir = PROCESSED_DIR / dataset_name / "images"
    graph_dir = PROCESSED_DIR / dataset_name / "graphs"

    print(f"image_dir 是否存在: {image_dir.exists()} -> {image_dir}")
    print(f"graph_dir 是否存在: {graph_dir.exists()} -> {graph_dir}")

    # 当前阶段 images/graphs 为空是正常的
    print("提示: 现在 images 和 graphs 为空是正常的，下一步才生成。")

    print("\n前 3 行:")
    print(df.head(3))


def main():
    print(f"ROOT: {ROOT}")
    print(f"PROCESSED_DIR: {PROCESSED_DIR}")

    for dataset_name in DATASETS:
        check_one_dataset(dataset_name)

    print("\n全部 pairs.csv 检查完成。")


if __name__ == "__main__":
    main()