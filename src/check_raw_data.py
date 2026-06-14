import os
import pandas as pd


ROOT = r"D:\EUQTri_DTI"
DATASET_DIR = os.path.join(ROOT, "dataset")


def inspect_csv(csv_path):
    print("=" * 100)
    print(f"文件: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"读取失败: {e}")
        return

    print(f"行数: {len(df)}")
    print(f"列数: {len(df.columns)}")
    print("列名:")
    for col in df.columns:
        print(f"  - {col}")

    print("\n前 3 行:")
    print(df.head(3))


def main():
    if not os.path.exists(DATASET_DIR):
        print(f"找不到 dataset 文件夹: {DATASET_DIR}")
        return

    print(f"正在检查: {DATASET_DIR}")

    csv_files = []

    for root, dirs, files in os.walk(DATASET_DIR):
        for file in files:
            if file.lower().endswith(".csv"):
                csv_files.append(os.path.join(root, file))

    if not csv_files:
        print("没有找到 csv 文件")
        return

    print(f"共找到 {len(csv_files)} 个 CSV 文件\n")

    for csv_path in csv_files:
        inspect_csv(csv_path)


if __name__ == "__main__":
    main()