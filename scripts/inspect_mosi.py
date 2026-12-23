import pickle
from pathlib import Path
import numpy as np

# 根据脚本位置定位项目根目录，避免依赖运行命令时所在的当前目录。
ROOT_DIR = Path(__file__).resolve().parents[1]

# 预期输入是包含 train/valid/test 字典的原始 CMU-MOSI pickle 文件。
DATA_PATH = ROOT_DIR / "data" / "CMU-MOSI" / "mosi_raw.pkl"

print("=" * 60)
print("CMU-MOSI 数据集检查")
print("=" * 60)

# 1. 先验证输入文件，给出明确路径错误，避免后续 pickle.load 报难以定位的异常。
if not DATA_PATH.is_file():
    raise FileNotFoundError(f"找不到数据文件：{DATA_PATH}")

print(f"文件路径：{DATA_PATH}")
print(f"文件大小：{DATA_PATH.stat().st_size / 1024**2:.2f} MB")

# 2. 载入对象后逐层检查结构；pickle 仅应读取可信来源的数据文件。
print("\n正在加载数据集...")

with open(DATA_PATH, "rb") as f:
    data = pickle.load(f)

print("数据加载成功！")

# 3. 原始数据应为字典，顶层通常包含 train、valid、test。
print("\n" + "=" * 60)
print("一、数据集整体结构")
print("=" * 60)

print("数据类型：", type(data))

if not isinstance(data, dict):
    raise TypeError("数据集不是字典，请检查实际数据格式。")

print("顶层字段：", list(data.keys()))

# 4. 分别打印每个 split 的字段和数组统计，定位形状或非有限值异常。
for split in ["train", "valid", "test"]:

    if split not in data:
        print(f"\n未找到 {split} 数据集")
        continue

    subset = data[split]

    print("\n" + "=" * 60)
    print(f"数据划分：{split}")
    print("=" * 60)

    if not isinstance(subset, dict):
        print("数据类型：", type(subset))
        continue

    print("包含字段：", list(subset.keys()))

    for key, value in subset.items():

        print(f"\n字段名称：{key}")
        print("数据类型：", type(value))

        # 检查数组类型的数据
        if isinstance(value, np.ndarray):

            print("数据形状：", value.shape)
            print("元素类型：", value.dtype)

            if np.issubdtype(value.dtype, np.number):
                print("NaN 数量：", np.isnan(value).sum())
                print("Inf 数量：", np.isinf(value).sum())

                finite = value[np.isfinite(value)]

                if finite.size > 0:
                    print("最小值：", finite.min())
                    print("最大值：", finite.max())
                    print("平均值：", finite.mean())

        elif isinstance(value, (list, tuple)):
            print("元素数量：", len(value))

            if len(value) > 0:
                print("首个元素类型：", type(value[0]))

print("\n" + "=" * 60)
print("CMU-MOSI 数据检查完成")
print("=" * 60)