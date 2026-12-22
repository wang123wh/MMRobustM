import pickle
from pathlib import Path

import numpy as np

# ==========================
# 1. 路径配置
# ==========================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "CMU-MOSI" / "mosi_raw.pkl"

SAVE_DIR = ROOT_DIR / "data" / "CMU-MOSI" / "processed"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

SAVE_PATH = SAVE_DIR / "mosi_clean.pkl"

MODALITIES = ["text", "audio", "vision"]
SPLITS = ["train", "valid", "test"]

# ==========================
# 2. 读取原始数据
# ==========================

with open(DATA_PATH, "rb") as f:
    raw_data = pickle.load(f)

print("=" * 60)
print("开始 CMU-MOSI 数据预处理")
print("=" * 60)

processed_data = {}
split_ids = {}

# ==========================
# 3. 分别处理三个数据集
# ==========================

for split in SPLITS:

    print(f"\n{'=' * 60}")
    print(f"正在处理：{split}")
    print("=" * 60)

    subset = raw_data[split]
    processed_data[split] = {}

    # 样本数量
    n_samples = len(subset["id"])

    # 检查并保留样本 ID
    ids = list(subset["id"])
    split_ids[split] = set(ids)

    assert len(split_ids[split]) == n_samples, \
        f"{split} 中存在重复样本 ID"

    processed_data[split]["id"] = ids

    print("样本数量：", n_samples)
    print("样本 ID 示例：", ids[:3])

    # --------------------------
    # 3.1 三种模态的数据清洗
    # --------------------------

    for modality in MODALITIES:

        x = np.asarray(
            subset[modality],
            dtype=np.float32
        )

        assert x.shape[0] == n_samples

        abnormal_count = np.sum(~np.isfinite(x))

        # 清洗 NaN 和 Inf
        x = np.nan_to_num(
            x,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        assert np.isfinite(x).all()

        processed_data[split][modality] = x

        print(f"\n模态：{modality}")
        print("特征形状：", x.shape)
        print("数据类型：", x.dtype)
        print("已清理异常数值：", abnormal_count)

        # 检查全零时间步
        zero_steps = np.all(x == 0, axis=-1)

        print("全零时间步比例：",
              f"{zero_steps.mean():.2%}")

        print("全零样本数量：",
              np.all(zero_steps, axis=1).sum())

    # --------------------------
    # 3.2 检查序列填充情况
    # --------------------------

    text = processed_data[split]["text"]
    audio = processed_data[split]["audio"]
    vision = processed_data[split]["vision"]

    text_nonzero = np.any(text != 0, axis=-1)
    audio_nonzero = np.any(audio != 0, axis=-1)
    vision_nonzero = np.any(vision != 0, axis=-1)

    # 暂时只统计，不直接认定为有效长度
    lengths = text_nonzero.sum(axis=1)

    print("\n文本非零时间步统计：")
    print("最少：", lengths.min())
    print("最多：", lengths.max())
    print("平均：", round(lengths.mean(), 2))

    print("文本全零样本：",
          np.sum(lengths == 0))

    print("文本与音频非零位置一致率：",
          f"{np.mean(text_nonzero == audio_nonzero):.2%}")

    print("文本与视觉非零位置一致率：",
          f"{np.mean(text_nonzero == vision_nonzero):.2%}")

    # 展示前五个样本的非零位置
    print("\n前五个样本的文本非零位置：")

    for i in range(min(5, n_samples)):
        positions = np.flatnonzero(text_nonzero[i])
        print(f"样本 {i}: {positions.tolist()}")

    # --------------------------
    # 3.3 标签处理
    # --------------------------

    labels = np.asarray(
        subset["labels"],
        dtype=np.float32
    ).reshape(-1)

    assert len(labels) == n_samples
    assert np.isfinite(labels).all()

    processed_data[split]["labels"] = labels

    print("\n标签检查：")
    print("标签形状：", labels.shape)
    print("正情感样本：", np.sum(labels > 0))
    print("负情感样本：", np.sum(labels < 0))
    print("中性情感样本：", np.sum(labels == 0))

# ==========================
# 4. 检查不同数据集的 ID 交集
# ==========================

print("\n" + "=" * 60)
print("数据划分检查")
print("=" * 60)

for a, b in [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test")
]:

    overlap = split_ids[a] & split_ids[b]

    print(f"{a} 与 {b} 重复 ID 数量：", len(overlap))

    assert len(overlap) == 0, \
        f"{a} 与 {b} 存在重复 ID"

# ==========================
# 5. 保存清洗后的数据
# ==========================

with open(SAVE_PATH, "wb") as f:

    pickle.dump(
        processed_data,
        f,
        protocol=pickle.HIGHEST_PROTOCOL
    )

print("\n" + "=" * 60)
print("CMU-MOSI 数据预处理完成")
print("=" * 60)

print("保存路径：", SAVE_PATH)
print("文件大小：",
      f"{SAVE_PATH.stat().st_size / 1024**2:.2f} MB")