import pickle
from pathlib import Path

import numpy as np

# ==========================
# 1. 输入输出路径及数据字段约定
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
# 3. 分别清洗 train、valid、test；这里不重新划分数据集
# ==========================

for split in SPLITS:

    print(f"\n{'=' * 60}")
    print(f"正在处理：{split}")
    print("=" * 60)

    subset = raw_data[split]
    processed_data[split] = {}

    # 样本数量
    n_samples = len(subset["id"])

    # 保留原始片段 ID，供后续按视频检查泄漏及追踪错误样本。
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

        # 将 NaN/Inf 置零以保证后续数值计算可用；同时记录数量用于数据质量检查。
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

        # 统计全零帧。基线脚本会把全零特征帧视作 padding/无效帧。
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

    # 这里只报告非零时间步数量及模态间位置一致率，不将其写成新的长度标注。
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

    # 展示少量样本的有效位置，便于人工核对 padding 是否符合预期。
    print("\n前五个样本的文本非零位置：")

    for i in range(min(5, n_samples)):
        positions = np.flatnonzero(text_nonzero[i])
        print(f"样本 {i}: {positions.tolist()}")

    # --------------------------
    # 3.3 标签整理为每个片段一个有限的浮点数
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
# 4. 检查不同 split 没有重复片段 ID，避免相同样本被用于训练和评估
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
# 5. 保存结构化清洗结果，后续训练脚本直接读取此文件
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