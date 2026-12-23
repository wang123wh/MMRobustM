import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]

# 诊断必须使用与训练时相同的清洗数据、网络结构和标准化统计量。
with open(
    ROOT / "data/CMU-MOSI/processed/mosi_clean.pkl",
    "rb"
) as f:
    data = pickle.load(f)

checkpoint = torch.load(
    ROOT / "results/baseline/best_model.pt",
    map_location="cpu",
    weights_only=True
)


class MultimodalMLP(nn.Module):
    """与 train_baseline.py 同构的模型，用于加载已有检查点做误差诊断。"""

    def __init__(self):
        super().__init__()

        self.text_encoder = nn.Sequential(
            nn.Linear(300, 64), nn.ReLU()
        )

        self.audio_encoder = nn.Sequential(
            nn.Linear(74, 64), nn.ReLU()
        )

        self.vision_encoder = nn.Sequential(
            nn.Linear(35, 64), nn.ReLU()
        )

        self.fusion = nn.Sequential(
            nn.Linear(192, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, text, audio, vision):

        h = torch.cat([
            self.text_encoder(text),
            self.audio_encoder(audio),
            self.vision_encoder(vision)
        ], dim=1)

        return self.fusion(h).squeeze(-1)


model = MultimodalMLP()

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


def prepare_features(split, modality):
    """按检查点的训练统计量标准化；全零序列保留缺失输入语义。"""

    x = data[split][modality]

    # 与训练阶段保持一致：全零帧是 padding，不参与片段级均值池化。
    mask = np.any(x != 0, axis=-1, keepdims=True)

    count = mask.sum(axis=1)

    pooled = (
        (x * mask).sum(axis=1)
        / np.maximum(count, 1)
    ).astype(np.float32)

    mean = checkpoint["normalization"][modality]["mean"].numpy()

    std = checkpoint["normalization"][modality]["std"].numpy()

    # 使用检查点保存的训练统计量，不能在验证/测试集重新拟合标准化参数。
    x = (pooled - mean) / std

    x[count.squeeze(-1) == 0] = 0

    print(f"\n{modality} 标准化特征：")
    print("最小值：", x.min())
    print("最大值：", x.max())
    print("绝对值超过 10 的元素：", np.sum(np.abs(x) > 10))

    return torch.from_numpy(x.astype(np.float32))


# 不使用测试集调参；这里仅检查已训练模型在 valid/test 上的预测和异常样本。
for split in ["valid", "test"]:

    print("\n" + "=" * 50)
    print("诊断数据集：", split)
    print("=" * 50)

    text = prepare_features(split, "text")
    audio = prepare_features(split, "audio")
    vision = prepare_features(split, "vision")

    with torch.no_grad():

        pred = model(
            text, audio, vision
        ).numpy()

    labels = data[split]["labels"]

    errors = np.abs(pred - labels)

    print("\n预测值统计：")
    print("最小值：", pred.min())
    print("最大值：", pred.max())
    print("平均值：", pred.mean())
    print("标准差：", pred.std())

    print("超出 [-3, 3] 的数量：",
          np.sum(np.abs(pred) > 3))

    print("MAE：", errors.mean())
    print("中位绝对误差：", np.median(errors))

    print("绝对误差 95% 分位数：",
          np.quantile(errors, 0.95))

    median = np.median(data["train"]["labels"])

    print("训练标签中位数常量基线 MAE：",
          np.abs(labels - median).mean())

    print("\n预测误差最大的五个样本：")

    worst = np.argsort(errors)[-5:][::-1]

    for i in worst:

        print(
            "ID:", data[split]["id"][i],
            "真实值:", round(float(labels[i]), 4),
            "预测值:", round(float(pred[i]), 4),
            "绝对误差:", round(float(errors[i]), 4)
        )