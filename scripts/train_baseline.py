import copy
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score


# ==================================================
# 1. 实验配置：固定随机种子和超参数，便于复现实验
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT_DIR / "data" / "CMU-MOSI"
    / "processed" / "mosi_clean.pkl"
)

RESULT_DIR = ROOT_DIR / "results" / "baseline"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 32
EPOCHS = 40
LR = 0.001
HIDDEN_DIM = 64

MODALITIES = ["text", "audio", "vision"]
SPLITS = ["train", "valid", "test"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("运行设备：", DEVICE)


# ==================================================
# 2. 加载 prepare_mosi.py 生成的清洗数据
# ==================================================

with open(DATA_PATH, "rb") as f:
    data = pickle.load(f)

print("数据加载成功")


# ==================================================
# 3. 视频级数据泄漏检查
# 同一视频可能拆成多个片段，因此比较 ID 时去掉 [片段编号] 后缀。
# ==================================================

video_ids = {}

for split in SPLITS:
    video_ids[split] = {
        sid.rsplit("[", 1)[0]
        for sid in data[split]["id"]
    }

    print(
        f"{split} 视频数量：",
        len(video_ids[split])
    )

for a, b in [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test")
]:
    overlap = video_ids[a] & video_ids[b]

    print(f"{a}-{b} 重复视频：", len(overlap))

    assert not overlap, "发现跨数据集视频 ID 重复"


# ==================================================
# 4. Masked Mean Pooling：忽略全零时间步，将变长帧序列压成片段级向量
# ==================================================

def masked_mean_pooling(x):

    # 输入形状为 [样本数, 时间步, 特征维度]；mask 形状为 [样本数, 时间步, 1]。
    # 全零特征帧视作 padding，不参与池化。
    mask = np.any(
        x != 0,
        axis=-1,
        keepdims=True
    )

    # 非零时间步数量
    count = mask.sum(axis=1)

    # 对没有任何有效帧的样本，分母至少为 1，避免产生 NaN/Inf。
    safe_count = np.maximum(count, 1)

    # 对非零时间步取平均
    pooled = (x * mask).sum(axis=1) / safe_count

    # 单独保留可用性标记，后续标准化时用它恢复“整路缺失”的零向量。
    available = count.squeeze(-1) > 0

    return pooled.astype(np.float32), available


features = {}
availability = {}

for split in SPLITS:

    features[split] = {}
    availability[split] = {}

    for modality in MODALITIES:

        pooled, available = masked_mean_pooling(
            data[split][modality]
        )

        features[split][modality] = pooled
        availability[split][modality] = available

        print(
            split,
            modality,
            pooled.shape,
            "全零样本：",
            int((~available).sum())
        )


# ==================================================
# 5. 特征标准化：统计量只从训练集估计，避免验证/测试信息泄漏
# ==================================================

normalization = {}

for modality in MODALITIES:

    train_x = features["train"][modality]

    valid_rows = availability["train"][modality]

    mean = train_x[valid_rows].mean(axis=0)
    std = train_x[valid_rows].std(axis=0)

    # 极小标准差会放大标准化值；将其替换为 1，避免除零或数值爆炸。
    std = np.where(std < 1e-6, 1.0, std)

    normalization[modality] = {
        "mean": torch.from_numpy(mean.copy()),
        "std": torch.from_numpy(std.copy())
    }

    for split in SPLITS:

        x = features[split][modality]

        x = (x - mean) / std

        # 均值方差变换会把原始零变成非零；此处恢复缺失模态的零输入约定。
        x[~availability[split][modality]] = 0

        features[split][modality] = x.astype(
            np.float32
        )

        assert np.isfinite(x).all()

print("特征标准化完成")


# ==================================================
# 6. 构建 Dataset/DataLoader；每个样本按 text、audio、vision、label 顺序返回
# ==================================================

def create_dataloader(split, shuffle=False):

    dataset = TensorDataset(

        torch.from_numpy(
            features[split]["text"]
        ),

        torch.from_numpy(
            features[split]["audio"]
        ),

        torch.from_numpy(
            features[split]["vision"]
        ),

        torch.from_numpy(
            data[split]["labels"]
        ).float()
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0
    )


train_loader = create_dataloader(
    "train",
    shuffle=True
)

valid_loader = create_dataloader("valid")
test_loader = create_dataloader("test")

print("DataLoader 构建成功")

# 检查一个 batch
text, audio, vision, labels = next(
    iter(train_loader)
)

print("\n首个 Batch：")
print("Text:", text.shape)
print("Audio:", audio.shape)
print("Vision:", vision.shape)
print("Labels:", labels.shape)


# ==================================================
# 7. 定义基线：每模态独立编码，拼接后用 MLP 回归连续情感分数
# ==================================================

class MultimodalMLP(nn.Module):

    def __init__(self):

        super().__init__()

        self.text_encoder = nn.Sequential(
            nn.Linear(300, HIDDEN_DIM),
            nn.ReLU()
        )

        self.audio_encoder = nn.Sequential(
            nn.Linear(74, HIDDEN_DIM),
            nn.ReLU()
        )

        self.vision_encoder = nn.Sequential(
            nn.Linear(35, HIDDEN_DIM),
            nn.ReLU()
        )

        self.fusion = nn.Sequential(
            nn.Linear(HIDDEN_DIM * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, text, audio, vision):

        # 各模态先投影到同一隐层维度，再进行早期拼接融合。
        h_t = self.text_encoder(text)
        h_a = self.audio_encoder(audio)
        h_v = self.vision_encoder(vision)

        fused = torch.cat(
            [h_t, h_a, h_v],
            dim=1
        )

        output = self.fusion(fused)

        return output.squeeze(-1)


model = MultimodalMLP().to(DEVICE)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR
)

print("\n模型结构：")
print(model)


# ==================================================
# 8. 评估函数只做前向预测，返回 MAE 及逐样本预测/标签
# ==================================================

@torch.no_grad()
def evaluate(loader):

    model.eval()

    predictions = []
    targets = []

    for text, audio, vision, labels in loader:

        text = text.to(DEVICE)
        audio = audio.to(DEVICE)
        vision = vision.to(DEVICE)

        outputs = model(text, audio, vision)

        predictions.append(outputs.cpu().numpy())
        targets.append(labels.numpy())

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)

    mae = np.mean(
        np.abs(predictions - targets)
    )

    return float(mae), predictions, targets


# ==================================================
# 9. 以 MSE 训练；每轮用验证 MAE 选择检查点
# ==================================================

best_val_mae = float("inf")
best_state = None
best_epoch = 0

print("\n开始训练基线模型")

for epoch in range(1, EPOCHS + 1):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for text, audio, vision, labels in train_loader:

        text = text.to(DEVICE)
        audio = audio.to(DEVICE)
        vision = vision.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(text, audio, vision)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_n = labels.size(0)

        total_loss += loss.item() * batch_n
        total_samples += batch_n

    train_loss = total_loss / total_samples

    val_mae, _, _ = evaluate(valid_loader)

    # 根据验证集 MAE 选择最佳模型
    if val_mae < best_val_mae:

        best_val_mae = val_mae
        best_epoch = epoch

        best_state = copy.deepcopy(
            model.state_dict()
        )

    print(
        f"Epoch [{epoch:02d}/{EPOCHS}] | "
        f"Train MSE: {train_loss:.4f} | "
        f"Val MAE: {val_mae:.4f}"
    )


# ==================================================
# 10. 恢复验证集最优权重后只在测试集评估一次
# ==================================================

model.load_state_dict(best_state)

test_mae, predictions, targets = evaluate(
    test_loader
)

# Pearson 相关系数
if predictions.std() > 0 and targets.std() > 0:

    corr = np.corrcoef(
        predictions,
        targets
    )[0, 1]

else:
    corr = float("nan")

# 二分类评价：排除真实标签为 0 的中性样本，比较预测/标签的正负方向。
nonzero = targets != 0

pred_class = (
    predictions[nonzero] >= 0
).astype(int)

true_class = (
    targets[nonzero] > 0
).astype(int)

acc2 = accuracy_score(
    true_class,
    pred_class
)

f1 = f1_score(
    true_class,
    pred_class,
    average="weighted",
    zero_division=0
)


# ==================================================
# 11. 保存权重和标准化统计量；诊断脚本需用同一统计量复现输入
# ==================================================

torch.save(
    {
        "model_state_dict": {
            k: v.cpu()
            for k, v in best_state.items()
        },
        "normalization": normalization,
        "seed": SEED,
        "hidden_dim": HIDDEN_DIM,
        "best_epoch": best_epoch,
        "best_val_mae": best_val_mae
    },
    RESULT_DIR / "best_model.pt"
)


# ==================================================
# 12. 输出连续回归和二分类指标，以及最终检查点位置
# ==================================================

print("\n" + "=" * 60)
print("CMU-MOSI 基线实验结果")
print("=" * 60)

print("Best Epoch:", best_epoch)
print(f"Best Val MAE: {best_val_mae:.4f}")
print(f"Test MAE: {test_mae:.4f}")
print(f"Test Corr: {corr:.4f}")
print(f"Test Acc-2: {acc2:.2%}")
print(f"Test F1: {f1:.2%}")

print("\n模型保存位置：")
print(RESULT_DIR / "best_model.pt")

print("\n实验完成！")