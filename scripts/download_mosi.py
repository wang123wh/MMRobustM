
import os
from mmsdk import mmdatasdk

# 该脚本通过 SDK 下载 .csd 特征文件；它不会生成 prepare_mosi.py 所需的 mosi_raw.pkl。
DATA_DIR = r"D:\MultimodalResearch\MMRobustM\data\CMU-MOSI\raw"

os.makedirs(DATA_DIR, exist_ok=True)

# 将 SDK 中的标准数据配方映射为本实验使用的文本、音频和视觉特征。
features = {
    "glove_vectors": mmdatasdk.cmu_mosi.highlevel["glove_vectors"],
    "COVAREP": mmdatasdk.cmu_mosi.highlevel["COVAREP"],
    "FACET_4.2": mmdatasdk.cmu_mosi.highlevel["FACET_4.2"],
}

print("=" * 50)
print("开始下载 CMU-MOSI 三模态特征")
print("=" * 50)

# mmdataset 按配方下载并加载三种特征序列。
mosi = mmdatasdk.mmdataset(features, DATA_DIR)

print("\n三种模态特征下载完成！")

# 标签单独加入同一数据集，便于后续对齐或检查。
print("\n开始下载情感标签...")

mosi.add_computational_sequences(
    mmdatasdk.cmu_mosi.labels,
    DATA_DIR
)

print("\n情感标签下载完成！")

# 输出数据序列
print("\n当前数据序列：")

for key in mosi.keys():
    print(" -", key)

print("\n数据保存目录：", DATA_DIR)
print("\n下载流程结束！")
