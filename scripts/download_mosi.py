
import os
from mmsdk import mmdatasdk

# 项目数据保存目录
DATA_DIR = r"D:\MultimodalResearch\MMRobustM\data\CMU-MOSI\raw"

os.makedirs(DATA_DIR, exist_ok=True)

# 选择三种模态
features = {
    "glove_vectors": mmdatasdk.cmu_mosi.highlevel["glove_vectors"],
    "COVAREP": mmdatasdk.cmu_mosi.highlevel["COVAREP"],
    "FACET_4.2": mmdatasdk.cmu_mosi.highlevel["FACET_4.2"],
}

print("=" * 50)
print("开始下载 CMU-MOSI 三模态特征")
print("=" * 50)

# 下载三种模态特征
mosi = mmdatasdk.mmdataset(features, DATA_DIR)

print("\n三种模态特征下载完成！")

# 下载情感标签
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
