"""Post-hoc sensitivity check with the frozen original checkpoint."""
from pathlib import Path
import csv
import runpy
import sys
import torch
import numpy as np

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path("D:/MultimodalResearch/MMRobustM")
ctx = runpy.run_path(str(root/"scripts/diagnose_baseline.py"))
torch.set_num_threads(2)
prepare = ctx["prepare_features"]
train = prepare("train","audio")
# 限幅上下界只由训练集确定；原始、限幅、移除三种输入共用同一冻结模型。
lo,hi = train.amin(0),train.amax(0)
rows = []
with torch.no_grad():
    for s in ["valid","test"]:
        # 文本、视觉不变，只替换音频，隔离音频极端值对预测的影响。
        t,a,v = [prepare(s,m) for m in ["text","audio","vision"]]
        for cond,audio in [("original",a),("train_range",a.clamp(lo,hi)),("remove_audio",torch.zeros_like(a))]:
            p = ctx["model"](t,audio,v).numpy()
            for sid,label,pred in zip(ctx["data"][s]["id"],ctx["data"][s]["labels"],p):
                rows.append(dict(split=s,id=sid,condition=cond,label=float(label),prediction=float(pred),abs_error=abs(float(pred)-float(label))))
with Path(__file__).with_name("audio_check.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
