"""Frozen CMU-MOSI audio quality and corruption study. Run in pytorch_gpu."""
import argparse
from pathlib import Path
import pickle
import runpy

from audio_features import audio_inputs
from plot_quality import draw_quality
import numpy as np
import pandas as pd
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--project", type=Path, default=Path("D:/MultimodalResearch/MMRobustM"))
args = parser.parse_args()
out = Path(__file__).resolve().parent / "quality"
out.mkdir(exist_ok=True)
torch.set_num_threads(2)
ctx = runpy.run_path(str(args.project / "scripts/diagnose_baseline.py"))
# 本脚本使用冻结的原始基线检查点，重点做诊断，不在这里训练模型。
model, data, prepare = ctx["model"], ctx["data"], ctx["prepare_features"]
norm = ctx["checkpoint"]["normalization"]["audio"]
mu, sd = (norm[k].numpy() for k in ("mean", "std"))
train = prepare("train","audio").numpy()
lo, hi = train.min(0), train.max(0)
# 回溯异常片段的原始帧、池化特征和训练标准差，检查标准化极值的来源。
sid = "tIrG4oNLFzE[10]"
index = list(data["test"]["id"]).index(sid)
with open(args.project / "data/CMU-MOSI/mosi_raw.pkl","rb") as f:
    raw = pickle.load(f)["test"]
raw_seq = raw["audio"][list(raw["id"]).index(sid)]
seq = data["test"]["audio"][index]
pooled = seq[np.any(seq!=0,axis=1)].mean(0)
z = (pooled-mu)/sd
trace = pd.DataFrame(dict(dim=np.arange(len(z)),pooled=pooled,mean=mu,std_used=sd,z=z,
                          train_z_min=lo,train_z_max=hi,raw_min=np.nanmin(raw_seq,axis=0),
                          raw_max=np.nanmax(raw_seq,axis=0),nonfinite=(~np.isfinite(raw_seq)).sum(0)))
trace.iloc[np.argsort(-abs(z))].to_csv(out/"trace.csv",index=False)
pd.DataFrame(raw_seq).to_csv(out/"trace_time_steps.csv",index_label="step")
del raw

records, rules = [], []
for condition in ["intact","block50","missing"]:
    settings = {}
    for split in ["valid","test"]:
        t,v = [prepare(split,m) for m in ("text","vision")]
        y = data[split]["labels"]
        a,entropy = audio_inputs(data[split]["audio"],condition,np.random.default_rng(2026),mu,sd)
        def predict(audio):
            # 保持文本、视觉和模型参数不变，只替换音频输入。
            with torch.no_grad():
                return model(t,torch.from_numpy(audio),v).numpy()
        fixed = predict(a)
        removed = predict(np.zeros_like(a))
        # range 分数越低表示标准化池化特征的最大绝对值越大；它只是异常程度代理量。
        scores = {"entropy":entropy, "range":1/(1+np.max(abs(a),axis=1))}
        predictions = {"fixed":fixed,"clip":predict(np.clip(a,lo,hi)),"removed":removed}
        groups = {}
        for name,q in scores.items():
            # 每种退化条件只在验证集选低分阈值及插值系数，之后原样用于测试集。
            if split=="valid":
                threshold = np.quantile(q,.25)
                low = q<=threshold
                factors = [1.,.75,.5,.25,0.]
                mae = [np.mean(abs(np.where(low,removed+b*(fixed-removed),fixed)-y)) for b in factors]
                factor = factors[np.argmin(mae)]
                settings[name] = threshold,factor
                rules.append(dict(condition=condition,score=name,threshold=threshold,factor=factor))
            threshold,factor = settings[name]
            groups[name] = q<=threshold
            predictions[name] = np.where(groups[name],removed+factor*(fixed-removed),fixed)
        # 逐方法记录预测、误差、质量分组和音频移除前后的条件贡献。
        for method,p in predictions.items():
            records.append(pd.DataFrame(dict(split=split,condition=condition,method=method,
                id=data[split]["id"],label=y,pred=p,error=abs(p-y),entropy=entropy,
                range_quality=scores["range"],low_entropy=groups["entropy"],low_range=groups["range"],
                contribution=abs(removed-y)-abs(fixed-y),worsening=abs(p-y)-abs(fixed-y))))
df = pd.concat(records,ignore_index=True)
df["video"] = df.id.str.rsplit("[",n=1).str[0]
assert np.isfinite(df.pred).all()
assert df[df.condition=="missing"].groupby(["split","id"]).pred.nunique().max()==1
df.to_csv(out/"samples.csv",index=False)
pd.DataFrame(rules).to_csv(out/"rules.csv",index=False)
# 仅当原始音频本来有帮助、而处理策略又使误差上升时，计为“有益信息被损伤”。
df["helped_then_hurt"] = (df.contribution>0)&(df.worsening>1e-6)
summary = df.groupby(["split","condition","method"]).agg(mae=("error","mean"),median=("error","median"),helped_then_hurt=("helped_then_hurt","sum"))
summary.to_csv(out/"summary.csv")
df.groupby(["split","condition","method","video"]).error.agg(["size","mean","sum"]).to_csv(out/"videos.csv")
# 只在测试集固定输入策略上统计：每个质量分组中保留音频能否降低误差。
test = df[(df.split=="test")&(df.method=="fixed")&(df.condition!="missing")]
bins = []
for name in scores:
    for (cond,low),g in test.groupby(["condition","low_"+name]):
        bins.append(dict(score=name,condition=cond,low=low,n=len(g),positive=(g.contribution>0).sum(),rate=(g.contribution>0).mean()))
pd.DataFrame(bins).to_csv(out/"groups.csv",index=False)
draw_quality(out)
