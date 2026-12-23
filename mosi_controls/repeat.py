"""交叉复验三个模型种子和三个测试遮挡种子；先运行 run.py --joint-checkpoints。"""
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
import torch
from audio_features import audio_inputs

base = Path(__file__).resolve().parent
folder = base/"repeat"
torch.set_num_threads(2)
ctx = runpy.run_path(str(base.parent/"scripts/diagnose_baseline.py"))
# 复用统一的特征准备流程和模型定义，随后替换为 run.py 训练的各随机种子权重。
data, prepare, model = ctx["data"], ctx["prepare_features"], ctx["model"]
norm = ctx["checkpoint"]["normalization"]["audio"]
mu,sd = (norm[k].numpy() for k in ("mean","std"))
train = prepare("train","audio").numpy()
lo,hi = train.min(0),train.max(0)
features = {s:[prepare(s,m) for m in ("text","vision")] for s in ("valid","test")}
records, rules = [], []
prior = pd.read_csv(base/"metrics.csv")
for seed in [42,43,44]:
    # 每个模型种子分别评估，避免把不同训练权重混作同一个模型。
    model.load_state_dict(torch.load(folder/f"joint_{seed}.pt",map_location="cpu",weights_only=True))
    model.eval()
    for condition in ["intact","block50","missing"]:
        settings = {}
        # 验证遮挡固定为 2026；block50 的测试遮挡使用 2026/27/28 三个位置。
        # 同一模型的不同测试遮挡位置复用同一组验证规则。
        for split,mask in [("valid",2026)]+[("test",k) for k in ([2026,2027,2028] if condition=="block50" else [2026])]:
            t,v = features[split]
            y = data[split]["labels"]
            a,entropy = audio_inputs(data[split]["audio"],condition,np.random.default_rng(mask),mu,sd)
            def predict(audio):
                # 只改变音频张量，文本、视觉和模型权重保持不变。
                with torch.no_grad():
                    return model(t,torch.from_numpy(audio),v).numpy()
            fixed = predict(a)
            removed = predict(np.zeros_like(a))
            preds = dict(fixed=fixed,removed=removed,clip=predict(np.clip(a,lo,hi)))
            for method,q in [("entropy",entropy),("range",1/(1+abs(a).max(axis=1)))]:
                if split=="valid":
                    # 低分定义为验证集下四分位；在候选 factor 中用验证 MAE 选规则。
                    threshold=np.quantile(q,.25)
                    factors=[1.,.75,.5,.25,0.]
                    losses=[abs(np.where(q<=threshold,removed+f*(fixed-removed),fixed)-y).mean() for f in factors]
                    settings[method]=threshold,factors[np.argmin(losses)]
                    rules.append((seed,condition,method,*settings[method]))
                threshold,factor=settings[method]
                # 低分样本在“移除音频预测”和“当前音频预测”之间插值，其余样本不变。
                preds[method]=np.where(q<=threshold,removed+factor*(fixed-removed),fixed)
            if split=="valid":
                continue
            if condition=="intact":
                # 完整输入下的预测应与 run.py 记录一致，防止检查点/预处理错配。
                target=prior.query("source=='rerun' and train=='joint' and test=='text+audio+vision' and seed==@seed").mae.item()
                assert abs(abs(fixed-y).mean()-target)<1e-4
            for method,p in preds.items():
                assert np.isfinite(p).all()
                if condition=="missing":
                    np.testing.assert_allclose(p,removed,atol=1e-6)
                err=abs(p-y)
                # helped 标记完整音频是否优于移除音频；hurt 标记处理策略是否伤害了该样本。
                helped=abs(fixed-y)<abs(removed-y)
                records.append(pd.DataFrame(dict(seed=seed,mask=mask,condition=condition,method=method,
                    id=data[split]["id"],label=y,pred=p,error=err,helped=helped,
                    helped_then_hurt=helped&(err>abs(fixed-y)+1e-6))))
df=pd.concat(records,ignore_index=True)
# 从片段 ID 中去掉 [片段编号]，用于按原始视频聚合，检查收益是否集中在少数视频。
df["video"]=df.id.str.rsplit("[",n=1).str[0]
df.to_csv(folder/"samples.csv.gz",index=False)
pd.DataFrame(rules,columns=["seed","condition","method","threshold","factor"]).to_csv(folder/"rules.csv",index=False)
keys=["seed","mask","condition","method"]
summary=df.groupby(keys).agg(mae=("error","mean"),helped=("helped","sum"),hurt=("helped_then_hurt","sum"))
summary.to_csv(folder/"runs.csv")
# 先汇总每段视频，便于检查总体改善是否集中于少数视频。
df.groupby(keys+["video"]).error.agg(["mean","size"]).to_csv(folder/"videos.csv")
print(summary.groupby(["condition","method"]).mean().round(3))
