"""CMU-MOSI matched controls. Run using MMRobustM's PyTorch environment."""
import argparse
import csv
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--project", type=Path, default=Path("D:/MultimodalResearch/MMRobustM"))
parser.add_argument('--joint-checkpoints', action='store_true', help='仅重训三个联合模型并保存验证集最优权重')
args = parser.parse_args()
out = Path(__file__).resolve().parent
torch.set_num_threads(2)
ctx = runpy.run_path(str(args.project / "scripts/diagnose_baseline.py"))
data, reference = ctx["data"], ctx["model"]
names = ["text", "audio", "vision"]
splits = ["train", "valid", "test"]
x = {s: [ctx["prepare_features"](s, m) for m in names] for s in splits}
y = {s: torch.as_tensor(data[s]["labels"]).float().reshape(-1) for s in splits}
# 在片段级评价前检查视频级划分，避免同源片段跨集合。
ids = [{i.rsplit("[", 1)[0] for i in data[s]["id"]} for s in splits]
assert all(ids[i].isdisjoint(ids[j]) for i,j in [(0,1),(0,2),(1,2)])
print("Split sizes", [len(y[s]) for s in splits])
rows, contributions = [], []

def inputs(split, keep):
    return [v if m in keep else torch.zeros_like(v) for m,v in zip(names,x[split])]

@torch.no_grad()
def evaluate(model, source, seed, train, keep, epoch):
    model.eval()
    pred = model(*inputs("test", keep)).numpy()
    target = y["test"].numpy()
    err = abs(pred-target)
    nz = target != 0
    rows.append(dict(source=source, seed=seed, train=train, test="+".join(keep),
                     epoch=epoch, mae=err.mean(), median_ae=np.median(err),
                     acc2=((pred[nz]>=0)==(target[nz]>0)).mean(),
                     corr=np.corrcoef(pred,target)[0,1]))
    return err

def evaluate_joint(model, source, seed, epoch):
    full = evaluate(model,source,seed,"joint",names,epoch)
    for m in names:
        evaluate(model,source,seed,"joint",[m],epoch)
        removed = evaluate(model,source,seed,"joint",[k for k in names if k!=m],epoch)
        for sid, delta in zip(data["test"]["id"], removed-full):
            contributions.append(dict(source=source,seed=seed,id=sid,removed=m,delta_abs_error=delta))

evaluate_joint(reference,"checkpoint",ctx["checkpoint"]["seed"],ctx["checkpoint"]["best_epoch"])
for seed in [42,43,44]:
    for setting in (["joint"] if args.joint_checkpoints else ["joint"]+names):
        torch.manual_seed(seed)
        model = ctx["MultimodalMLP"]()
        optim = torch.optim.Adam(model.parameters(),lr=.001)
        keep = names if setting=="joint" else [setting]
        train_x, valid_x = [inputs(s, keep) for s in ["train","valid"]]
        best = float("inf")
        for epoch in range(1,41):
            model.train()
            for idx in torch.randperm(len(y["train"])).split(32):
                optim.zero_grad()
                loss = nn.functional.mse_loss(model(*(v[idx] for v in train_x)),y["train"][idx])
                loss.backward()
                optim.step()
            model.eval()
            with torch.no_grad():
                score = (model(*valid_x)-y["valid"]).abs().mean().item()
            if score < best:
                best, chosen, state = score, epoch, deepcopy(model.state_dict())
        # 每个种子只使用验证 MAE 最低的轮次。
        model.load_state_dict(state)
        if args.joint_checkpoints:
            folder = out / 'repeat'
            folder.mkdir(exist_ok=True)
            torch.save(state, folder / f'joint_{seed}.pt')
            continue
        if setting=="joint":
            evaluate_joint(model,"rerun",seed,chosen)
        else:
            evaluate(model,"rerun",seed,setting,keep,chosen)
        print(seed, setting, rows[-1], flush=True)

if args.joint_checkpoints:
    raise SystemExit(0)

for filename, records in [("metrics.csv",rows),("removal.csv",contributions)]:
    with (out/filename).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)

fig, axes = plt.subplots(1,2, figsize=(10,4),constrained_layout=True)
for ax, metric, label in zip(axes,["mae","acc2"],["Mean absolute error (lower is better)","Acc-2 (higher is better)"]):
    for i,m in enumerate(names):
        for seed in [42,43,44]:
            pair = [next(r[metric] for r in rows if r["source"]=="rerun" and r["seed"]==seed and r["train"]==t and r["test"]==m) for t in ["joint",m]]
            ax.plot([i-.15,i+.15],pair,"o-",color=["#176b87","#b45e22","#55773c"][i],alpha=.65)
    ax.set_xticks(range(3),["Text","Audio","Vision"])
    ax.set_ylabel(label)
    ax.grid(axis="y",alpha=.2)
fig.suptitle("CMU-MOSI  |  Joint (left) vs single-modality training (right)\nSame test input; each line pairs one seed")
fig.savefig(out/"paired.png",dpi=180)
