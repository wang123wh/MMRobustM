"""从现有 CSV 重绘汇报图，无需重新训练。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

def draw_quality(folder):
    """根据 quality.py 生成的汇总 CSV 绘图，不重新计算预测或训练模型。"""
    metrics = pd.read_csv(folder/"summary.csv").query("split=='test'")
    groups = pd.read_csv(folder/"groups.csv")
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":10,"text.color":"#22364A"})
    navy, teal = "#294B70", "#168179"
    fig,axes = plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
    fig.suptitle("音频退化对情感预测的影响",fontsize=18,fontweight="bold")
    # 同一条件下按固定顺序比较处理策略；整路缺失时策略输入相同，结果应重合。
    methods=["fixed","entropy","range","clip","removed"]
    labels=["固定融合","按熵加权","按偏离程度加权","训练范围限幅","移除音频"]
    for ax in axes:
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x",color="#DCE3E8",linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y",length=0)
    ax=axes[0]
    for offset,cond,name,color in [(-.17,"intact","完整音频",navy),(.17,"block50","遮挡约一半",teal)]:
        values=metrics[metrics.condition==cond].set_index("method").loc[methods,"mae"]
        ax.barh(np.arange(5)+offset,values,.30,color=color,label=name)
    ax.set(yticks=range(5),yticklabels=labels,xlabel="测试 MAE（越低越好）",title="不同处理方式的误差")
    ax.invert_yaxis()
    ax.legend(frameon=False,loc="lower right")
    ax=axes[1]
    labels=[]
    # 比较各质量分数组内“保留音频能降低误差”的比例，低分组并不必然无贡献。
    for i,(cond,score) in enumerate([(c,s) for c in ("intact","block50") for s in ("entropy","range")]):
        pair=groups[(groups.condition==cond)&(groups.score==score)].set_index("low").rate
        labels.append(("完整" if cond=="intact" else "遮挡")+" · "+("熵" if score=="entropy" else "偏离程度"))
        ax.plot([pair[True],pair[False]],[i,i],color="#BCC8CE",lw=2)
        for low,marker,color,delta in [(True,"o",teal,-.18),(False,"s",navy,.23)]:
            ax.scatter(pair[low],i,marker=marker,color=color,label=("低分组" if low else "其余片段") if i==0 else None)
            ax.text(pair[low],i+delta,f"{pair[low]:.0%}",ha="center",va="center",fontsize=9)
    ax.set(yticks=range(4),yticklabels=labels,xlim=(.25,.56),ylim=(3.55,-.55),xlabel="保留音频后绝对误差下降的片段比例",title="低分音频仍可能有帮助")
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2)
    fig.savefig(folder/"quality.png",dpi=220,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":
    draw_quality(Path(__file__).resolve().parent/"quality")
