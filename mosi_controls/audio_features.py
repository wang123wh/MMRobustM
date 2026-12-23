import numpy as np

def audio_inputs(sequence, condition, rng, mu, sd):
    """在有效帧上遮挡、池化并计算模长熵；整路缺失返回标准化空间的零向量。"""
    values, entropy = [], []
    for frames in sequence:
        # 全零帧视为 padding；只在有效帧列表上执行连续遮挡和池化。
        active = frames[np.any(frames!=0,axis=1)]
        n = len(active)
        if condition=="missing":
            # 整路缺失通过清空有效帧表示，最终输出标准化空间中的零向量。
            active = active[:0]
        elif condition=="block50" and n>1:
            # 移除连续的一半有效帧；rng 由调用方提供以控制遮挡位置。
            width = n//2
            start = rng.integers(n-width+1)
            active = np.concatenate((active[:start],active[start+width:]))
        if len(active):
            # 均值池化后使用训练集均值/标准差标准化，避免从当前 split 拟合统计量。
            values.append((active.mean(axis=0,dtype=np.float64).astype(np.float32)-mu)/sd)
            # 对帧向量模长做 softmax 并按 log(帧数) 归一化；这是启发式分数，不是预测贡献。
            norms = np.linalg.norm(active.astype(float),axis=1)
            p = np.exp(norms-norms.max())
            p /= p.sum()
            p = p[p>0]
            entropy.append(-(p*np.log(p)).sum()/np.log(len(active)) if len(active)>1 else 0.)
        else:
            # 空序列没有可计算的熵，按约定返回熵分数 0。
            values.append(np.zeros_like(mu))
            entropy.append(0.)
    return np.stack(values),np.array(entropy)

