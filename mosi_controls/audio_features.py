import numpy as np

def audio_inputs(sequence, condition, rng, mu, sd):
    """在有效帧上遮挡、池化并计算模长熵；整路缺失返回标准化空间的零向量。"""
    values, entropy = [], []
    for frames in sequence:
        active = frames[np.any(frames!=0,axis=1)]
        n = len(active)
        if condition=="missing":
            active = active[:0]
        elif condition=="block50" and n>1:
            width = n//2
            start = rng.integers(n-width+1)
            active = np.concatenate((active[:start],active[start+width:]))
        if len(active):
            values.append((active.mean(axis=0,dtype=np.float64).astype(np.float32)-mu)/sd)
            # Softmax over valid frame norms; normalization removes sequence length scale.
            norms = np.linalg.norm(active.astype(float),axis=1)
            p = np.exp(norms-norms.max())
            p /= p.sum()
            p = p[p>0]
            entropy.append(-(p*np.log(p)).sum()/np.log(len(active)) if len(active)>1 else 0.)
        else:
            values.append(np.zeros_like(mu))
            entropy.append(0.)
    return np.stack(values),np.array(entropy)

