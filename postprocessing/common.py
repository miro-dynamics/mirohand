"""Array I/O and confidence utilities."""
from pathlib import Path
import numpy as np

def nz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)

def source_uv(raw):
    uv = raw['direct_uv_canvas'].astype('f8')
    q = np.concatenate([uv, np.ones((*uv.shape[:-1], 1))], -1)
    x = np.einsum('tij,tskj->tski', np.linalg.inv(raw['raster_affine'].astype('f8')), q)
    uv = x[..., :2] / x[..., 2:]
    back = np.einsum('tij,tskj->tski', raw['raster_affine'], np.concatenate([uv, np.ones_like(uv[..., :1])], -1))
    np.testing.assert_allclose(back[..., :2]/back[..., 2:], raw['direct_uv_canvas'], atol=1e-6, rtol=0)
    return uv.astype('f4')

def save(path, arrays):
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, **arrays)

def entropy_confidence(logits):
    """Frozen float64 softmax entropy, output [T,2,21] float32."""
    x = np.asarray(logits)
    if x.ndim not in (4,5) or x.shape[1:3] != (2, 21) or not np.isfinite(x).all():
        raise ValueError('Expected finite heatmap logits [T,2,21,H,W] or [T,2,21,N]')
    h = x.astype('f8').reshape(*x.shape[:3], -1)
    if h.shape[-1] < 2:
        raise ValueError('Heatmaps need at least two spatial cells')
    h -= h.max(-1, keepdims=True)
    prob = np.exp(h)
    prob /= prob.sum(-1, keepdims=True)
    ent = -np.sum(prob*np.log(np.maximum(prob, 1e-300)), axis=-1)
    return np.clip(1-ent/np.log(h.shape[-1]), 0, 1).astype('f4')
