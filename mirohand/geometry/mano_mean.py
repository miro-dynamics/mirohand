"""Load official MANO mean hand poses directly from licensed MANO files."""
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def mano_pkl_mean(mano_root: Path):
    from .mano_compat import enable_legacy_mano_loading
    enable_legacy_mano_loading()
    from manopth.manolayer import ManoLayer
    means, hashes = [], {}
    for side in ('left', 'right'):
        path = Path(mano_root) / f'MANO_{side.upper()}.pkl'
        hashes[side] = hashlib.sha256(path.read_bytes()).hexdigest()
        layer = ManoLayer(mano_root=str(mano_root), side=side, use_pca=False, ncomps=45, flat_hand_mean=False)
        axis_angle = layer.th_hands_mean.detach().cpu().numpy().reshape(15, 3).astype(np.float64)
        means.append(Rotation.from_rotvec(axis_angle).as_matrix())
    mean = np.stack(means)
    if mean.shape != (2, 15, 3, 3) or not np.isfinite(mean).all():
        raise RuntimeError('Invalid official MANO mean')
    return mean, hashes
