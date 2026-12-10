"""Analytical refinement of frozen MANO predictions in camera meters.

Arrays use [time, left/right, ...]. Rotations use native MANO order, while
joints and direct 2D observations use OpenPose21 order.
"""

from itertools import combinations_with_replacement
from time import perf_counter

import numpy as np
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation

from .common import entropy_confidence

PARENTS = np.array([-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14])
ORDER = np.array([0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20])
INV = np.argsort(ORDER)
NATIVE_P = list(PARENTS) + [15, 3, 6, 12, 9]
ANCESTOR = np.zeros((21, 16), dtype=bool)
for _op, _native in enumerate(ORDER):
    _parent = NATIVE_P[_native]
    while _parent >= 0:
        ANCESTOR[_op, _parent] = True
        _parent = NATIVE_P[_parent]

PALM_IDX = [0, 1, 5, 9, 13, 17]
MIDDLE_MCP_OP21 = 9
FINGER_OP = INV[1:16]
CHILD_OP = FINGER_OP + 1
assert np.array_equal(np.asarray(NATIVE_P)[ORDER[CHILD_OP]], np.arange(1, 16))
W8 = np.array([0.20, 0.55, 0.90, 1.00, 1.00, 0.90, 0.55, 0.20], dtype=np.float64)
EYE3 = np.eye(3)


def _intrinsics(K, n):
    K = np.asarray(K, dtype=np.float64)
    if K.shape == (3, 3):
        return np.broadcast_to(K, (n, 3, 3))
    if K.shape != (n, 3, 3):
        raise ValueError(f"Expected K [3,3] or [{n},3,3], got {K.shape}")
    return K


def project_pts(j, K):
    q = np.einsum("tij,tskj->tski", _intrinsics(K, len(j)), j)
    return q[..., :2] / np.maximum(q[..., 2:], 1e-6)


def _project_rays(ray, K):
    q = np.einsum("tij,tskj->tski", _intrinsics(K, len(ray)), ray)
    good = np.isfinite(q).all(-1) & (q[..., 2] > 1e-8)
    return np.divide(q[..., :2], q[..., 2:], out=np.full_like(q[..., :2], np.nan),
                     where=good[..., None]), good


def proj_so3(M):
    u, _, vt = np.linalg.svd(np.asarray(M, dtype=np.float64))
    u[..., :, -1] *= np.where(np.linalg.det(u @ vt) < 0, -1, 1)[..., None]
    return u @ vt


def global_fk_rots(R):
    G = R.copy()
    for i, p in enumerate(PARENTS[1:], 1):
        G[..., i, :, :] = G[..., p, :, :] @ R[..., i, :, :]
    return G


def global_to_local_rots(G):
    R = G.copy()
    for i, p in enumerate(PARENTS[1:], 1):
        R[..., i, :, :] = G[..., p, :, :].swapaxes(-1, -2) @ G[..., i, :, :]
    return R


def _adjacent(ids, ts):
    dt, di = np.diff(ts), np.diff(ids)
    return (dt > 0) & (dt < 1.55 * np.median(dt)) & (di > 0) & (di == np.median(di))


def iter_segments(valid, ids, ts):
    """Yield (side, indices) for contiguous tracks of at least three frames."""
    if len(ids) < 3:
        return
    adj = _adjacent(ids, ts)
    for side in range(valid.shape[1]):
        ix = np.flatnonzero(valid[:, side])
        cuts = np.flatnonzero((np.diff(ix) != 1) | ~adj[ix[:-1]]) + 1
        for k in np.split(ix, cuts):
            if len(k) >= 3:
                yield side, k


def smooth_banded_1d(x, ts, w_acc, w_jerk=0.0, data_w=None):
    """Fit a trajectory with second- and third-derivative penalties at 30 Hz scale."""
    x = np.asarray(x)
    n = len(x)
    if n < 3:
        return x.copy()
    dt = np.diff(ts) * 30.0
    if not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError("Smoothing timestamps must be finite and strictly increasing")
    dw = np.ones(n) if data_w is None else np.asarray(data_w, dtype=np.float64)
    use_jerk = w_jerk > 0 and n >= 4
    ab = np.zeros((4 if use_jerk else 3, n))
    ab[0] = dw
    h, k = dt[:-1], dt[1:]
    a, c = 2 / ((h + k) * h), 2 / ((h + k) * k)
    penalties = [(np.stack((a, -a - c, c)), w_acc)]
    if use_jerk:
        span = (dt[:-2] + dt[1:-1] + dt[2:]) / 3.0
        left = np.pad(np.stack((a[:-1], -a[:-1] - c[:-1], c[:-1])), ((0, 1), (0, 0)))
        right = np.pad(np.stack((a[1:], -a[1:] - c[1:], c[1:])), ((1, 0), (0, 0)))
        penalties.append(((right - left) / span, w_jerk))
    for rows, weights in penalties:
        count = rows.shape[1]
        for i, j in combinations_with_replacement(range(len(rows)), 2):
            ab[j - i, i:i + count] += weights * rows[i] * rows[j]
    fitted = solveh_banded(ab, dw[:, None] * x.reshape(n, -1), lower=True)
    return fitted.reshape(x.shape)


def source_uv_from_raw(raw):
    uv = np.asarray(raw["direct_uv_canvas"], dtype=np.float64)
    affine = np.asarray(raw["raster_affine"], dtype=np.float64)
    q = np.concatenate([uv, np.ones_like(uv[..., :1])], axis=-1)
    src = np.einsum("tij,tskj->tski", np.linalg.inv(_intrinsics(affine, len(uv))), q)
    return (src[..., :2] / src[..., 2:]).astype(np.float32)


def predict_sequence_overlap(engine, rgb, K, *, frame_ids, timestamps_s,
                             stride=4, mode="rgb_k", threshold=0.5, distortion=None,
                             fk=None, entropy_fn=None, expected_sha256=None, alt_tips=False,
                             depth_m=None, calibration=None):
    """Fuse T8 predictions using presence for geometry and entropy for UVs or rays."""
    n = len(rgb)
    if n == 0 or isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or not 1 <= int(stride) <= 8:
        raise ValueError("Expected at least one frame and an integer stride in [1, 8]")
    stride = int(stride)
    fisheye = calibration is not None
    image_hw = np.array(rgb.shape[1:3], dtype=np.int64)
    if fisheye:
        from . import camera
        from mirohand.preprocessing import prepare_clip

        if K is not None or distortion is not None:
            raise ValueError("Pass native fisheye intrinsics and distortion inside calibration")
        geom = camera.validate_fisheye(calibration, n, rgb.shape[1:3], mode)
        K_seq, image_hw = geom["optimization_K"], geom["optimization_hw"]
        ray_sum = np.zeros((n, 2, 21, 3))
        ray_w = np.zeros((n, 2, 21))
        focal_sum, focal_w = np.zeros((2, n, 2))
    else:
        K_seq = _intrinsics(K, n).astype(np.float32)
    if depth_m is not None:
        depth_m = np.asarray(depth_m)
        if mode != "rgb_k_depth" or depth_m.shape != rgb.shape[:3] or not np.issubdtype(depth_m.dtype, np.floating):
            raise ValueError("Expected floating registered depth [T,H,W] in rgb_k_depth mode")
    starts = [0] if n <= 8 else list(range(0, n - 8, stride)) + [n - 8]
    entropy_fn = entropy_confidence if entropy_fn is None else entropy_fn
    clip_kwargs = {} if distortion is None else dict(distortion=distortion)
    receipts = []
    frame_w = np.zeros(n)
    coverage = np.zeros(n, dtype=np.int64)
    score = np.zeros((n, 2))
    conf_sum = np.zeros((n, 2, 21))
    uv_w = np.zeros_like(conf_sum)
    uv_source = np.zeros((*conf_sum.shape, 2))
    uv_canvas = np.zeros_like(uv_source)
    uv_source_sq = np.zeros_like(uv_source)
    geom_w = np.zeros((2, n, 2))
    keys = ["rotation", "beta", "wrist"] + (["joints"] if fk is None else [])
    acc = {}
    raster = None

    for lo in starts:
        hi = min(lo + 8, n)
        sl = slice(lo, hi)
        count = hi - lo
        if fisheye:
            frames = np.rot90(rgb[sl], -int(geom["image_rotation_cw"]) // 90, axes=(1, 2)).copy()
            arrays, pre = prepare_clip(
                engine.bundle, frames, K=geom["model_K"][sl], distortion=geom["distortion"][sl],
                max_angle=geom["max_angle"][sl], camera_model="fisheye624", mode=mode,
            )
            result, receipt = engine.predict_prepared(
                arrays, mode=mode, include_heatmaps=True, presence_threshold=threshold,
            )
            receipt = dict(receipt, preprocessing=pre)
            mapped = camera.remap_prediction(None, result, arrays,
                                             dict(R_from_native=geom["R_from_native"][sl]), K_seq[sl])
            bad, _, accepted = camera.geometry_status(mapped, result, receipt)
            keep = np.asarray(result["display_keep"][:count], dtype=bool)
            if np.any(keep & bad):
                raise ValueError("Unsafe native ray/range in claimed hand; no silent rejection or focal fallback")
            receipt["verified_range_repairs"] = int((keep & accepted).sum())
        else:
            if depth_m is not None:
                clip_kwargs["depth_m"] = depth_m[sl]
            result, receipt = engine.predict_clip(
                rgb[sl], K=K_seq[sl], camera_model="pinhole", mode=mode,
                include_heatmaps=True, presence_threshold=threshold, **clip_kwargs,
            )
        if expected_sha256 is not None and receipt["checkpoint_sha256"] != expected_sha256:
            raise ValueError("Actual checkpoint SHA256 differs from requested checkpoint")
        receipts.append(receipt)
        raw_score = np.asarray(result["presence_score"][:count])
        keep = np.asarray(result["display_keep"][:count], dtype=bool)
        if "presence_output_valid" in result:
            output_valid = np.asarray(result["presence_output_valid"][:count], dtype=bool)
            np.testing.assert_array_equal(keep, (raw_score >= threshold) & output_valid)
        prob = raw_score.astype(np.float64)
        prob = np.clip(np.nan_to_num(prob, nan=0.0), 0, 1)
        aff = np.asarray(mapped["raster_affine"] if fisheye else
                         receipt["preprocessing"]["input_rectified_to_canvas"], dtype=np.float64)
        if aff.ndim == 3:
            aff = aff[0] if len(aff) == 1 else aff[:count]
        aff = _intrinsics(aff, count)
        if raster is None:
            raster = aff[0].copy()
        if not np.allclose(aff, raster, rtol=0, atol=1e-7):
            raise ValueError("Pure-pinhole casts of one raster must share the same canvas affine")
        canvas = np.asarray(mapped["direct_uv_canvas"] if fisheye else result["direct_uv_px"][:count],
                            dtype=np.float64)
        source = source_uv_from_raw(dict(direct_uv_canvas=canvas, raster_affine=aff)).astype(np.float64)
        conf = np.asarray(entropy_fn(result["heatmap_logits"][:count]), dtype=np.float64)
        conf = np.clip(np.nan_to_num(conf, nan=0.0), 0, 1)

        w = W8[:count]
        frame_w[sl] += w
        coverage[sl] += 1
        score[sl] += w[:, None] * prob
        conf_sum[sl] += w[:, None, None] * conf
        uv_ok = np.isfinite(source).all(-1) & np.isfinite(canvas).all(-1)
        uw = w[:, None, None] * np.maximum(conf, 0.05) ** 2 * uv_ok
        source = np.where(uv_ok[..., None], source, 0.0)
        uv_w[sl] += uw
        uv_source[sl] += uw[..., None] * source
        uv_source_sq[sl] += uw[..., None] * source ** 2
        uv_canvas[sl] += uw[..., None] * np.where(uv_ok[..., None], canvas, 0.0)

        if fisheye:
            ray = mapped["direct_ray_opt"]
            ray_ok = mapped["direct_ray_opt_valid"] & np.isfinite(ray).all(-1)
            rw = w[:, None, None] * np.maximum(conf, 0.05) ** 2 * ray_ok
            ray_w[sl] += rw
            ray_sum[sl] += rw[..., None] * np.where(ray_ok[..., None], ray, 0.0)
            focal = mapped["local_focal_px"]
            focal_ok = np.isfinite(focal) & (focal > 0)
            fw = w[:, None] * focal_ok
            focal_w[sl] += fw
            focal_sum[sl] += fw * np.where(focal_ok, focal, 0.0)
            geometry = {key: np.asarray(mapped[key], dtype=np.float64) for key in keys}
            geometry["rotation"] = global_fk_rots(geometry["rotation"])
        else:
            geometry = dict(
                rotation=global_fk_rots(np.asarray(result["mano_rotation_matrices"][:count], dtype=np.float64)),
                beta=np.asarray(result["mano_shape"][:count], dtype=np.float64),
                wrist=np.asarray(result["wrist_root_translation"][:count], dtype=np.float64),
            )
            if fk is None:
                geometry["joints"] = np.asarray(result["joints_camera"][:count], dtype=np.float64)
        finite = np.logical_and.reduce([np.isfinite(v).reshape(count, 2, -1).all(-1)
                                        for v in geometry.values()])
        keep_good = keep & ~bad if fisheye else keep
        weights = w[None, :, None] * np.stack((keep_good, np.maximum(prob, 1e-3))) * finite
        geom_w[:, sl] += weights
        for key, v in geometry.items():
            if key not in acc:
                acc[key] = np.zeros((2, n, *v.shape[1:]))
            extra = (None,) * (v.ndim - 2)
            safe = np.where(finite[(Ellipsis,) + extra], v, 0.0)
            acc[key][:, sl] += weights[(Ellipsis,) + extra] * safe

    if len({receipt["checkpoint_sha256"] for receipt in receipts}) != 1:
        raise ValueError("Checkpoint changed within sequence")
    use_keep = geom_w[0] > 0
    total_geom_w = np.where(use_keep, geom_w[0], geom_w[1])
    raw = {}
    for key in keys:
        values = acc[key]
        extra = (None,) * (values.ndim - 3)
        sums = np.where(use_keep[(Ellipsis,) + extra], values[0], values[1])
        den = total_geom_w[(Ellipsis,) + extra]
        raw[key] = np.divide(sums, den, out=np.full_like(sums, np.nan), where=den > 0)
    has_geometry = total_geom_w > 0
    raw["rotation"][has_geometry] = global_to_local_rots(proj_so3(raw["rotation"][has_geometry]))
    raw = {key: value.astype(np.float32) for key, value in raw.items()}
    score /= frame_w[:, None]
    valid = ((score >= threshold) & np.isfinite(raw["wrist"]).all(-1)
             & np.isfinite(raw["rotation"]).all((-3, -2, -1)))
    if fk is not None:
        raw["joints"] = np.asarray(
            fk.kinematics(raw["rotation"], raw["beta"], raw["wrist"], has_geometry, alt=alt_tips),
            dtype=np.float32,
        )

    den = np.where(uv_w > 0, uv_w, np.nan)[..., None]
    source_mean = uv_source / den
    # Scalar RMS spread in source pixels; keep the per-axis spread for diagnosis.
    variance = np.maximum(uv_source_sq / den - source_mean ** 2, 0.0)
    conf = (conf_sum / frame_w[:, None, None]).astype(np.float32)
    raw.update(
        valid=valid, score=score.astype(np.float32), direct_uv_canvas=(uv_canvas / den).astype(np.float32),
        raster_affine=np.broadcast_to(raster, (n, 3, 3)).astype(np.float32), K=K_seq,
        image_hw=image_hw,
        frame_ids=np.asarray(frame_ids), timestamps_s=np.asarray(timestamps_s),
        output_frame=np.array("optimization_camera"), mode=np.array(mode),
        source=np.array(receipts[0]["checkpoint_sha256"]),
    )
    if fisheye:
        ray_ok = (ray_w > 0) & (np.linalg.norm(ray_sum, axis=-1) > 1e-12)
        ray = np.where(ray_ok[..., None], _normalize(ray_sum), np.nan).astype(np.float32)
        source_mean, uv_ok = _project_rays(ray, K_seq)
        raw.update(direct_ray_opt=ray, direct_ray_opt_valid=ray_ok, direct_ray_valid=uv_ok,
                   direct_uv_canvas=source_mean.astype(np.float32), local_focal_px=np.divide(
                       focal_sum, focal_w, out=np.full_like(focal_sum, np.nan), where=focal_w > 0,
                   ).astype(np.float32))
    overlap_info = dict(
        window_starts=np.asarray(starts), coverage=coverage, frame_weight_sum=frame_w,
        fused_source_uv_px=source_mean.astype(np.float32),
        uv_overlap_std_px=np.sqrt(variance.sum(axis=-1)).astype(np.float32),
        uv_overlap_std_xy_px=np.sqrt(variance).astype(np.float32),
        fallback_kept_slots=int(np.count_nonzero(valid & ~use_keep)),
    )
    return raw, conf, receipts, overlap_info


def calibrated_conf(conf, *, conf_lo=0.72, conf_hi=0.90):
    return np.clip((np.nan_to_num(conf, nan=0.0) - conf_lo)
                   / max(conf_hi - conf_lo, 1e-6), 0.0, 1.0) ** 2


def _rotvec(matrix):
    return Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_rotvec().reshape(*matrix.shape[:-2], 3)


def _rotmat(vector):
    return Rotation.from_rotvec(vector.reshape(-1, 3)).as_matrix().reshape(*vector.shape[:-1], 3, 3)


def _limit(x, radius):
    return x * np.minimum(1.0, radius / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12))


def module_gap_rescue(state, K, image_hw, fk, *, max_gap=8, border_frac=0.05,
                      max_jump_m=0.20, alt_tips=False):
    """Rescue bounded gaps when both endpoints and the whole proposal stay in view."""
    R, beta, wrist, valid = (state[key].copy() for key in ("rotation", "beta", "wrist", "valid"))
    ids, ts = state["frame_ids"], state["timestamps_s"]
    if len(ids) < 3 or max_gap <= 0:
        return state
    K = _intrinsics(K, len(ids))
    H, W = image_hw
    border = border_frac * np.array([W, H])
    upper = np.array([W, H]) - border
    adj = _adjacent(ids, ts)
    ray_space = "direct_ray_opt" in state

    def in_view(j, intrinsics):
        palm = j[..., PALM_IDX, :]
        if ray_space:
            ranges = np.linalg.norm(palm, axis=-1)
            return (np.isfinite(ranges) & (ranges > 0.035)).all(-1) & (ranges[..., 0] >= 0.12)
        uv = project_pts(palm, intrinsics).mean(axis=-2)
        return ((uv >= border) & (uv <= upper)).all(-1) & (palm[..., 2] > 0.035).all(-1)

    endpoints = in_view(fk.kinematics(R, beta, wrist, valid, alt=alt_tips), K)
    for s in range(2):
        ix = np.flatnonzero(valid[:, s])
        for t0, t1 in zip(ix[:-1], ix[1:]):
            gap = t1 - t0 - 1
            if not 1 <= gap <= max_gap or not adj[t0:t1].all():
                continue
            w0, w1 = wrist[[t0, t1], s].astype(np.float64)
            min_range = min(np.linalg.norm(w0), np.linalg.norm(w1)) if ray_space else min(w0[2], w1[2])
            if min_range < 0.12 or np.linalg.norm(w1 - w0) > max_jump_m * (1 + 0.12 * gap):
                continue
            if not endpoints[[t0, t1], s].all():
                continue

            span = ts[t1] - ts[t0]
            chord = (w1 - w0) / span
            v0 = ((w0 - wrist[t0 - 1, s]) / (ts[t0] - ts[t0 - 1])
                  if t0 > 0 and valid[t0 - 1, s] and adj[t0 - 1] else chord)
            v1 = ((wrist[t1 + 1, s] - w1) / (ts[t1 + 1] - ts[t1])
                  if t1 + 1 < len(ids) and valid[t1 + 1, s] and adj[t1] else chord)
            cap = max(1.4 * np.linalg.norm(chord), 0.35)
            v0, v1 = _limit(v0, cap), _limit(v1, cap)
            sl = slice(t0 + 1, t1)
            u = ((ts[sl] - ts[t0]) / span)[:, None]
            proposal_w = ((2*u**3 - 3*u**2 + 1)*w0 + (u**3 - 2*u**2 + u)*span*v0
                          + (-2*u**3 + 3*u**2)*w1 + (u**3 - u**2)*span*v1)
            r0, r1 = R[[t0, t1], s].astype(np.float64)
            # The shortest relative rotation is equivalent to two-keyframe SLERP.
            relative = _rotvec(r1 @ r0.swapaxes(-1, -2))
            proposal_R = _rotmat(u[:, None] * relative) @ r0
            proposal_R = proposal_R.astype(R.dtype)
            proposal_w = proposal_w.astype(wrist.dtype)
            if ray_space and not (np.linalg.norm(proposal_w, axis=-1) >= 0.12).all():
                continue
            cand_R, cand_b, cand_w, cand_v = R[sl].copy(), beta[sl].copy(), wrist[sl].copy(), valid[sl].copy()
            cand_R[:, s], cand_w[:, s], cand_v[:, s] = proposal_R, proposal_w, True
            cand_b[:, s] = (beta[t0, s] + beta[t1, s]) * 0.5
            j = fk.kinematics(cand_R, cand_b, cand_w, cand_v, alt=alt_tips)
            if in_view(j, K[sl])[:, s].all():
                R[sl, s], beta[sl, s], wrist[sl, s], valid[sl, s] = (
                    cand_R[:, s], cand_b[:, s], cand_w[:, s], True
                )
    return dict(state, rotation=R, beta=beta, wrist=wrist, valid=valid)


def module_beta_unify(state, conf, *, bilateral_shrink=0.25, conf_lo=0.72, conf_hi=0.90):
    beta = state["beta"].copy()
    valid = state["valid"] & np.isfinite(beta).all(-1)
    counts = valid.sum(axis=0)
    weights = calibrated_conf(conf, conf_lo=conf_lo, conf_hi=conf_hi).sum(axis=-1) + 0.1
    shape = {}
    for s in np.flatnonzero(counts >= 3):
        mask = valid[:, s]
        samples = beta[mask, s].astype(np.float64)
        distance = np.linalg.norm(samples - np.median(samples, axis=0), axis=-1)
        shape[s] = np.average(samples, axis=0, weights=weights[mask, s] / (1 + (distance / 0.25)**2))
    if (counts >= 8).all() and bilateral_shrink > 0:
        mean = (shape[0] + shape[1]) * 0.5
        for s in range(2):
            shape[s] = (1 - bilateral_shrink) * shape[s] + bilateral_shrink * mean
    for s, value in shape.items():
        beta[valid[:, s], s] = value
    return dict(state, beta=beta)


def _state_inputs(state, K):
    R, b, w, cl = (np.asarray(state[key]) for key in ("rotation", "beta", "wrist", "valid"))
    cl = cl & np.isfinite(R).all((-3, -2, -1)) & np.isfinite(b).all(-1) & np.isfinite(w).all(-1)
    return R, b, w, cl, _intrinsics(K, len(w))


def _joints(fk, R, b, w, cl, alt_tips):
    j = fk.kinematics(R, b, w, cl, alt=alt_tips)
    return np.where(cl[..., None, None], j, [0.0, 0.0, 0.5])


def _extent(uv):
    low, high = np.quantile(uv, [0.1, 0.9], axis=2)
    return np.maximum(np.linalg.norm(high - low, axis=-1), 1.0)


def _valid_self2d_mask(j0, uv0, target_uv, cl, image_hw, extent0):
    """Reject structurally invalid self-2D peaks: out-of-frame traps & cross-hand swaps."""
    H, W = float(image_hw[0]), float(image_hw[1])
    src_scale = max(H / 512.0, W / 896.0)
    good = cl[..., None] & np.isfinite(target_uv).all(-1) & (j0[..., 2] > 0.035)
    u0, v0 = uv0[..., 0], uv0[..., 1]
    ut, vt = target_uv[..., 0], target_uv[..., 1]
    target_in_canvas = (ut >= 0.0) & (ut <= W - 1.0) & (vt >= 0.0) & (vt <= H - 1.0)

    # 1. Deep out-of-frame 3D joint with a phantom in-canvas 2D peak.
    deep_pad = 12.0 * src_scale
    deep_oof = target_in_canvas & (
        (u0 < -deep_pad) | (u0 > W - 1.0 + deep_pad) | (v0 < -deep_pad) | (v0 > H - 1.0 + deep_pad)
    )

    # 2. Out-of-frame 3D joint whose in-canvas 2D target is border-clamped or jumped far away.
    oof = target_in_canvas & ((u0 < 0.0) | (u0 > W - 1.0) | (v0 < 0.0) | (v0 > H - 1.0))
    wall = 16.0 * src_scale
    near_border = (ut < wall) | (ut > W - 1.0 - wall) | (vt < wall) | (vt > H - 1.0 - wall)
    d_self = np.linalg.norm(np.where(good[..., None], target_uv - uv0, 0.0), axis=-1)
    oof_trap = deep_oof | (oof & (near_border | (d_self > 0.45 * extent0[..., None])))

    # 3. Cross-hand heatmap teleport when both hands are valid.
    swap = np.zeros_like(good)
    both = cl[:, 0] & cl[:, 1]
    if both.any():
        for s in (0, 1):
            other = 1 - s
            diff = target_uv[both, s, :, None, :] - uv0[both, other, None, :, :]
            d_other = np.linalg.norm(diff, axis=-1).min(axis=-1)
            far_self = d_self[both, s] > np.maximum(32.0 * src_scale, 0.75 * extent0[both, s, None])
            near_other = d_other < np.minimum(0.30 * d_self[both, s], 0.35 * extent0[both, other, None])
            swap[both, s] = target_in_canvas[both, s] & far_self & near_other

    # 4. Mild border-rim attenuation for in-canvas targets pinned on the outermost cell.
    rim = 6.0 * src_scale
    on_rim = target_in_canvas & (
        (ut < rim) | (ut > W - 1.0 - rim) | (vt < rim) | (vt > H - 1.0 - rim)
    )
    guard_mult = np.where(on_rim, 0.25, 1.0)
    clean_good = good & ~oof_trap & ~swap
    return clean_good, np.where(clean_good, guard_mult, 0.0), dict(
        n_oof_masked=int((good & oof_trap).sum()),
        n_swap_masked=int((good & ~oof_trap & swap).sum()),
    )


def _observations(j, target_uv, K, cl, deadzone_px):
    uv = project_pts(j, K)
    good = cl[..., None] & np.isfinite(target_uv).all(-1) & (j[..., 2] > 0.035)
    residual = np.where(good[..., None], target_uv - uv, 0.0)
    error = np.linalg.norm(residual, axis=-1)
    shrink = np.maximum(0, error - deadzone_px) / np.maximum(error, 1e-6)
    z = np.maximum(j[..., 2], 1e-6)
    focal = np.sqrt(K[:, 0, 0] * K[:, 1, 1])
    residual_m = residual * (shrink * z / focal[:, None, None])[..., None]
    return uv, error, good, residual_m


def _scaled_projection_jacobian(j, dj, K):
    xy = j[..., :2] / np.maximum(j[..., 2:], 1e-6)
    focal = np.sqrt(K[:, 0, 0] * K[:, 1, 1])
    kxy = K[:, :2, :2] / focal[:, None, None]
    jac = dj[..., :2, :] - xy[..., :, None] * dj[..., 2:3, :]
    return kxy[:, None, None] @ jac


def _least_squares(A, weight, residual, prior_normal, prior_gradient):
    t, s = weight.shape[:2]
    A = A.reshape(t, s, 42, -1)
    AT = A.swapaxes(-1, -2) * np.repeat(weight, 2, axis=-1)[..., None, :]
    normal = np.einsum("...ij,...jk->...ik", AT, A) + prior_normal + 1e-8 * np.eye(A.shape[-1])
    rhs = np.einsum("...ij,...j->...i", AT, residual.reshape(t, s, 42)) - prior_gradient
    return np.linalg.solve(normal, rhs[..., None])[..., 0]


def _smooth_tracks(x, valid, state, lam):
    if lam > 0:
        ts = state["timestamps_s"]
        for s, k in iter_segments(valid, state["frame_ids"], ts):
            x[k, s] = smooth_banded_1d(x[k, s], ts[k], lam)
    return x


def _pixel_error(j, target_uv, K, weights, cap):
    uv = project_pts(j, K)
    error = np.linalg.norm(np.where(weights[..., None] > 0, target_uv - uv, 0.0), axis=-1)
    if cap is not None:
        error = np.minimum(error, cap[..., None])
    return np.sum(error * weights, axis=-1) / np.maximum(weights.sum(axis=-1), 1e-12)


def _acceptance(gain, eligible, valid, state, margin, ramp):
    alpha = np.where(eligible, np.clip((gain - margin) / max(ramp, 1e-6), 0, 1), 0.0)
    alpha = _smooth_tracks(alpha, valid, state, 4.0)
    # Smoothing must not introduce a transform on an unsupported hand.
    return np.where(eligible & (gain > margin), np.clip(alpha, 0, 1), 0.0)


def _trigger_stats(cl, eligible, alpha, angle, gain):
    n_valid = int(cl.sum())
    applied = (alpha > 0) & cl
    return dict(
        n_valid=n_valid, n_eligible=int(eligible.sum()), n_adjusted=int(applied.sum()),
        mean_alpha=float(np.sum(alpha[cl]) / max(n_valid, 1)),
        frac_adjusted=float(applied.sum() / max(n_valid, 1)),
        mean_rot_deg=float(np.mean(np.rad2deg(angle[applied]))) if applied.any() else 0.0,
        mean_gain_px=float(np.mean(gain[applied])) if applied.any() else 0.0,
    )


def _normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _tangent_basis(d):
    d = _normalize(d)
    reference = EYE3[np.where(np.abs(d[..., 1]) > 0.9, 0, 1)]
    e1 = _normalize(np.cross(reference, d))
    return e1, np.cross(d, e1)


def _ray_extent(j_or_ray):
    """Robust angular diameter of the available joints in radians."""
    valid = np.isfinite(j_or_ray).all(-1) & (np.linalg.norm(j_or_ray, axis=-1) > 1e-12)
    usable = valid.any(-1)
    extent = np.full(j_or_ray.shape[:-2], 1e-3)
    if usable.any():
        valid = valid[usable]
        ray = _normalize(np.where(valid[..., None], j_or_ray[usable], 0.0))
        center = _normalize(ray.sum(axis=-2))
        cosine = np.sum(ray * center[..., None, :], axis=-1)
        angles = np.where(valid, np.arccos(np.clip(cosine, -1.0, 1.0)), np.nan)
        extent[usable] = np.maximum(2.0 * np.nanquantile(angles, 0.9, axis=-1), 1e-3)
    return extent


def _so3_log_normal(theta):
    # The left log Jacobian leaves the axial component unchanged and scales
    # the transverse normal matrix by (angle / (2 * sin(angle / 2))) squared.
    angle = np.linalg.norm(theta, axis=-1)
    axis = _normalize(theta)
    transverse = EYE3 - axis[..., :, None] * axis[..., None, :]
    scale = np.sinc(angle / (2 * np.pi)) ** -2 - 1
    return EYE3 + scale[..., None, None] * transverse


def _rigid_step(delta, R_root, R0, max_rot_rad):
    step = _rotmat(_limit(delta, 0.25))
    candidate = step @ R_root
    total = _rotvec(candidate @ R0.swapaxes(-1, -2))
    capped = np.linalg.norm(total, axis=-1) > max_rot_rad
    if capped.any():
        capped_root = _rotmat(_limit(total[capped], max_rot_rad)) @ R0[capped]
        step[capped] = capped_root @ R_root[capped].swapaxes(-1, -2)
    return step


def _rigid_delta(A, weight, residual, R_root, R0, lateral, prior, prior_normal, eligible, cl, state, lam):
    theta_tot = _rotvec(R_root @ R0.swapaxes(-1, -2))
    prior_normal[..., :3, :3] = prior[0] * _so3_log_normal(theta_tot)
    prior_gradient = prior * np.concatenate([theta_tot, lateral], axis=-1)
    dx = _least_squares(A, weight, residual, prior_normal, prior_gradient)
    dx[~eligible] = 0.0
    dx = _smooth_tracks(dx, cl, state, lam)
    dx[~eligible] = 0.0
    return dx


def module_rigid_wrist_align(
    state, target_uv, target_conf, K, image_hw, fk, *, n_iters=6, conf_lo=0.72,
    conf_hi=0.90, max_rot_rad=0.95, rot_prior_sigma_rad=0.45, xy_prior_sigma_m=0.018,
    max_xy_m=0.030, deadzone_canvas_px=5.0, solve_deadzone_canvas_px=0.5,
    huber_extent_frac=0.14, min_huber_px=10.0,
    min_active_joints=6, min_extent_frac=0.03, min_gain_px=1.5, gain_ramp_px=3.0,
    delta_smooth_lam=2.5, pivot_joint=MIDDLE_MCP_OP21, guard_oof_swap=True, alt_tips=False,
):
    """Fit root rotation and lateral translation with a fixed-depth pivot."""
    R, beta, wrist, cl, K = _state_inputs(state, K)
    H, W = image_hw
    canvas_scale = max(H / 512.0, W / 896.0)
    trigger_dz_px = deadzone_canvas_px * canvas_scale
    solve_dz_px = solve_deadzone_canvas_px * canvas_scale
    R0 = np.where(cl[..., None, None], R[:, :, 0], EYE3).astype(np.float64)
    w0 = np.where(cl[..., None], wrist, [0, 0, 0.5]).astype(np.float64)
    R_root, w = R0.copy(), w0.copy()
    t_xy = np.zeros((*cl.shape, 2))
    R_cur = R.astype(np.float64)
    R_cur[:, :, 0] = R0
    prior = (0.006 / np.array([rot_prior_sigma_rad]*3 + [xy_prior_sigma_m]*2)) ** 2
    prior_normal = np.broadcast_to(np.diag(prior), (*cl.shape, 5, 5)).copy()
    c_cal = calibrated_conf(target_conf, conf_lo=conf_lo, conf_hi=conf_hi)
    j0 = _joints(fk, R_cur, beta, w0, cl, alt_tips)
    uv0, _, good0, _ = _observations(j0, target_uv, K, cl, 0.0)
    extent0 = _extent(uv0)
    if guard_oof_swap:
        clean_good0, guard_mult0, guard_counts = _valid_self2d_mask(j0, uv0, target_uv, cl, image_hw, extent0)
    else:
        clean_good0, guard_mult0, guard_counts = good0, np.ones_like(c_cal), dict(n_oof_masked=0, n_swap_masked=0)
    c_eff = c_cal * guard_mult0
    weights = np.where(clean_good0 & (c_eff > 0.05), c_eff, 0.0)
    e0 = _pixel_error(j0, target_uv, K, weights, 0.5 * extent0)
    eligible = (cl & ((weights > 0).sum(-1) >= min_active_joints)
                & (extent0 >= min_extent_frac * np.hypot(H, W)) & (e0 > trigger_dz_px))
    j = j0
    dj = np.zeros((*j.shape, 5))
    dj[..., 0, 3] = 1.0
    dj[..., 1, 4] = 1.0

    for iteration in range(n_iters if eligible.any() else 0):
        uv, error, good, residual = _observations(j, target_uv, K, cl, solve_dz_px)
        scale = np.maximum(min_huber_px, huber_extent_frac * _extent(uv))
        # Use Cauchy weights for the initial alignment, then suppress persistent outliers more strongly.
        robust_weight = 1 / (1 + (error / scale[..., None]) ** 2)
        if iteration >= 2:
            robust_weight **= 3
        weight = np.where(good & clean_good0, c_eff * robust_weight, 0.0)
        p = j[:, :, pivot_joint]
        rad = j - p[..., None, :]
        # Left multiplication by exp(omega) gives e_axis × (j - p).
        dj[..., :3] = np.cross(EYE3, rad[..., None, :]).swapaxes(-1, -2)
        A = _scaled_projection_jacobian(j, dj, K)
        dx = _rigid_delta(A, weight, residual, R_root, R0, t_xy, prior, prior_normal,
                          eligible, cl, state, delta_smooth_lam)
        step = _rigid_step(dx[..., :3], R_root, R0, max_rot_rad)
        t_new = _limit(t_xy + _limit(dx[..., 3:], 0.012), max_xy_m)
        w = p + (step @ (w - p)[..., None])[..., 0]
        w[..., :2] += t_new - t_xy
        R_root, t_xy = step @ R_root, t_new
        R_cur[:, :, 0] = R_root
        j = _joints(fk, R_cur, beta, w, cl, alt_tips)

    e1 = _pixel_error(j, target_uv, K, weights, 0.5 * extent0)
    alpha = _acceptance(e0 - e1, eligible, cl, state, min_gain_px, gain_ramp_px)
    out_R, out_w = R.copy(), wrist.copy()
    applied = alpha > 0
    angle = np.zeros_like(alpha)
    gain = np.zeros_like(alpha)
    if applied.any():
        a = alpha[applied, None, None]
        out_R[:, :, 0][applied] = proj_so3((1 - a) * R0[applied] + a * R_root[applied])
        wrist_mix = w0.copy()
        wrist_mix[applied] = (1 - a[..., 0]) * w0[applied] + a[..., 0] * w[applied]
        # Projecting the rotation blend changes its pivot offset. Correct the
        # wrist blend so the actual pivot follows the prescribed XY-only path.
        pivot = _joints(fk, out_R, beta, wrist_mix, cl, alt_tips)[:, :, pivot_joint]
        desired = j0[:, :, pivot_joint][applied].copy()
        desired[..., :2] += alpha[applied, None] * t_xy[applied]
        out_w[applied] = wrist_mix[applied] + (desired - pivot[applied])
        final_j = _joints(fk, out_R, beta, out_w, cl, alt_tips)
        gain = e0 - _pixel_error(final_j, target_uv, K, weights, 0.5 * extent0)
        gain = np.where(applied, gain, 0.0)
        angle[applied] = np.linalg.norm(
            _rotvec(out_R[:, :, 0][applied].astype(np.float64) @ R0[applied].swapaxes(-1, -2)),
            axis=-1,
        )
    stats = _trigger_stats(cl, eligible, alpha, angle, gain)
    stats.update(guard_counts)
    return dict(state, rotation=out_R, wrist=out_w), stats


def _valid_ray_mask(j0, ro, ray_valid, cl, f_hand, extent_rad):
    joint_ok = np.linalg.norm(j0, axis=-1) > 0.035
    good = cl[..., None] & ray_valid & np.isfinite(ro).all(-1) & joint_ok
    r0 = _normalize(j0)
    d_self = np.arccos(np.clip(np.sum(r0 * ro, axis=-1), -1.0, 1.0))
    oof_jump = d_self > np.maximum(0.45, 1.5 * extent_rad[..., None])
    swap = np.zeros_like(good)
    both = cl[:, 0] & cl[:, 1]
    if both.any():
        other_cosine = ro[both] @ r0[both, ::-1].swapaxes(-1, -2)
        other_cosine = np.where(joint_ok[both, ::-1, None, :], other_cosine, -1.0)
        d_other = np.arccos(np.clip(other_cosine.max(-1), -1.0, 1.0))
        far_self = d_self[both] > np.maximum(32.0 / np.maximum(f_hand[both, :, None], 100.0),
                                             0.75 * extent_rad[both, :, None])
        near_other = d_other < np.minimum(0.30 * d_self[both], 0.35 * extent_rad[both, ::-1, None])
        swap[both] = far_self & near_other
    clean_good = good & ~oof_jump & ~swap
    return clean_good, clean_good.astype(np.float64), dict(
        n_oof_masked=int((good & oof_jump).sum()),
        n_swap_masked=int((good & ~oof_jump & swap).sum()),
    )


def module_rigid_wrist_align_ray_space(
    state, ray_obs, ray_valid, target_conf, focal_px, fk, *,
    n_iters=6, conf_lo=0.72, conf_hi=0.90, max_rot_rad=0.95, rot_prior_sigma_rad=0.45,
    xy_prior_sigma_m=0.018, max_xy_m=0.030, deadzone_canvas_px=5.0, solve_deadzone_canvas_px=0.5,
    huber_extent_frac=0.14, min_huber_px=10.0, min_active_joints=6, min_extent_rad=0.04,
    min_gain_px=1.5, gain_ramp_px=3.0, delta_smooth_lam=2.5, pivot_joint=MIDDLE_MCP_OP21,
    guard_oof_swap=True, alt_tips=False,
):
    """Fit root rotation and lateral translation at fixed radial pivot range."""
    R, beta, wrist, cl, _ = _state_inputs(state, EYE3)
    focal = np.asarray(focal_px, dtype=np.float64)
    if focal.shape == (len(wrist),):
        focal = focal[:, None]
    focal = np.broadcast_to(focal, cl.shape)
    f_hand = np.where(np.isfinite(focal) & (focal > 50.0), focal, 350.0)
    ray_obs = np.asarray(ray_obs, dtype=np.float64)
    ray_ok = np.isfinite(ray_obs).all(-1) & (np.linalg.norm(ray_obs, axis=-1) > 1e-12)
    if ray_valid is not None:
        ray_ok &= ray_valid
    ro = _normalize(np.where(ray_ok[..., None], ray_obs, [0.0, 0.0, 1.0]))
    E = np.stack(_tangent_basis(ro), axis=-2)
    R0 = np.where(cl[..., None, None], R[:, :, 0], EYE3).astype(np.float64)
    w0 = np.where(cl[..., None], wrist, [0.0, 0.0, 0.5]).astype(np.float64)
    R_root, w = R0.copy(), w0.copy()
    R_cur = R.astype(np.float64)
    R_cur[:, :, 0] = R0
    j0 = _joints(fk, R_cur, beta, w0, cl, alt_tips)
    p0 = j0[:, :, pivot_joint]
    p_range = np.linalg.norm(p0, axis=-1, keepdims=True)
    p_dir = _normalize(p0)
    B_lat = np.stack(_tangent_basis(p0), axis=-1)
    lateral_cap = np.minimum(max_xy_m, 0.99 * p_range)
    lateral = np.zeros((*cl.shape, 2))
    prior = (0.006 / np.array([rot_prior_sigma_rad]*3 + [xy_prior_sigma_m]*2)) ** 2
    prior_normal = np.broadcast_to(np.diag(prior), (*cl.shape, 5, 5)).copy()
    c_cal = calibrated_conf(target_conf, conf_lo=conf_lo, conf_hi=conf_hi)
    extent_rad = _ray_extent(j0)
    extent_px = extent_rad * f_hand
    if guard_oof_swap:
        good, guard_mult, guard_counts = _valid_ray_mask(j0, ro, ray_ok, cl, f_hand, extent_rad)
    else:
        good = cl[..., None] & ray_ok & (np.linalg.norm(j0, axis=-1) > 0.035)
        guard_mult, guard_counts = np.ones_like(c_cal), dict(n_oof_masked=0, n_swap_masked=0)
    c_eff = c_cal * guard_mult

    def pivot_at(t_lat):
        # The tangent displacement fixes two coordinates. Solve the third on
        # the range sphere, keeping the pivot on its original hemisphere.
        radial = np.sqrt(np.maximum(p_range**2 - np.sum(t_lat**2, axis=-1, keepdims=True), 0.0))
        return p_dir * radial + (B_lat @ t_lat[..., None])[..., 0]

    def observations(j):
        perp = -np.einsum("...ij,...j->...i", E, j)
        along = np.sum(j * ro, axis=-1)
        error = np.linalg.norm(perp, axis=-1) / np.maximum(along, 1e-6) * f_hand[..., None]
        return perp, along, error

    def weighted_error(error):
        capped = np.where(weights > 0, np.minimum(error, 0.5 * extent_px[..., None]), 0.0)
        return np.sum(capped * weights, axis=-1) / weight_sum

    _, along, error = observations(j0)
    good &= along > 0
    weights = np.where(good & (c_eff > 0.05), c_eff, 0.0)
    weight_sum = np.maximum(weights.sum(-1), 1e-12)
    e0 = weighted_error(error)
    eligible = (cl & (p_range[..., 0] > 0.035) & ((weights > 0).sum(-1) >= min_active_joints)
                & (extent_rad >= min_extent_rad) & (e0 > deadzone_canvas_px))
    j = j0
    p = p0
    dj = np.empty((*j.shape, 5))
    dj[..., 3:] = B_lat[:, :, None, :, :]
    for iteration in range(n_iters if eligible.any() else 0):
        perp, along, error = observations(j)
        shrink = np.maximum(0, error - solve_deadzone_canvas_px) / np.maximum(error, 1e-6)
        residual = np.where(good[..., None], perp * shrink[..., None], 0.0)
        scale = np.maximum(min_huber_px, huber_extent_frac * _ray_extent(j) * f_hand)
        robust_weight = 1 / (1 + (error / scale[..., None]) ** 2)
        if iteration >= 2:
            robust_weight **= 3
        weight = np.where(good & (along > 0), c_eff * robust_weight, 0.0)
        rad = j - p[..., None, :]
        dj[..., :3] = np.cross(EYE3, rad[..., None, :]).swapaxes(-1, -2)
        A = np.einsum("...ij,...jk->...ik", E, dj)
        dx = _rigid_delta(A, weight, residual, R_root, R0, lateral, prior, prior_normal,
                          eligible, cl, state, delta_smooth_lam)
        step = _rigid_step(dx[..., :3], R_root, R0, max_rot_rad)
        lateral = _limit(lateral + _limit(dx[..., 3:], 0.012), lateral_cap)
        p_new = pivot_at(lateral)
        w = p_new + (step @ (w - p)[..., None])[..., 0]
        p = p_new
        R_root = step @ R_root
        R_cur[:, :, 0] = R_root
        j = _joints(fk, R_cur, beta, w, cl, alt_tips)

    e1 = weighted_error(observations(j)[2])
    alpha = _acceptance(e0 - e1, eligible, cl, state, min_gain_px, gain_ramp_px)
    out_R, out_w = R.copy(), wrist.copy()
    applied = alpha > 0
    angle, gain = np.zeros_like(alpha), np.zeros_like(alpha)
    if applied.any():
        a = alpha[applied, None, None]
        out_R[:, :, 0][applied] = proj_so3((1 - a) * R0[applied] + a * R_root[applied])
        pivot = _joints(fk, out_R, beta, w0, cl, alt_tips)[:, :, pivot_joint]
        desired = pivot_at(alpha[..., None] * lateral)[applied]
        out_w[applied] = w0[applied] + (desired - pivot[applied])
        final_j = _joints(fk, out_R, beta, out_w, cl, alt_tips)
        gain = e0 - weighted_error(observations(final_j)[2])
        gain = np.where(applied, gain, 0.0)
        angle[applied] = np.linalg.norm(
            _rotvec(out_R[:, :, 0][applied].astype(np.float64) @ R0[applied].swapaxes(-1, -2)), axis=-1,
        )
    stats = _trigger_stats(cl, eligible, alpha, angle, gain)
    stats.update(guard_counts)
    return dict(state, rotation=out_R, wrist=out_w), stats


def module_guarded_hinge_finger_polish(
    state, base_local_R, target_uv, target_conf, K, image_hw, fk, *, n_iters=1,
    conf_lo=0.84, conf_hi=0.95, max_angle_rad=0.14, base_prior_sigma_rad=0.12,
    deadzone_canvas_px=6.0, solve_deadzone_canvas_px=0.5,
    outlier_extent_frac=0.45, min_gain_px=1.0, gain_ramp_px=2.0,
    delta_smooth_lam=2.0, alt_tips=False,
):
    """Fit flexion with bounded angular steps about one axis per native finger joint."""
    R, beta, wrist, cl, K = _state_inputs(state, K)
    H, W = image_hw
    canvas_scale = max(H / 512.0, W / 896.0)
    trigger_dz_px = deadzone_canvas_px * canvas_scale
    solve_dz_px = solve_deadzone_canvas_px * canvas_scale
    base = np.asarray(base_local_R, dtype=np.float64)
    if base.shape == R.shape:
        base = base[:, :, 1:]
    if base.shape != R[:, :, 1:].shape:
        raise ValueError("base_local_R must contain 16 MANO rotations or the 15 finger rotations")
    R0 = np.where(cl[..., None, None, None], R, EYE3).astype(np.float64)
    base = np.where(np.isfinite(base).all((-3, -2, -1))[..., None, None, None],
                    base, R0[:, :, 1:])
    base = np.where(cl[..., None, None, None], base, EYE3)
    j0 = _joints(fk, R0, beta, wrist, cl, alt_tips)
    palm = _normalize(np.cross(j0[:, :, 5] - j0[:, :, 0], j0[:, :, 17] - j0[:, :, 0]))
    bone = j0[:, :, CHILD_OP] - j0[:, :, FINGER_OP]
    axis_cam = _normalize(np.cross(palm[..., None, :], bone))
    parents = PARENTS[1:]
    initial_parents = global_fk_rots(R0)[:, :, parents]
    axis_local = (initial_parents.swapaxes(-1, -2) @ axis_cam[..., None])[..., 0]
    base_transpose = base.swapaxes(-1, -2)
    prior = (0.006 / base_prior_sigma_rad) ** 2
    prior_diagonal = prior * np.eye(15)
    c_cal = calibrated_conf(target_conf, conf_lo=conf_lo, conf_hi=conf_hi)
    uv0, err0, good0, _ = _observations(j0, target_uv, K, cl, 0.0)
    ext0 = _extent(uv0)
    weights = np.where(good0 & (err0 <= outlier_extent_frac * ext0[..., None]), c_cal, 0.0)
    eligible = cl & ((weights > 0) & (err0 > trigger_dz_px)).any(-1)

    phi = np.zeros((*cl.shape, 15))
    R_cur, j = R0.copy(), j0
    for _ in range(n_iters if eligible.any() else 0):
        uv, error, good, residual = _observations(j, target_uv, K, cl, solve_dz_px)
        weight = np.where(good & (error <= outlier_extent_frac * _extent(uv)[..., None]), c_cal, 0.0)
        camera_axis = (global_fk_rots(R_cur)[:, :, parents] @ axis_local[..., None])[..., 0]
        rad = j[..., None, :] - j[:, :, None, FINGER_OP, :]
        dj = np.cross(camera_axis[:, :, None], rad) * ANCESTOR[None, None, :, 1:, None]
        A = _scaled_projection_jacobian(j, dj.swapaxes(-1, -2), K)
        base_dev = _rotvec(R_cur[:, :, 1:] @ base_transpose)
        prior_scale = np.einsum("...i,...ij,...j->...", axis_local, _so3_log_normal(base_dev), axis_local)
        prior_normal = prior_diagonal * prior_scale[..., None, :]
        prior_gradient = prior * (base_dev * axis_local).sum(-1)
        d_phi = _least_squares(A, weight, residual, prior_normal, prior_gradient)
        d_phi[~eligible] = 0
        d_phi = _smooth_tracks(d_phi, cl, state, delta_smooth_lam)
        d_phi[~eligible] = 0
        phi += np.clip(d_phi, -max_angle_rad, max_angle_rad)
        # Conjugating a camera increment by the parent yields an increment
        # about axis_local. Its scalar steps add exactly on that fixed hinge.
        R_cur[:, :, 1:] = _rotmat(phi[..., None] * axis_local) @ R0[:, :, 1:]
        j = _joints(fk, R_cur, beta, wrist, cl, alt_tips)

    e0 = _pixel_error(j0, target_uv, K, weights, None)
    e1 = _pixel_error(j, target_uv, K, weights, None)
    alpha = _acceptance(e0 - e1, eligible, cl, state, min_gain_px, gain_ramp_px)
    out_R = R.copy()
    gain = np.zeros_like(alpha)
    applied = alpha > 0
    if applied.any():
        polished = _rotmat((phi * alpha[..., None])[..., None] * axis_local) @ R0[:, :, 1:]
        out_R[:, :, 1:][applied] = polished[applied]
        final_j = _joints(fk, out_R, beta, wrist, cl, alt_tips)
        gain = e0 - _pixel_error(final_j, target_uv, K, weights, None)
        reject = applied & (gain < min_gain_px)
        alpha[reject] = 0
        out_R[:, :, 1:][reject] = R[:, :, 1:][reject]
    angle = np.max(np.abs(phi), axis=-1) * alpha
    return dict(state, rotation=out_R), _trigger_stats(cl, eligible, alpha, angle, gain)


def module_temporal_min_jerk(
    state, conf, K, image_hw, fk, *, lam_rot=1.2, lam_xy=1.6, lam_z=2.8, jerk_w=0.10,
    vel_ref_m_s=0.35, post_xy_pin=0.0, conf_lo=0.72, conf_hi=0.90, alt_tips=False,
):
    """Smooth global MANO rotations and camera-space wrist trajectories."""
    R, beta, wrist, cl, K = _state_inputs(state, K)
    out_R, out_w = R.copy(), wrist.copy()
    ts, ids = state["timestamps_s"], state["frame_ids"]
    c_cal = calibrated_conf(conf, conf_lo=conf_lo, conf_hi=conf_hi)
    data = 0.35 + 0.95 * c_cal.mean(axis=-1)
    segments = list(iter_segments(cl, ids, ts))
    if segments and max(lam_rot, lam_xy, lam_z) > 0:
        j = _joints(fk, R, beta, wrist, cl, alt_tips)
        for s, k in segments:
            dt = np.diff(ts[k])
            vel_w = np.linalg.norm(np.diff(wrist[k, s], axis=0), axis=-1) / dt
            relative = j[k, s] - j[k, s, :1]
            vel_r = np.linalg.norm(np.diff(relative, axis=0), axis=-1).mean(-1) / dt
            adapt_w = 1 / (1 + ((vel_w[:-1] + vel_w[1:]) / (2.8 * vel_ref_m_s)) ** 2)
            adapt_r = 1 / (1 + ((vel_r[:-1] + vel_r[1:]) / (2.0 * vel_ref_m_s)) ** 2)
            options = dict(data_w=data[k, s])
            if lam_rot > 0:
                G = global_fk_rots(R[k, s].astype(np.float64))
                smooth = smooth_banded_1d(G, ts[k], lam_rot * adapt_r, jerk_w * lam_rot, **options)
                out_R[k, s] = global_to_local_rots(proj_so3(smooth))
            if lam_xy > 0:
                out_w[k, s, :2] = smooth_banded_1d(wrist[k, s, :2], ts[k], lam_xy * adapt_w,
                                                    jerk_w * lam_xy, **options)
            if lam_z > 0:
                out_w[k, s, 2] = smooth_banded_1d(wrist[k, s, 2], ts[k], lam_z * adapt_w,
                                                   jerk_w * lam_z, **options)

    if post_xy_pin > 0:
        target_uv = source_uv_from_raw(state)
        j = _joints(fk, out_R, beta, out_w, cl, alt_tips)
        uv, error, good, _ = _observations(j, target_uv, K, cl, 0.0)
        scale = 6.0 * max(image_hw[0] / 512.0, image_hw[1] / 896.0)
        weight = np.where(good, c_cal / (1 + (error / scale) ** 2), 0)
        delta_uv = np.where(good[..., None], target_uv - uv, 0.0)
        delta_xy = np.einsum("tij,tskj->tski", np.linalg.inv(K[:, :2, :2]), delta_uv) * j[..., 2:]
        shift = (weight[..., None] * delta_xy).sum(axis=2) / np.maximum(weight.sum(-1)[..., None], 1e-12)
        shift = _smooth_tracks(shift, cl, state, 3.5)
        shift = _limit(shift, 0.008)
        out_w[cl, :2] += min(post_xy_pin, 1.0) * shift[cl]
    return dict(state, rotation=out_R, wrist=out_w)


def module_palm_depth_anchor(
    state, conf, depth_m, K, fk, *, depth_confidence=None, skin_offset_m=0.012,
    conf_lo=0.72, conf_hi=0.90, patch_r=2, min_valid_px=12, max_patch_mad_m=0.012,
    max_patch_mad_frac=0.03, max_point_res_m=0.12, max_inter_mad_m=0.025, min_anchors=3,
    deadzone_m=0.006, prior_weight=0.35, smooth_lam=4.0, max_shift_m=0.10, alt_tips=False,
):
    """Estimate camera-Z correction from consistent registered palm depths."""
    R, beta, wrist, cl, K = _state_inputs(state, K)
    depth_m = np.asarray(depth_m)
    if (depth_m.ndim != 3 or len(depth_m) != len(wrist) or min(depth_m.shape[1:]) < 1
            or tuple(depth_m.shape[1:]) != tuple(state.get("image_hw", depth_m.shape[1:]))):
        raise ValueError("Depth must match the registered raster [T,H,W]")
    if depth_confidence is not None:
        depth_confidence = np.asarray(depth_confidence)
        if depth_confidence.shape != depth_m.shape:
            raise ValueError("Depth confidence must match the depth raster")
    H, W = depth_m.shape[1:]
    palm_idx = [0, 5, 9, 13, 17]
    palm = fk.kinematics(R, beta, wrist, cl, alt=alt_tips)[:, :, palm_idx]
    anchor = np.concatenate([palm, palm.mean(axis=2, keepdims=True)], axis=2)
    c_cal = calibrated_conf(conf, conf_lo=conf_lo, conf_hi=conf_hi)[..., palm_idx]
    c_cal = np.concatenate([c_cal, c_cal.mean(axis=-1, keepdims=True)], axis=-1)
    z = anchor[..., 2]
    uv = project_pts(anchor, K)
    in_bounds = ((uv >= patch_r) & (uv < np.array([W, H]) - patch_r)).all(-1)
    anchor_ok = cl[..., None] & (c_cal >= 0.15) & (z >= 0.12) & in_bounds

    offsets = np.arange(-patch_r, patch_r + 1)
    dx, dy = np.meshgrid(offsets, offsets)
    xy = np.rint(np.where(anchor_ok[..., None], uv, 0.0)).astype(np.intp)
    x, y = xy[..., 0, None] + dx.ravel(), xy[..., 1, None] + dy.ravel()
    t_idx = np.arange(len(wrist))[:, None, None, None]
    index = (t_idx, np.clip(y, 0, H - 1), np.clip(x, 0, W - 1))
    samples = depth_m[index]
    ok = (anchor_ok[..., None] & (x >= 0) & (x < W) & (y >= 0) & (y < H)
          & np.isfinite(samples) & (samples >= 0.12) & (samples <= 2.5))
    if depth_confidence is not None:
        pixel_conf = depth_confidence[index]
        ok &= np.isfinite(pixel_conf) & (pixel_conf >= 0.05)

    residuals = np.full(z.shape, np.nan)
    enough = ok.sum(-1) >= max(1, min_valid_px)
    if enough.any():
        patches = np.where(ok[enough], samples[enough], np.nan)
        med = np.nanmedian(patches, axis=-1)
        mad = np.nanmedian(np.abs(patches - med[..., None]), axis=-1)
        residual = med - (z[enough] - skin_offset_m)
        accepted = ((mad <= np.maximum(max_patch_mad_m, max_patch_mad_frac * med))
                    & (np.abs(residual) <= max_point_res_m))
        residuals[enough] = np.where(accepted, residual, np.nan)

    n_anchors = np.isfinite(residuals).sum(-1)
    supported = n_anchors >= max(1, min_anchors)
    data_w = np.zeros(cl.shape)
    obs = np.zeros(cl.shape)
    anchored = np.zeros(cl.shape, dtype=bool)
    if supported.any():
        r = residuals[supported]
        center = np.nanmedian(r, axis=-1)
        deviation = np.abs(r - center[..., None])
        inter_mad = np.nanmedian(deviation, axis=-1)
        consensus = inter_mad <= max_inter_mad_m
        r, deviation = r[consensus], deviation[consensus]
        weights = np.where(np.isfinite(r), 1 / (1 + (deviation / 0.015) ** 2), 0.0)
        dz = (weights * np.nan_to_num(r, nan=0.0)).sum(-1) / weights.sum(-1)
        anchored[supported] = consensus
        obs[anchored] = dz
        data_w[anchored] = (np.minimum(n_anchors[anchored] / 5.0, 1.0) / (1 + (dz / 0.06) ** 2)
                            / (1 + (inter_mad[consensus] / 0.012) ** 2))

    shrunk = np.sign(obs) * np.maximum(np.abs(obs) - deadzone_m, 0.0)
    precision = data_w + prior_weight
    shift = np.divide(data_w * shrunk, precision, out=np.zeros_like(obs), where=precision > 0)
    if smooth_lam > 0:
        ts = state["timestamps_s"]
        for s, k in iter_segments(cl, state["frame_ids"], ts):
            if data_w[k, s].any() and np.count_nonzero(precision[k, s] > 0) >= 2:
                shift[k, s] = smooth_banded_1d(shift[k, s], ts[k], smooth_lam, data_w=precision[k, s])
    shift = np.clip(shift, -max_shift_m, max_shift_m)
    pivot = palm[:, :, 2]
    pz = pivot[..., 2]
    ratio = shift / np.maximum(pz, 0.08)
    moved = cl & (shift != 0) & (pz > 0) & (ratio > -1.0)
    out_w = wrist.copy()
    out_w[moved] += ratio[moved, None] * pivot[moved]
    abs_shift = np.abs(shift[moved])
    stats = dict(n_valid=int(cl.sum()), n_anchored=int(anchored.sum()), n_adjusted=int(moved.sum()),
                 mean_abs_shift_m=float(abs_shift.mean()) if abs_shift.size else 0.0,
                 max_abs_shift_m=float(abs_shift.max(initial=0.0)))
    return dict(state, wrist=out_w), stats


def refine_sequence(raw, conf, fk, config=None, alt_tips=False, snapshot=None,
                    depth_m=None, depth_confidence=None):
    """Refine a raw clip. Config accepts enable flags and per-stage kwargs.

    Stage option dictionaries are gap_rescue, beta_unify, rigid_align,
    hinge_polish, depth_anchor and temporal_smooth. Hinge polish defaults to disabled.
    Snapshots mark the state after gap rescue, beta unification, rigid alignment,
    depth anchoring when depth is supplied, and final FK.
    """
    start = perf_counter()
    cfg = {} if config is None else dict(config)
    K, image_hw = raw["K"], raw["image_hw"]
    state = dict(raw)
    ray_space = "direct_ray_opt" in raw
    enable_rigid = cfg.get("enable_rigid", True)
    enable_hinge = cfg.get("enable_hinge", False) and not ray_space
    enable_depth = depth_m is not None and cfg.get("enable_depth_anchor", True)
    target_uv = source_uv_from_raw(raw) if (enable_rigid and not ray_space) or enable_hinge else None
    rigid = module_rigid_wrist_align
    rigid_args = (target_uv, conf, K, image_hw, fk)
    if ray_space:
        rigid = module_rigid_wrist_align_ray_space
        ray_obs = raw["direct_ray_opt"]
        ray_valid = raw.get("direct_ray_opt_valid", raw.get("direct_ray_valid", np.isfinite(ray_obs).all(-1)))
        intrinsics = _intrinsics(K, len(raw["valid"]))
        focal = np.sqrt(intrinsics[:, 0, 0] * intrinsics[:, 1, 1])
        focal_px = raw.get("local_focal_px", np.broadcast_to(focal[:, None], raw["valid"].shape))
        rigid_args = (ray_obs, ray_valid, conf, focal_px, fk)
    report = dict(rescued_slots=0, ray_space=ray_space, depth_anchor=dict(enabled=False))
    before = int(state["valid"].sum())
    stages = (
        ("gap_rescue", cfg.get("enable_gap_rescue", True), module_gap_rescue, (K, image_hw, fk)),
        ("beta_unify", cfg.get("enable_beta_unify", True), module_beta_unify, (conf,)),
        ("rigid_align", enable_rigid, rigid, rigid_args),
        ("hinge_polish", enable_hinge, module_guarded_hinge_finger_polish,
         (target_uv, conf, K, image_hw, fk)),
        ("depth_anchor", enable_depth, module_palm_depth_anchor, (conf, depth_m, K, fk)),
        ("temporal_smooth", cfg.get("enable_smooth", True), module_temporal_min_jerk,
         (conf, K, image_hw, fk)),
    )
    for name, enabled, run, args in stages:
        report[f"{name}_s"] = 0.0
        if enabled:
            t = perf_counter()
            options = cfg.get("smooth", {}) if name == "temporal_smooth" else {}
            kwargs = {**options, **cfg.get(name, {})}
            if name != "beta_unify":
                kwargs["alt_tips"] = alt_tips
            if name == "hinge_polish":
                # Rigid alignment preserves the gap-rescued local finger rotations.
                args = (state["rotation"], *args)
            if name == "depth_anchor":
                kwargs["depth_confidence"] = depth_confidence
            result = run(state, *args, **kwargs)
            if isinstance(result, tuple):
                state, report[name] = result
            else:
                state = result
            report[f"{name}_s"] = perf_counter() - t
            if name == "gap_rescue":
                report["rescued_slots"] = int(state["valid"].sum()) - before
            if name == "depth_anchor":
                report[name]["enabled"] = True
        if snapshot is not None and (name in ("gap_rescue", "beta_unify", "rigid_align")
                                     or (name == "depth_anchor" and depth_m is not None)):
            snapshot(name, state)
    report["smooth_s"] = report["temporal_smooth_s"]
    t = perf_counter()
    state["joints_camera_m"] = fk.kinematics(
        state["rotation"], state["beta"], state["wrist"], state["valid"], alt=alt_tips,
    )
    report["final_fk_s"] = perf_counter() - t
    report["total_s"] = perf_counter() - start
    if snapshot is not None:
        snapshot("final", state)
    return state, report
