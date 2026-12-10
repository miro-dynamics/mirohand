"""Deterministic CPU tests for analytical refinement and inference integration."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

# Discovery with `-s postprocessing` imports this file as a top-level module.
if not __package__:
    __package__ = "postprocessing"

from . import api, camera
from .__main__ import main
from .api import optimize
from .common import entropy_confidence
from .inference import load_video, predict_and_optimize, predict_sequence
from .refiner import (
    ANCESTOR, INV, NATIVE_P, ORDER, PARENTS, W8,
    _valid_self2d_mask, calibrated_conf,
    global_fk_rots, global_to_local_rots, iter_segments,
    module_beta_unify, module_gap_rescue, module_guarded_hinge_finger_polish,
    module_palm_depth_anchor, module_rigid_wrist_align, module_rigid_wrist_align_ray_space,
    module_temporal_min_jerk, refine_sequence, predict_sequence_overlap,
    project_pts, proj_so3, smooth_banded_1d, source_uv_from_raw,
)
from .tests import FakeEngine, raw_fixture

HW = np.array([512, 896])
K0 = np.array([[1750., 0., 447.5], [0., 1720., 255.5], [0., 0., 1.]])
K_CLOSE = K0.copy()
K_CLOSE[:2, :2] *= 1.7
TIP_IDX = [4, 8, 12, 16, 20]
PALM_ANCHORS = [0, 5, 9, 13, 17]


def fisheye_calibration(hw, *, opt_hw=None, rotation=None):
    h, w = hw
    oh, ow = opt_hw or hw
    return dict(
        image_model="fisheye624_native", ray_axes="native_sensor", image_size_hw=list(hw),
        K=[[180., 0., w // 2], [0., 180., h // 2], [0., 0., 1.]],
        distortion=[0.] * 12, max_angle=np.deg2rad(85), image_rotation_cw=0,
        optimization_camera=dict(
            K=[[160., 0., ow // 2], [0., 160., oh // 2], [0., 0., 1.]],
            R_from_native=(np.eye(3) if rotation is None else rotation).tolist(),
            image_size_hw=[oh, ow],
        ),
    )


class SyntheticMano:
    """Native MANO hierarchy with independent, slightly curved finger chains."""

    def __init__(self):
        self.offsets = np.zeros((2, 21, 3))
        chains = (
            ([13, 14, 15, 16], [[-.035, .028, -.005], [-.023, .018, .002], [-.015, .017, .004], [-.012, .016, .002]]),
            ([1, 2, 3, 17], [[-.024, .082, .000], [-.002, .042, .006], [.000, .027, .003], [.002, .020, -.001]]),
            ([4, 5, 6, 18], [[.000, .087, .000], [.000, .045, .004], [.001, .030, .005], [.000, .022, .003]]),
            ([10, 11, 12, 19], [[.022, .078, .004], [.004, .037, .005], [.002, .025, .008], [.003, .021, .004]]),
            ([7, 8, 9, 20], [[.040, .064, -.003], [.009, .028, .008], [.007, .020, .007], [.004, .016, .003]]),
        )
        for chain, offsets in chains:
            self.offsets[:, chain] = offsets
        self.offsets[0, :, 0] *= -1

    def kinematics(self, r, b, w, cl, alt=False):
        local = np.where(cl[..., None, None, None], r, np.eye(3))
        global_r = np.empty_like(local)
        global_r[:, :, 0] = local[:, :, 0]
        points = np.zeros((*cl.shape, 21, 3))
        points[:, :, 0] = np.where(cl[..., None], w, [0, 0, 0.5])
        scale = 1 + 0.02 * np.where(cl, b[..., 0], 0.0)
        for i, upstream in enumerate(NATIVE_P[1:], 1):
            offset = self.offsets[:, i] * scale[..., None]
            if alt and i >= 16:
                offset = offset * 1.05
            upstream_r = global_r[:, :, upstream]
            points[:, :, i] = points[:, :, upstream] + (upstream_r @ offset[..., None])[..., 0]
            if i < len(PARENTS):
                global_r[:, :, i] = upstream_r @ local[:, :, i]
        points[~cl] = np.nan
        return points[:, :, ORDER]


def make_state(n=8, dtype=np.float64):
    r = np.broadcast_to(np.eye(3), (n, 2, 16, 3, 3)).copy().astype(dtype)
    r[:, :, 0] = Rotation.from_euler("x", 24, degrees=True).as_matrix()
    r[:, :, 1:] = Rotation.from_euler("x", np.linspace(-4, 6, 15)[:, None], degrees=True).as_matrix()
    w = np.broadcast_to([[.032, -.090, .51], [-.032, -.090, .51]], (n, 2, 3)).copy().astype(dtype)
    return dict(rotation=r, wrist=w, beta=np.zeros((n, 2, 10), dtype=dtype),
                valid=np.ones((n, 2), bool), frame_ids=np.arange(n),
                timestamps_s=np.arange(n) / 30.0)


def joints(fk, state, alt=False):
    return fk.kinematics(state["rotation"], state["beta"], state["wrist"], state["valid"], alt)


def angle_deg(a, b):
    relative = a @ b.swapaxes(-1, -2)
    return np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude())


class MockEngine:
    def __init__(self, fk):
        self.fk = fk
        self.calls = []
        self.aff = np.array([[1.25, 0., 10.], [0., 1.20, 8.], [0., 0., 1.]])

    def predict_clip(self, rgb, *, K, mode, include_heatmaps, presence_threshold, camera_model="pinhole"):
        lo = int(rgb[0, 0, 0, 0])
        n = len(rgb)
        assert camera_model == "pinhole" and mode == "rgb_k" and include_heatmaps and presence_threshold == 0.5
        self.calls.append((lo, n, K.copy()))
        state = make_state(n)
        state["rotation"][:, :, 0] = Rotation.from_euler("z", lo * 0.3, degrees=True).as_matrix()
        state["wrist"][:, :, 0] = lo * .001
        j = joints(self.fk, state)
        canvas_uv = project_pts(j, K) * [1.25, 1.20] + [10, 8]
        score = np.broadcast_to([.8, .6], (n, 2))
        keep = np.broadcast_to([True, False], (n, 2))
        # Fixed point confidence isolates the presence fallback.
        logits = np.full((n, 2, 21, 4), .95)
        return dict(mano_rotation_matrices=state["rotation"], mano_shape=state["beta"],
                    wrist_root_translation=state["wrist"], joints_camera=j,
                    display_keep=keep, presence_score=score, direct_uv_px=canvas_uv,
                    heatmap_logits=logits), dict(
                        checkpoint_sha256="test",
                        preprocessing=dict(input_rectified_to_canvas=np.broadcast_to(self.aff, (n, 3, 3))),
                    )


class RefinerTests(unittest.TestCase):
    def setUp(self):
        self.fk = SyntheticMano()

    def test_order_and_global_roundtrip(self):
        for i in range(1, 16):
            child = INV[i] + 1
            self.assertEqual(NATIVE_P[ORDER[child]], i)
            self.assertTrue(ANCESTOR[child, i])
            self.assertFalse(ANCESTOR[INV[i], i])
            self.assertEqual(PARENTS[i], NATIVE_P[i])
        r = make_state()["rotation"]
        np.testing.assert_allclose(global_to_local_rots(global_fk_rots(r)), r, atol=1e-14)
        self.assertAlmostEqual(np.linalg.det(proj_so3(np.diag([-1., 1., 1.]))), 1)
        np.testing.assert_allclose(calibrated_conf(np.array([np.nan, .72, .81, .90])),
                                   [0, 0, .25, 1], atol=1e-14)

    def rigid_fixture(self, dtype=np.float64):
        state = make_state(dtype=dtype)
        state["rotation"][:, :, 0] = Rotation.from_euler("x", 58, degrees=True).as_matrix()
        start = joints(self.fk, state)
        pivot = start[:, :, 9, :]
        ax = np.array([.08, -.10, 1.0])
        dR = Rotation.from_rotvec(np.deg2rad(25.) * ax / np.linalg.norm(ax)).as_matrix()
        t_xy = np.array([.012, -.009])
        r = state["rotation"].astype(np.float64).copy()
        r[:, :, 0] = dR @ r[:, :, 0]
        w = pivot + (dR @ (state["wrist"] - pivot)[..., None])[..., 0]
        w[..., :2] += t_xy
        gt = dict(state, rotation=r, wrist=w)
        return state, gt, project_pts(joints(self.fk, gt), K_CLOSE), t_xy

    def test_rigid_recovery(self):
        state, gt, uv, t_xy = self.rigid_fixture(dtype=np.float32)
        conf = np.full(uv.shape[:-1], .95)
        out, stat = module_rigid_wrist_align(state, uv, conf, K_CLOSE, HW, self.fk)
        self.assertEqual(out["rotation"][:, :, 1:].tobytes(), state["rotation"][:, :, 1:].tobytes())
        self.assertLess(angle_deg(out["rotation"][:, :, 0], gt["rotation"][:, :, 0]).max(), 1.5)
        pivot_before, pivot_after = (joints(self.fk, st)[:, :, 9] for st in (state, out))
        np.testing.assert_allclose(pivot_after[..., 2], pivot_before[..., 2], atol=4e-8, rtol=0)
        self.assertLess(np.linalg.norm(pivot_after[..., :2] - pivot_before[..., :2] - t_xy, axis=-1).max(), .002)
        self.assertGreater(stat["mean_alpha"], 0.99)

    def test_ray_space_rigid_align_wide_fov_and_swap_guard(self):
        for view_angle in (82, 108):
            with self.subTest(view_angle=view_angle):
                state = make_state(2)
                state["wrist"][:, :, 0] = [.092, -.092]
                view = Rotation.from_euler("y", view_angle, degrees=True).as_matrix()
                state["wrist"] = state["wrist"] @ view.T
                state["rotation"][:, :, 0] = view @ state["rotation"][:, :, 0]
                initial = joints(self.fk, state)
                pivot = initial[:, :, 9]
                radius = np.linalg.norm(pivot, axis=-1, keepdims=True)
                direction = pivot / radius
                self.assertTrue((np.rad2deg(np.arccos(direction[..., 2])) > 70).all())
                if view_angle > 90:
                    self.assertTrue((initial[..., 2] <= 0).all())
                tangent = np.cross([0., 1., 0.], direction)
                tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True)
                shift = .012 * tangent - .008 * np.cross(direction, tangent)
                desired_pivot = direction * np.sqrt(radius**2 - np.sum(shift**2, axis=-1, keepdims=True)) + shift
                delta = Rotation.from_rotvec(np.deg2rad(18) * view[:, 2]).as_matrix()
                target = (initial - pivot[..., None, :]) @ delta.T + desired_pivot[..., None, :]
                rays = target / np.linalg.norm(target, axis=-1, keepdims=True)
                if view_angle > 90:
                    self.assertTrue((rays[..., 2] <= 0).all())
                valid = np.ones(rays.shape[:-1], bool)
                conf = np.full(rays.shape[:-1], .98)
                solve = dict(solve_deadzone_canvas_px=0., gain_ramp_px=.25)
                clean, stats = module_rigid_wrist_align_ray_space(
                    state, rays, valid, conf, 700., self.fk, **solve,
                )
                self.assertEqual(stats["n_adjusted"], 4)
                self.assertEqual(stats["n_swap_masked"], 0)
                swapped = rays.copy()
                swapped[:, 0, 9] = direction[:, 1]
                out, stats = module_rigid_wrist_align_ray_space(
                    state, swapped, valid, conf, 700., self.fk, **solve,
                )
                self.assertEqual(stats["n_swap_masked"], 2)
                self.assertEqual(stats["n_adjusted"], 4)
                for recovered in (clean, out):
                    actual = joints(self.fk, recovered)[:, :, 9]
                    np.testing.assert_allclose(np.linalg.norm(actual, axis=-1), radius[..., 0], atol=1e-14, rtol=0)
                    np.testing.assert_allclose(actual, desired_pivot, atol=.0015, rtol=0)
                    self.assertLess(angle_deg(recovered["rotation"][:, :, 0], delta @ state["rotation"][:, :, 0]).max(), 2.)
                    np.testing.assert_array_equal(recovered["rotation"][:, :, 1:], state["rotation"][:, :, 1:])

    def test_palm_depth_anchor_recovers_z_preserves_shape_and_rejects_outliers(self):
        state = make_state(4)
        state["valid"][:, 1] = False
        state["image_hw"] = (128, 160)
        K = np.array([[300., 0, 80], [0, 300., 64], [0, 0, 1.]])
        initial = joints(self.fk, state)[:, 0]
        palm = initial[0, PALM_ANCHORS]
        anchors = np.concatenate((palm, palm.mean(axis=0, keepdims=True)))
        depth = np.full((4, *state["image_hw"]), np.nan)
        skin_offset, bias = .012, .045
        pixels = np.rint(project_pts(anchors[None, None], K)[0, 0]).astype(int)
        for (x, y), z in zip(pixels, anchors[:, 2]):
            patch = (slice(y - 2, y + 3), slice(x - 2, x + 3))
            depth[0][patch] = z + bias - skin_offset
            depth[1][patch] = z - .20  # A nearer held object beyond the residual bound.
            depth[2][patch] = z + bias - skin_offset + np.array([-.06, -.06, 0., .06, .06])
        self.assertTrue(np.isnan(depth[3]).all())
        conf = np.full((4, 2, 21), .98)
        # Isolate the depth measurement from the optional prior, deadzone, and smoothing.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out, stats = module_palm_depth_anchor(
                state, conf, depth, K, self.fk, skin_offset_m=skin_offset,
                prior_weight=0., deadzone_m=0., smooth_lam=0.,
            )
            no_depth, empty_stats = module_palm_depth_anchor(state, conf, np.full_like(depth, np.nan), K, self.fk)
        self.assertEqual(stats["n_anchored"], 1)
        self.assertEqual(stats["n_adjusted"], 1)
        self.assertEqual(empty_stats["n_anchored"], 0)
        self.assertEqual(empty_stats["n_adjusted"], 0)
        np.testing.assert_array_equal(no_depth["wrist"], state["wrist"])
        np.testing.assert_array_equal(out["wrist"][1:], state["wrist"][1:])
        np.testing.assert_array_equal(out["rotation"], state["rotation"])
        np.testing.assert_array_equal(out["beta"], state["beta"])
        updated = joints(self.fk, out)[0, 0]
        pivot = initial[0, 9]
        self.assertAlmostEqual(updated[9, 2], pivot[2] + bias, places=12)
        np.testing.assert_allclose(updated[9] - pivot, bias * pivot / pivot[2], atol=1e-14, rtol=0)
        # The middle MCP is the palm point whose pixel the viewing-ray shift fixes.
        np.testing.assert_allclose(project_pts(updated[None, None], K)[0, 0, 9],
                                   project_pts(initial[None, :1], K)[0, 0, 9], atol=1e-5, rtol=0)
        # Translation-only alignment suffices for zero PA error, and wrist subtraction gives zero RR error.
        np.testing.assert_allclose(updated - updated.mean(axis=0),
                                   initial[0] - initial[0].mean(axis=0), atol=1e-12, rtol=0)
        np.testing.assert_allclose(updated - updated[0], initial[0] - initial[0, 0], atol=1e-12, rtol=0)

    def test_rigid_rejects_low_confidence_and_deadzone(self):
        state, _, uv, _ = self.rigid_fixture(dtype=np.float32)
        noise = project_pts(joints(self.fk, state), K_CLOSE) + [2., -2.]
        for target, confidence in ((uv, .60), (noise, .95)):
            with self.subTest(confidence=confidence):
                out, stat = module_rigid_wrist_align(
                    state, target, np.full(uv.shape[:-1], confidence), K_CLOSE, HW, self.fk,
                )
                self.assertEqual(stat["mean_alpha"], 0.0)
                for key in ("rotation", "wrist", "beta", "valid"):
                    self.assertEqual(out[key].tobytes(), state[key].tobytes())

        conf = np.full(uv.shape[:-1], .95)
        conf[3] = .60
        uv[4] = noise[4]
        out, stat = module_rigid_wrist_align(state, uv, conf, K_CLOSE, HW, self.fk)
        self.assertGreater(stat["mean_alpha"], 0.0)
        for key in ("rotation", "wrist"):
            self.assertEqual(out[key][3:5].tobytes(), state[key][3:5].tobytes())

    def test_rigid_outliers_and_partial_blend(self):
        state, gt, uv, t_xy = self.rigid_fixture()
        clean_uv = uv.copy()
        bad_tips = TIP_IDX[:3]
        uv[:, :, bad_tips] += [[150., 0.], [0., -150.], [-150., 0.]]
        conf = np.full(uv.shape[:-1], .95)
        out, _ = module_rigid_wrist_align(state, uv, conf, K_CLOSE, HW, self.fk)
        self.assertLess(angle_deg(out["rotation"][:, :, 0], gt["rotation"][:, :, 0]).max(), 4.5)
        pivot_shift = (joints(self.fk, out) - joints(self.fk, state))[:, :, 9, :2]
        self.assertLess(np.linalg.norm(pivot_shift - t_xy, axis=-1).max(), .002)
        inliers = np.setdiff1d(np.arange(21), bad_tips)
        before = project_pts(joints(self.fk, state), K_CLOSE) - clean_uv
        after = project_pts(joints(self.fk, out), K_CLOSE) - clean_uv
        self.assertLess(np.linalg.norm(after[:, :, inliers]), 0.1 * np.linalg.norm(before[:, :, inliers]))

        out, stat = module_rigid_wrist_align(state, clean_uv, conf, K_CLOSE, HW, self.fk, gain_ramp_px=500)
        self.assertGreater(stat["mean_alpha"], 0.0)
        self.assertLess(stat["mean_alpha"], 1.0)
        np.testing.assert_allclose(joints(self.fk, out)[:, :, 9, 2],
                                   joints(self.fk, state)[:, :, 9, 2], atol=3e-15, rtol=0)

    def test_rigid_acceptance_requires_gain(self):
        state, _, uv, _ = self.rigid_fixture(dtype=np.float32)
        out, stat = module_rigid_wrist_align(
            state, uv, np.full(uv.shape[:-1], .95), K_CLOSE, HW, self.fk, min_gain_px=1000,
        )
        self.assertEqual(stat["n_eligible"], state["valid"].sum())
        self.assertEqual(stat["n_adjusted"], 0)
        np.testing.assert_array_equal(out["rotation"], state["rotation"])
        np.testing.assert_array_equal(out["wrist"], state["wrist"])

    def test_masks_out_of_frame_traps_and_cross_hand_swaps(self):
        uv = np.broadcast_to(np.array([150., 200.]), (1, 2, 21, 2)).copy()
        uv[:, 1, :, 0] = 600.
        uv[0, 0, 0] = [-50., 200.]
        uv[0, 0, 1] = [-2., 200.]
        target = uv.copy()
        target[0, 0, :5] = [[150., 200.], [2., 200.], [600., 200.], [3., 200.], [np.nan, np.nan]]
        xyz = np.broadcast_to([0., 0., .5], (1, 2, 21, 3))
        good, weight, counts = _valid_self2d_mask(
            xyz, uv, target, np.ones((1, 2), bool), HW, np.full((1, 2), 90.),
        )
        np.testing.assert_array_equal(good[0, 0, :6], [False, False, False, True, False, True])
        np.testing.assert_array_equal(weight[0, 0, :6], [0., 0., 0., .25, 0., 1.])
        self.assertEqual(counts, dict(n_oof_masked=2, n_swap_masked=1))

    def test_overlap(self):
        for n in (5, 8, 12, 48, 64, 63):
            with self.subTest(n=n):
                engine = MockEngine(self.fk)
                rgb = np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None], (n, 4, 8, 3))
                K = np.tile(K0, (n, 1, 1))
                if n != 5:
                    K[:, 0, 2] += np.arange(n)
                ids, ts = 200 + 2 * np.arange(n), 4.0 + np.arange(n) / 45
                raw, conf, receipts, info = predict_sequence_overlap(
                    engine, rgb, K if n != 5 else K0, frame_ids=ids, timestamps_s=ts,
                    fk=self.fk, entropy_fn=lambda x: x[..., 0], expected_sha256="test", alt_tips=True,
                )
                starts = [0] if n <= 8 else list(range(0, n - 8, 4)) + [n - 8]
                self.assertEqual([call[0] for call in engine.calls], starts)
                self.assertEqual(len(receipts), len(starts))
                np.testing.assert_array_equal(raw["frame_ids"], ids)
                np.testing.assert_array_equal(raw["timestamps_s"], ts)
                self.assertEqual(str(raw["source"]), "test")
                self.assertEqual(str(raw["mode"]), "rgb_k")
                self.assertEqual(str(raw["output_frame"]), "optimization_camera")
                weight = np.zeros((len(starts), n))
                for row, (lo, count, K_slice) in enumerate(engine.calls):
                    self.assertEqual(count, min(8, n - lo))
                    np.testing.assert_array_equal(K_slice, K[lo:lo+count].astype(np.float32))
                    weight[row, lo:lo+count] = W8[:count]
                np.testing.assert_array_equal(info["coverage"], (weight > 0).sum(axis=0))
                np.testing.assert_allclose(raw["wrist"][:, 0, 0], ((weight.T @ starts) / weight.sum(axis=0))*.001, atol=1e-8)
                self.assertEqual(info["fallback_kept_slots"], n)
                self.assertTrue(raw["valid"].all())
                np.testing.assert_allclose(raw["score"], np.broadcast_to([.8, .6], (n, 2)), atol=1e-7)
                np.testing.assert_allclose(conf, .95)
                R = raw["rotation"]
                np.testing.assert_allclose(R @ R.swapaxes(-1, -2), np.broadcast_to(np.eye(3), R.shape), atol=2e-7)
                np.testing.assert_allclose(np.linalg.det(R), 1, atol=2e-7)
                np.testing.assert_allclose(raw["joints"], joints(self.fk, raw, alt=True), atol=7e-8)
                np.testing.assert_allclose(source_uv_from_raw(raw), info["fused_source_uv_px"], atol=1e-4)
                np.testing.assert_allclose(info["uv_overlap_std_px"][info["coverage"] == 1], 0, atol=3e-5)
                if n > 8:
                    self.assertGreater(info["uv_overlap_std_px"].max(), .1)
                    self.assertLess(np.max(np.diff(raw["wrist"][:, 0, 0])), .0035)

    def test_predict_sequence_overlap_and_validation(self):
        rgb = np.broadcast_to(np.arange(13, dtype=np.uint8)[:, None, None, None], (13, 4, 8, 3))
        ids, ts = 20 + 3 * np.arange(13), 1 + np.arange(13) / 24
        options = dict(frame_ids=ids, timestamps_s=ts, expected_sha256="test")
        engine = MockEngine(self.fk)
        raw, conf, receipts = predict_sequence(engine, rgb, K0, stride=np.int64(4), **options)
        self.assertEqual([call[0] for call in engine.calls], [0, 4, 5])
        self.assertEqual(len(receipts), 3)
        np.testing.assert_array_equal(raw["frame_ids"], ids)
        np.testing.assert_array_equal(raw["timestamps_s"], ts)
        np.testing.assert_array_equal(raw["image_hw"], rgb.shape[1:3])
        np.testing.assert_array_equal(conf, entropy_confidence(np.full((13, 2, 21, 4), .95)))
        self.assertAlmostEqual(raw["wrist"][4, 0, 0], .004 * W8[0] / (W8[4] + W8[0]))
        with self.assertRaisesRegex(ValueError, "Actual checkpoint SHA256"):
            predict_sequence(engine, rgb, K0, stride=4, **dict(options, expected_sha256="wrong"))
        for stride in (0, 9, 4.0, True, False, np.bool_(True)):
            with self.subTest(stride=stride), self.assertRaisesRegex(ValueError, "stride must be an integer"):
                predict_sequence(engine, rgb, K0, stride=stride, **options)
            with self.subTest(stride=stride), self.assertRaisesRegex(ValueError, "integer stride"):
                predict_sequence_overlap(engine, rgb, K0, stride=stride, **options)
        with self.assertRaisesRegex(ValueError, "Expected explicitly declared fisheye624_native"):
            predict_sequence(engine, rgb, None, stride=4, calibration={}, **options)
        cal = fisheye_calibration(rgb.shape[1:3])
        with self.assertRaisesRegex(ValueError, "not a second ambiguous K"):
            predict_sequence(engine, rgb, K0, stride=4, calibration=cal, **options)
        with self.assertRaisesRegex(ValueError, "Pass fisheye distortion inside calibration"):
            predict_sequence(engine, rgb, None, stride=4, calibration=cal, distortion=np.zeros(5), **options)
        for depth in (None, np.ones((13, 4, 7), np.float32), np.ones((13, 4, 8), np.uint16)):
            with self.subTest(depth=type(depth) if depth is None else (depth.shape, depth.dtype)):
                with self.assertRaisesRegex(ValueError, "Depth must be floating registered"):
                    predict_sequence(engine, rgb, K0, stride=4, mode="rgb_k_depth", depth_m=depth, **options)

    def test_camera_rectification_maps_handles_float64_optimization_k_and_remap_outputs_rays(self):
        hw = (512, 896)
        angle = np.deg2rad(30)
        rotation = Rotation.from_euler("y", angle).as_matrix()
        cal = fisheye_calibration(hw, opt_hw=(6, 8), rotation=rotation)
        geom = camera.validate_fisheye(cal, 1, hw, "rgb_k")
        Kopt = geom["optimization_K"]
        self.assertEqual(Kopt.dtype, np.float64)
        mx, my, good = camera.rectification_maps(None, geom, 0)
        self.assertEqual(mx.shape, (6, 8))
        self.assertEqual(my.shape, (6, 8))
        self.assertEqual(mx.dtype, np.float32)
        self.assertTrue(good.all())
        np.testing.assert_allclose([mx[3, 4], my[3, 4]], [448 - 180 * angle, 256], atol=5e-5)

        # Zero FISHEYE624 coefficients give an equidistant native projection.
        native_angle = np.deg2rad([0., 70., 86.])
        uv = np.broadcast_to([448., 256.], (1, 2, 21, 2)).copy().astype(np.float32)
        uv[:, :, :3, 0] += 180 * native_angle
        base = raw_fixture(1)
        result = dict(
            joints_camera=base["joints"], vertices_camera=np.zeros((1, 2, 778, 3), np.float32),
            mano_rotation_matrices=base["rotation"], mano_shape=base["beta"], direct_uv_px=uv,
            geometry_camera_K=geom["native_K"], geometry_camera_distortion=geom["distortion"],
            geometry_camera_max_angle=geom["max_angle"],
        )
        arrays = dict(image_pixel_valid=np.ones((1, *hw), bool))
        mapped = camera.remap_prediction(None, result, arrays, geom, Kopt)
        expected_angle = native_angle[:2] + angle
        rays = mapped["direct_ray_opt"][0, 0, :3]
        np.testing.assert_allclose(rays[:2], np.stack(
            (np.sin(expected_angle), np.zeros(2), np.cos(expected_angle)), axis=-1,
        ), atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(mapped["direct_ray_opt"][mapped["direct_ray_opt_valid"]],
                                                     axis=-1), 1, atol=1e-6)
        np.testing.assert_array_equal(mapped["direct_ray_opt_valid"][0, 0, :3], [True, True, False])
        np.testing.assert_array_equal(mapped["direct_ray_valid"][0, 0, :3], [True, False, False])
        self.assertLess(rays[1, 2], 0)
        self.assertTrue(np.isnan(mapped["direct_uv_canvas"][0, 0, 1]).all())
        self.assertTrue(np.isnan(rays[2]).all())

    def test_fisheye_and_depth_overlap_stride_fusion(self):
        n, hw = 12, (24, 32)
        rgb = np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None], (n, *hw, 3))
        options = dict(frame_ids=100 + np.arange(n), timestamps_s=np.arange(n) / 30,
                       expected_sha256="test", stride=4)
        cal = fisheye_calibration(hw, opt_hw=(12, 16))
        engine = Mock()
        base = raw_fixture()
        keep = base["valid"].copy()
        keep[:, 1] = False

        def predict_prepared(arrays, **_):
            logits = np.zeros((8, 2, 21, 4))
            logits[..., 0] = 30
            return dict(start=arrays["start"], display_keep=keep, presence_output_valid=keep,
                        presence_score=np.broadcast_to([.9, .2], (8, 2)), heatmap_logits=logits), dict(
                            checkpoint_sha256="test",
                        )

        def remap(_, result, arrays, geom, Kopt):
            start = result["start"]
            axis = np.deg2rad(95 + start)
            ray = np.array([np.sin(axis), 0., np.cos(axis)])
            return dict(
                rotation=base["rotation"], beta=base["beta"], wrist=base["wrist"] + [start / 100, 0, 0],
                joints=base["joints"] + [start / 100, 0, 0], raster_affine=base["raster_affine"],
                direct_uv_canvas=np.full((8, 2, 21, 2), np.nan),
                direct_ray_opt=np.broadcast_to(ray, (8, 2, 21, 3)),
                direct_ray_opt_valid=np.ones((8, 2, 21), bool),
                local_focal_px=np.full((8, 2), 300. + start),
            )

        engine.predict_prepared.side_effect = predict_prepared
        with (patch("mirohand.preprocessing.prepare_clip",
                    side_effect=lambda bundle, frames, **kw: (dict(start=int(frames[0, 0, 0, 0])), {})) as prepare,
              patch.object(camera, "remap_prediction", side_effect=remap) as map_prediction,
              patch.object(camera, "geometry_status",
                           return_value=(~keep, np.zeros_like(keep), np.zeros_like(keep))) as status):
            raw, conf, receipts = predict_sequence(engine, rgb, None, calibration=cal, **options)
        self.assertEqual([int(call.args[1][0, 0, 0, 0]) for call in prepare.call_args_list], [0, 4])
        self.assertEqual([call.kwargs["camera_model"] for call in prepare.call_args_list], ["fisheye624"] * 2)
        self.assertEqual(engine.predict_prepared.call_count, 2)
        engine.predict_clip.assert_not_called()
        self.assertEqual(map_prediction.call_count, 2)
        self.assertEqual(status.call_count, 2)
        self.assertEqual(len(receipts), 2)
        np.testing.assert_array_equal(raw["image_hw"], [12, 16])
        np.testing.assert_array_equal(raw["frame_ids"], options["frame_ids"])
        np.testing.assert_array_equal(raw["valid"], np.broadcast_to([True, False], (n, 2)))
        for key in ("rotation", "beta", "wrist", "joints"):
            self.assertTrue(np.isfinite(raw[key][:, 1]).all(), key)
        np.testing.assert_allclose(conf, 1, atol=1e-6)
        blend = W8[0] / (W8[4] + W8[0])
        np.testing.assert_allclose(raw["wrist"][4, :, 0], .04 * blend, atol=1e-8)
        angles = np.deg2rad([95, 99])
        mean_ray = np.array([np.sin(angles), np.zeros(2), np.cos(angles)]) @ [1 - blend, blend]
        np.testing.assert_allclose(raw["direct_ray_opt"][4, 0, 9], mean_ray / np.linalg.norm(mean_ray), atol=1e-7)
        self.assertTrue(raw["direct_ray_opt_valid"].all())
        self.assertFalse(raw["direct_ray_valid"].any())
        np.testing.assert_allclose(raw["local_focal_px"][4], 300 + 4 * blend, atol=3e-5)

        depth_engine = FakeEngine()
        depth_engine.predict_clip = Mock(wraps=depth_engine.predict_clip)
        depth = np.broadcast_to((.4 + .01 * np.arange(n, dtype=np.float32))[:, None, None], (n, *hw))
        depth_raw, _, receipts = predict_sequence(depth_engine, rgb, K0, mode="rgb_k_depth",
                                                      depth_m=depth, **options)
        self.assertEqual(str(depth_raw["mode"]), "rgb_k_depth")
        self.assertEqual(len(receipts), 2)
        self.assertEqual(depth_engine.lengths, [8, 8])
        for start, call in zip((0, 4), depth_engine.predict_clip.call_args_list):
            self.assertEqual(call.kwargs["mode"], "rgb_k_depth")
            np.testing.assert_array_equal(call.kwargs["depth_m"], depth[start:start + 8])

    def test_overlap_presence_output_valid_and_checkpoint_consistency(self):
        class VerifiedEngine(MockEngine):
            def predict_clip(self, rgb, **options):
                result, receipt = super().predict_clip(rgb, **options)
                if not self.bad_keep:
                    result["display_keep"] = np.ones_like(result["display_keep"])
                result["presence_output_valid"] = np.ones_like(result["display_keep"])
                if self.swap_checkpoint and len(self.calls) > 1:
                    receipt["checkpoint_sha256"] = "different"
                return result, receipt

        rgb = np.zeros((12, 4, 8, 3), dtype=np.uint8)
        engine = VerifiedEngine(self.fk)
        options = dict(frame_ids=np.arange(12), timestamps_s=np.arange(12) / 30, stride=4)
        engine.bad_keep, engine.swap_checkpoint = True, False
        with self.assertRaises(AssertionError):
            predict_sequence(engine, rgb, K0, **options)
        engine.calls.clear()
        engine.bad_keep, engine.swap_checkpoint = False, True
        with self.assertRaisesRegex(ValueError, "Checkpoint changed within sequence"):
            predict_sequence(engine, rgb, K0, **options)

    def test_distortion_forwarding_for_both_strides(self):
        class DistortionEngine(MockEngine):
            def predict_clip(self, rgb, *, distortion, **options):
                np.testing.assert_array_equal(distortion, coefficients)
                result, receipt = super().predict_clip(rgb, **options)
                result["presence_output_valid"] = result["display_keep"]
                return result, receipt

        coefficients = np.array([.3, .1, 0., 0., 0.])
        pattern = np.arange(12, dtype=np.uint8)[:, None] + np.arange(32, dtype=np.uint8)[None]
        rgb = np.broadcast_to(pattern[:, None, :, None], (12, 24, 32, 3))
        K = np.array([[22., 0., 15.5], [0., 22., 11.5], [0., 0., 1.]])
        for stride, starts in ((4, [0, 4]), (8, [0, 8])):
            with self.subTest(stride=stride):
                engine = DistortionEngine(self.fk)
                raw, _, _ = predict_sequence(
                    engine, rgb, K, frame_ids=np.arange(12), timestamps_s=np.arange(12) / 30,
                    stride=stride, distortion=coefficients,
                )
                self.assertEqual([call[0] for call in engine.calls], [rgb[i, 0, 0, 0] for i in starts])
                np.testing.assert_array_equal(raw["K"], np.broadcast_to(K, (12, 3, 3)))
                np.testing.assert_array_equal(raw["image_hw"], rgb.shape[1:3])

    def test_load_video_pinhole_distortion(self):
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 30.
        capture.read.side_effect = [(True, np.zeros((4, 8, 3), np.uint8)), (False, None)]
        calibration = dict(image_model="pinhole", image_size_hw=[4, 8], K=K0,
                           timestamps_s=[1.25], frame_ids=[72], distortion=[.2, 0, 0, 0])
        with patch("cv2.VideoCapture", return_value=capture):
            data = load_video("video.mp4", calibration)
        np.testing.assert_array_equal(data["distortion"], calibration["distortion"])
        self.assertEqual(data["distortion"].dtype, np.float64)
        np.testing.assert_array_equal(data["frame_ids"], [72])
        np.testing.assert_array_equal(data["timestamps_s"], [1.25])
        capture.release.assert_called_once()

    def test_hinge_recovery_and_low_confidence(self):
        state = make_state()
        j = joints(self.fk, state)
        i = 1
        pivot, child = INV[i], INV[i] + 1
        normal = np.cross(j[:, :, 5] - j[:, :, 0], j[:, :, 17] - j[:, :, 0])
        axis = np.cross(normal, j[:, :, child] - j[:, :, pivot])
        axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
        parent_global = state["rotation"][:, :, 0]
        axis_local = (parent_global.swapaxes(-1, -2) @ axis[..., None])[..., 0]
        dR = Rotation.from_rotvec(np.deg2rad(12.) * axis_local.reshape(-1, 3)).as_matrix().reshape(*axis.shape[:-1], 3, 3)
        target_R = state["rotation"].copy()
        target_R[:, :, i] = dR @ target_R[:, :, i]
        K = K_CLOSE
        target_joints = joints(self.fk, dict(state, rotation=target_R))
        uv = project_pts(target_joints, K)
        conf = np.full(uv.shape[:-1], .95)
        default, default_stat = module_guarded_hinge_finger_polish(
            state, state["rotation"], uv, conf, K, HW, self.fk,
        )
        self.assertGreater(default_stat["mean_alpha"], 0.0)
        self.assertLessEqual(angle_deg(default["rotation"][:, :, i], state["rotation"][:, :, i]).max(),
                             np.rad2deg(.14) + 1e-8)
        out, stat = module_guarded_hinge_finger_polish(
            state, state["rotation"], uv, conf, K, HW, self.fk,
            # Use multiple bounded steps and a weaker anchor for full recovery.
            n_iters=4, base_prior_sigma_rad=.8,
        )
        self.assertGreater(stat["mean_alpha"], 0.0)
        recovered_joints = joints(self.fk, out)
        reprojection_before = np.linalg.norm(project_pts(j, K) - uv)
        reprojection_after = np.linalg.norm(project_pts(recovered_joints, K) - uv)
        self.assertLess(reprojection_after, 0.1 * reprojection_before)
        index_tip = TIP_IDX[1]
        tip_before = np.linalg.norm(j[:, :, index_tip] - target_joints[:, :, index_tip], axis=-1)
        tip_after = np.linalg.norm(recovered_joints[:, :, index_tip] - target_joints[:, :, index_tip], axis=-1)
        self.assertLess(tip_after.sum(), 0.1 * tip_before.sum())
        self.assertLess(tip_after.max(), 0.0015)
        # Monocular reprojection can distribute index flexion across multiple joints.
        self.assertLess(angle_deg(out["rotation"][:, :, i], target_R[:, :, i]).max(), 2.5)
        correction = out["rotation"][:, :, i] @ state["rotation"][:, :, i].swapaxes(-1, -2)
        rotvec = Rotation.from_matrix(correction.reshape(-1, 3, 3)).as_rotvec().reshape(axis_local.shape)
        np.testing.assert_allclose(np.cross(rotvec, axis_local), 0.0, atol=1e-14)
        np.testing.assert_array_equal(out["rotation"][:, :, 0], state["rotation"][:, :, 0])
        np.testing.assert_array_equal(out["wrist"], state["wrist"])
        low, stat = module_guarded_hinge_finger_polish(
            state, state["rotation"], uv, np.full_like(conf, .75), K, HW, self.fk,
        )
        self.assertEqual(stat["mean_alpha"], 0)
        self.assertEqual(low["rotation"].tobytes(), state["rotation"].tobytes())
        self.assertEqual(low["wrist"].tobytes(), state["wrist"].tobytes())

    def test_banded_and_gap_rescue(self):
        ts = np.arange(8) / 30
        x = np.arange(8.)[:, None] * [1, -2] + [3, 7]
        np.testing.assert_allclose(smooth_banded_1d(x, ts, 1.6, .1), x, atol=1e-13)
        jitter = x + ((-1.) ** np.arange(8))[:, None]
        self.assertLess(np.linalg.norm(smooth_banded_1d(jitter, ts, 1.6, .1) - x), np.linalg.norm(jitter - x))
        state = make_state()
        state["valid"][3:5] = False
        out = module_gap_rescue(state, K0, HW, self.fk)
        self.assertTrue(out["valid"].all())
        out_of_view = dict(state, wrist=state["wrist"].copy())
        out_of_view["wrist"][:, 0, 0] = .5
        out = module_gap_rescue(out_of_view, K0, HW, self.fk)
        self.assertFalse(out["valid"][3:5, 0].any())
        self.assertTrue(out["valid"][3:5, 1].all())
        state["frame_ids"][4:] += 10
        out = module_gap_rescue(state, K0, HW, self.fk)
        self.assertFalse(out["valid"][3:5].any())
        self.assertEqual([(s, k.tolist()) for s, k in iter_segments(
            state["valid"], state["frame_ids"], state["timestamps_s"])],
            [(0, [0, 1, 2]), (0, [5, 6, 7]), (1, [0, 1, 2]), (1, [5, 6, 7])])

    def test_beta_unification_and_bilateral_shrink(self):
        state = make_state(9)
        state["beta"][:, 0] = .1
        state["beta"][:, 1] = .3
        state["beta"][-1, 0] = 25
        state["valid"][-1, 0] = False
        out = module_beta_unify(state, np.full((9, 2, 21), .95))
        np.testing.assert_allclose(out["beta"][:-1, 0], .125)
        np.testing.assert_allclose(out["beta"][:, 1], .275)
        np.testing.assert_array_equal(out["beta"][-1, 0], state["beta"][-1, 0])
        state["valid"][2:, 0] = False
        out = module_beta_unify(state, np.full((9, 2, 21), .95))
        np.testing.assert_array_equal(out["beta"][:, 0], state["beta"][:, 0])
        np.testing.assert_allclose(out["beta"][:, 1], .3)

    def test_temporal_global_rotations_and_confidence_weights(self):
        n = 9
        state = make_state(n)
        state["valid"][4, 0] = False
        state["valid"][:, 1] = False
        state["valid"][2:4, 1] = True
        phase = (-1.) ** np.arange(n)
        state["rotation"][:, 0, 0] = Rotation.from_euler("z", 25 * phase[:, None], degrees=True).as_matrix()
        state["rotation"][:, 0, 1] = Rotation.from_euler("y", 50 + 15 * phase[:, None], degrees=True).as_matrix()
        state["wrist"][:, 0] += phase[:, None] * [.025, -.010, .028]
        conf = np.full((n, 2, 21), .60)
        conf[::2] = .95
        out = module_temporal_min_jerk(state, conf, K0, HW, self.fk, vel_ref_m_s=1e9)
        for k in (slice(0, 4), slice(5, 9)):
            ts = state["timestamps_s"][k]
            weights = np.where(conf[k, 0, 0] == .95, 1.30, .35)
            G = global_fk_rots(state["rotation"][k, 0])
            expected_G = proj_so3(smooth_banded_1d(G, ts, 1.2, .12, weights))
            np.testing.assert_allclose(global_fk_rots(out["rotation"][k, 0]), expected_G, atol=1e-14)
            for cols, lam in ((slice(0, 2), 1.6), (slice(2, 3), 2.8)):
                expected = smooth_banded_1d(state["wrist"][k, 0, cols], ts, lam, .10 * lam, weights)
                np.testing.assert_allclose(out["wrist"][k, 0, cols], expected, atol=1e-14)
        for key in ("rotation", "wrist"):
            np.testing.assert_array_equal(out[key][:, 1], state[key][:, 1])
            np.testing.assert_array_equal(out[key][4, 0], state[key][4, 0])

    def test_pipeline_both_hinge_flags(self):
        state, _, uv, _ = self.rigid_fixture(dtype=np.float32)
        raw = dict(state, K=np.broadcast_to(K_CLOSE, (len(uv), 3, 3)), image_hw=HW,
                   direct_uv_canvas=uv.astype(np.float32),
                   raster_affine=np.broadcast_to(np.eye(3), (len(uv), 3, 3)))
        before = {key: val.tobytes() for key, val in raw.items()}
        for enable_hinge in (False, True):
            with self.subTest(enable_hinge=enable_hinge):
                out, report = refine_sequence(raw, np.full(uv.shape[:-1], .95), self.fk,
                                              config=dict(enable_hinge=enable_hinge), alt_tips=True)
                self.assertEqual("hinge_polish" in report, enable_hinge)
                self.assertTrue(out["valid"].all())
                self.assertTrue(np.isfinite(out["joints_camera_m"]).all())
                np.testing.assert_array_equal(out["joints_camera_m"], joints(self.fk, out, alt=True))
                for key in ("gap_rescue_s", "beta_unify_s", "rigid_align_s", "temporal_smooth_s", "final_fk_s"):
                    self.assertGreater(report[key], 0)
                    self.assertLessEqual(report[key], report["total_s"])
                self.assertEqual(report["hinge_polish_s"] > 0, enable_hinge)
                self.assertEqual(before, {key: val.tobytes() for key, val in raw.items()})

        config = dict(enable_gap_rescue=False, enable_beta_unify=False, enable_hinge=True,
                      rigid_align=dict(n_iters=0), hinge_polish=dict(n_iters=0),
                      temporal_smooth=dict(lam_rot=0, lam_xy=0, lam_z=0))
        out, report = refine_sequence(raw, np.full(uv.shape[:-1], .95), self.fk, config=config)
        for key in ("rotation", "wrist", "beta", "valid"):
            self.assertEqual(out[key].tobytes(), raw[key].tobytes())
        for key in ("gap_rescue_s", "beta_unify_s", "rescued_slots"):
            self.assertEqual(report[key], 0)

    def api_fixture(self):
        state, _, uv, _ = self.rigid_fixture(dtype=np.float32)
        raw = dict(state, K=np.tile(K_CLOSE, (len(uv), 1, 1)), image_hw=HW.copy(),
                   joints=joints(self.fk, state), score=np.ones(uv.shape[:2], dtype=np.float32),
                   direct_uv_canvas=uv.astype(np.float32), raster_affine=np.tile(np.eye(3), (len(uv), 1, 1)))
        return raw, np.full(uv.shape[:-1], .95, dtype=np.float32)

    def test_api_contract_and_snapshots(self):
        raw, conf = self.api_fixture()
        raw["valid"][0, 0] = False
        raw["direct_uv_canvas"][0, 0] = np.nan
        pixel_uv = source_uv_from_raw(raw)
        self.assertFalse(np.isfinite(pixel_uv[0, 0]).any())
        np.testing.assert_array_equal(pixel_uv[raw["valid"]], raw["direct_uv_canvas"][raw["valid"]])
        authoritative_joints = np.zeros_like(raw["joints"])
        vertices = np.zeros((*raw["valid"].shape, 778, 3), dtype=np.float32)
        model = Mock()
        snapshots = []
        config = dict(enable_beta_unify=False)
        with (patch.object(api.kinematics, "make_layer", return_value=model) as make_layer,
              patch.object(api.kinematics, "MiniMano", return_value=self.fk) as fk,
              patch.object(api.kinematics, "geometry", return_value=(authoritative_joints, vertices)) as geometry):
            state, report = optimize(raw, conf, mano_dir="mano", config=config,
                                     snapshot=lambda name, _: snapshots.append(name))
        self.assertEqual(snapshots, ["raw", "gap_rescue", "beta_unify", "rigid_align", "final"])
        make_layer.assert_called_once_with("mano", device="cpu")
        fk.assert_called_once_with(model)
        geometry.assert_called_once_with(model, state["rotation"], state["beta"], state["wrist"],
                                         state["valid"], vertices=True)
        self.assertTrue(state["valid"][raw["valid"]].all())
        self.assertIs(state["joints_camera_m"], authoritative_joints)
        self.assertIs(state["vertices_camera_m"], vertices)
        for key in ("K", "image_hw"):
            self.assertIsNot(state[key], raw[key])
            np.testing.assert_array_equal(state[key], raw[key])
        self.assertEqual(str(state["output_frame"]), "optimization_camera")
        self.assertEqual(report.keys(), {"stages"})
        self.assertEqual(report["stages"]["beta_unify_s"], 0.)
        json.dumps(report, allow_nan=False)

    def test_api_rejects_bad_inputs_before_model_load(self):
        raw, conf = self.api_fixture()
        with patch.object(api.kinematics, "make_layer") as make_layer:
            with self.assertRaisesRegex(ValueError, "Depth must be floating point"):
                optimize(raw, conf, mano_dir="mano", mode="rgb_k_depth",
                         depth_m=np.ones((len(conf), 1, 1), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "Sensor depth is only accepted"):
                optimize(raw, conf, mano_dir="mano", mode="rgb_k",
                         depth_m=np.ones((len(conf), *HW), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                optimize(dict(raw, timestamps_s=np.zeros(len(conf))), conf, mano_dir="mano")
            with self.assertRaisesRegex(ValueError, "Unmapped native-sensor field.*native_root"):
                optimize(dict(raw, native_root=raw["wrist"]), conf, mano_dir="mano")
            raw["valid"][0, 0] = False
            raw["joints"][0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, "finite-canonical seeding"):
                optimize(raw, conf, mano_dir="mano")
        make_layer.assert_not_called()

    def test_predict_and_optimize_forwards_options(self):
        raw, conf = self.api_fixture()
        rgb = np.zeros((len(conf), 4, 8, 3), np.uint8)
        coefficients = np.zeros(5)
        config = dict(enable_smooth=False)
        engine = Mock()
        options = dict(stride=4, distortion=coefficients, mode="rgb", threshold=.7, depth_m=None,
                       calibration=None, expected_sha256="test", timestamps_s=raw["timestamps_s"],
                       frame_ids=raw["frame_ids"])
        with (patch("postprocessing.inference.predict_sequence", return_value=(raw, conf, ["receipt"])) as predict,
              patch("postprocessing.inference.optimize", return_value=(raw, dict(stages={}))) as refine):
            _, report = predict_and_optimize(
                engine, rgb, K0, mano_dir="mano", config=config, **options,
            )
        self.assertEqual(predict.call_args.kwargs.keys(), options.keys())
        for key, value in options.items():
            self.assertIs(predict.call_args.kwargs[key], value)
        self.assertIs(refine.call_args.kwargs["config"], config)
        self.assertEqual(len(refine.call_args.args), 2)
        self.assertEqual(refine.call_args.kwargs["mode"], "rgb")
        self.assertEqual(report["base_receipts"], ["receipt"])
        timing = dict(timestamps_s=raw["timestamps_s"], frame_ids=raw["frame_ids"])
        calibration = fisheye_calibration(rgb.shape[1:3])
        depth = np.full(rgb.shape[:3], .5, np.float32)
        depth_confidence = np.full_like(depth, .9)
        with (patch("postprocessing.inference.predict_sequence", return_value=(raw, conf, [])) as predict,
              patch("postprocessing.inference.optimize", return_value=(raw, dict(stages={}))) as refine):
            _, report = predict_and_optimize(
                engine, rgb, None, mano_dir="mano", calibration=calibration, **timing,
            )
            self.assertIsNone(predict.call_args.args[2])
            self.assertIs(predict.call_args.kwargs["calibration"], calibration)
            self.assertEqual(report["stages"], {})
            predict_and_optimize(
                engine, rgb, K0, mano_dir="mano", mode="rgb_k_depth", depth_m=depth,
                depth_confidence=depth_confidence, **timing,
            )
            self.assertNotIn("depth_confidence", predict.call_args.kwargs)
            self.assertIs(refine.call_args.kwargs["depth_confidence"], depth_confidence)
            self.assertIs(refine.call_args.kwargs["depth_m"], depth)

    def test_cli_validates_stride(self):
        args = ["postprocessing", "cached", "--input", "raw.npz", "--output", "refined", "--mano-root", "mano"]
        cases = (
            (["--stride", "0"], "--stride must be between 1 and 8"),
            (["--stride", "9"], "--stride must be between 1 and 8"),
            (["--stride", "4"], "--stride values other than 8 require infer"),
        )
        for options, message in cases:
            with self.subTest(options=options), patch.object(sys, "argv", args + options), redirect_stderr(StringIO()) as stderr:
                with self.assertRaises(SystemExit) as error:
                    main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn(message, stderr.getvalue())

    def test_cli_infer_forwards_depth_and_native_fisheye(self):
        raw = raw_fixture(1)
        conf = np.ones((1, 2, 21), np.float32)
        rgb = np.zeros((1, 64, 64, 3), np.uint8)
        depth = np.full(rgb.shape[:3], .5, np.float32)
        data = dict(rgb=rgb, K=raw["K"], frame_ids=raw["frame_ids"], timestamps_s=raw["timestamps_s"])
        calibration = fisheye_calibration(rgb.shape[1:3])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cal_path = root / "camera.json"
            cal_path.write_text(json.dumps(calibration))
            common = ["infer", "--input", "raw.npz", "--mano-root", "mano", "--bundle", tmp,
                      "--checkpoint", "weights", "--expected-sha256", "test",
                      "--stride", "4", "--device", "cpu"]
            cases = (
                ("pinhole", [], data, "rgb_k", None, None),
                ("depth", ["--mode", "rgb_k_depth"], dict(data, depth_m=depth),
                 "rgb_k_depth", depth, None),
                ("fisheye", ["--calibration", str(cal_path)], data, "rgb_k", None, calibration),
            )
            for name, flags, inputs, mode, depth_m, cal in cases:
                with (self.subTest(case=name), patch.object(sys, "path", sys.path.copy()),
                      patch("mirohand.MiroHandInference") as model,
                      patch("postprocessing.__main__.nz", return_value=inputs),
                      patch("postprocessing.__main__.save"),
                      patch("postprocessing.__main__.gc.collect"),
                      patch("postprocessing.inference.predict_sequence", return_value=(raw, conf, [])) as predict,
                      patch("postprocessing.__main__.optimize", return_value=(raw, dict(stages={}))) as refine,
                      redirect_stdout(StringIO())):
                    output = root / name
                    main(common + ["--output", str(output)] + flags)
                    model.assert_called_once()
                    predict.assert_called_once()
                    refine.assert_called_once()
                    self.assertIs(predict.call_args.args[2], None if cal else data["K"])
                    self.assertEqual(predict.call_args.kwargs["calibration"], cal)
                    self.assertEqual(predict.call_args.kwargs["stride"], 4)
                    self.assertEqual(predict.call_args.kwargs["mode"], mode)
                    self.assertIs(predict.call_args.kwargs["depth_m"], depth_m)
                    self.assertEqual(len(refine.call_args.args), 2)
                    self.assertEqual(refine.call_args.kwargs["mode"], mode)
                    self.assertIs(refine.call_args.kwargs["depth_m"], depth_m)
                    report = json.loads((output / "report.json").read_text())
                    self.assertEqual(report["mode"], mode)
                    self.assertEqual(report["stages"], {})

    def test_canvas_affine_broadcast_and_finite_undetected_fk(self):
        n = 10
        rgb = np.zeros((n, 64, 64, 3), dtype=np.uint8)
        K = np.tile(K0, (n, 1, 1))
        ids = np.arange(n)
        ts = ids / 30.
        options = dict(frame_ids=ids, timestamps_s=ts)
        affine = np.array([[2., 0., 7.], [0., 3., 9.], [0., 0., 1.]])

        class LowPresenceEngine(FakeEngine):
            def __init__(self, receipt_affine):
                super().__init__()
                self.receipt_affine = receipt_affine

            def predict_clip(self, clip_rgb, K, **kwargs):
                result, receipt = super().predict_clip(clip_rgb, K, **kwargs)
                result["display_keep"][:, 1] = False
                result["presence_score"][:, 1] = .2
                receipt["preprocessing"]["input_rectified_to_canvas"] = self.receipt_affine.tolist()
                return result, receipt

        for receipt_affine in (affine, affine[None], np.broadcast_to(affine, (8, 3, 3))):
            for stride in (4, 8):
                with self.subTest(stride=stride, shape=receipt_affine.shape):
                    raw, _, _ = predict_sequence(LowPresenceEngine(receipt_affine), rgb, K, stride=stride, **options)
                    np.testing.assert_array_equal(raw["raster_affine"], np.broadcast_to(affine, (n, 3, 3)))
                    self.assertEqual(raw["raster_affine"].dtype, np.float32)
        raw, _, _, _ = predict_sequence_overlap(
            LowPresenceEngine(affine[None]), rgb, K, stride=4, fk=self.fk, alt_tips=True, **options,
        )
        np.testing.assert_array_equal(raw["valid"], np.broadcast_to([True, False], (n, 2)))
        self.assertTrue(np.isfinite(raw["joints"]).all())
        expected = joints(self.fk, dict(raw, valid=np.ones_like(raw["valid"])), alt=True)
        np.testing.assert_allclose(raw["joints"], expected, atol=7e-8)

    def test_cli_infer_pinhole_calibration_and_report(self):
        raw = dict(raw_fixture(1), source=np.array("test"))
        rgb = np.zeros((1, 64, 64, 3), dtype=np.uint8)
        conf = np.ones((1, 2, 21), dtype=np.float32)
        coefficients = [.2, 0., 0., 0., 0.]
        npz_distortion = np.array([.1, 0., 0., 0., 0.], dtype=np.float32)
        receipt = dict(checkpoint_sha256="test")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, calibration = root / "input.npz", root / "calibration.json"
            np.savez(source, rgb=rgb, K=raw["K"], distortion=npz_distortion,
                     frame_ids=raw["frame_ids"], timestamps_s=raw["timestamps_s"])
            calibration.write_text(json.dumps(dict(image_model="pinhole", image_size_hw=[64, 64],
                                                  K=raw["K"][0].tolist(), distortion=coefficients)))
            for use_calibration in (False, True):
                with self.subTest(use_calibration=use_calibration):
                    output = root / f"output_{use_calibration}"
                    args = ["infer", "--input", str(source), "--output", str(output),
                            "--mano-root", "mano", "--bundle", "bundle", "--checkpoint", "weights",
                            "--expected-sha256", "test", "--stride", "4", "--device", "cpu"]
                    if use_calibration:
                        args += ["--calibration", str(calibration)]
                    stages = dict(total_s=0.01)
                    refinement_report = dict(stages=stages)
                    with (patch.object(sys, "path", sys.path.copy()), patch("mirohand.MiroHandInference"),
                          patch("postprocessing.inference.predict_sequence",
                                return_value=(raw, conf, [receipt])) as predict,
                          patch("postprocessing.__main__.optimize", return_value=(raw, refinement_report)) as refine,
                          patch("torch.cuda.is_available", return_value=False),
                          patch("torch.cuda.empty_cache") as empty_cache, redirect_stdout(StringIO())):
                        main(args)
                    expected = np.asarray(coefficients) if use_calibration else npz_distortion
                    distortion = predict.call_args.kwargs["distortion"]
                    np.testing.assert_array_equal(distortion, expected)
                    self.assertEqual(distortion.dtype, expected.dtype)
                    self.assertIsNone(predict.call_args.kwargs["calibration"])
                    self.assertEqual(predict.call_args.kwargs["stride"], 4)
                    self.assertEqual(len(refine.call_args.args), 2)
                    empty_cache.assert_not_called()
                    self.assertTrue((output / "optimized.npz").is_file())
                    report = json.loads((output / "report.json").read_text())
                    self.assertEqual(report, dict(stages=stages, mode="rgb_k", stride=4,
                                                  base_receipts=[receipt], checkpoint_sha256="test",
                                                  frames=1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
