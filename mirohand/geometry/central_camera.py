"""Differentiable central cameras in the *input image* pixel coordinate system.

Model IDs: 0=pinhole, 1=Kannala-Brandt4 (zero coefficients = equidistant),
2=Aria Fisheye624. Distortion order: k0..k5,p0,p1,s0,s1,s2,s3.
KB4 uses k0..k3 only. Fisheye624 is restricted to its calibrated front domain.
Equations/ordering: Project Aria Camera Intrinsic Models documentation.
No assumption that different frames or sensors share a world-space optical center.
"""
from dataclasses import dataclass
from functools import wraps
import math

import torch
from torch.nn import functional as F

PINHOLE, KB4, FISHEYE624 = 0, 1, 2


def geometry_precision(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with torch.autocast(device_type=self.K.device.type, enabled=False):
            args = tuple(x.float() if isinstance(x, torch.Tensor) and x.dtype in (torch.float16, torch.bfloat16)
                         else x for x in args)
            return method(self, *args, **kwargs)
    return call


def _expand(value, points, tail=0):
    extra = points.ndim - 2
    return value.reshape(value.shape[0], *([1] * extra), *value.shape[1:])


def pixel_grid(hw, device, dtype=torch.float32):
    h, w = hw
    y, x = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                          torch.arange(w, device=device, dtype=dtype), indexing="ij")
    return torch.stack((x, y), -1)


@dataclass
class CentralCamera:
    """Flat frame batch [N]; points have shape [N,...,2/3], meters / pixels.

    K includes the exact image resize/pad affine (including pixel-center offsets).
    valid_pixels includes padding, circular lens borders and calibration support.
    available is calibration validity, NOT input dropout or GT supervision validity.
    """
    K: torch.Tensor
    model: torch.Tensor
    distortion: torch.Tensor
    max_angle: torch.Tensor
    image_hw: tuple[int, int]
    valid_pixels: torch.Tensor | None = None
    available: torch.Tensor | None = None

    def __post_init__(self):
        n = self.K.shape[0]
        if self.K.shape != (n, 3, 3) or self.model.shape != (n,):
            raise ValueError("camera expects K[N,3,3], model[N]")
        if self.distortion.shape != (n, 12) or self.max_angle.shape != (n,):
            raise ValueError("camera expects distortion[N,12], max_angle[N]")
        if self.available is None:
            self.available = torch.ones(n, device=self.K.device, dtype=torch.bool)
        if self.available.shape != (n,):
            raise ValueError("camera available must be [N]")
        if self.valid_pixels is not None and self.valid_pixels.shape != (n, *self.image_hw):
            raise ValueError("camera valid_pixels must match the input image")
        active = self.available.bool()
        if bool(((self.model < 0) | (self.model > 2)).any()):
            raise ValueError("unknown camera model; never substitute pinhole")
        if bool((active & (~torch.isfinite(self.K).all((-2, -1))
                          | ~torch.isfinite(self.distortion).all(-1))).any()):
            raise ValueError("nonfinite calibration")
        safe_k = torch.where(active[:, None, None], self.K, torch.eye(3, device=self.K.device))
        if bool((active & (torch.linalg.det(safe_k).abs() < 1e-8)).any()):
            raise ValueError("singular calibration")
        if not torch.allclose(safe_k[:, 2], safe_k.new_tensor([0, 0, 1]).expand(n, -1)):
            raise ValueError("K must be affine intrinsics, including resize/pad")
        if bool((active & (~torch.isfinite(self.max_angle) | (self.max_angle <= 0)
                          | (self.max_angle >= math.pi))).any()):
            raise ValueError("max_angle must be calibrated, in (0,pi)")
        if bool((active & (self.model != KB4) & (self.max_angle > math.pi / 2)).any()):
            raise ValueError("pinhole / Aria Fisheye624 do not support a rear hemisphere")
        if bool((active[:, None] & (self.model == KB4)[:, None]
                 & (self.distortion[:, 4:] != 0)).any()):
            raise ValueError("KB4 accepts exactly four radial coefficients")
        if bool((active[:, None] & (self.model == PINHOLE)[:, None]
                 & (self.distortion != 0)).any()):
            raise ValueError("distorted pinhole is not the rectified pinhole model")
        self.K = safe_k
        self.distortion = torch.where(active[:, None], self.distortion, 0)

    def _pixel_valid(self, uv):
        h, w = self.image_hw
        valid = (torch.isfinite(uv).all(-1) & (uv[..., 0] >= 0) & (uv[..., 0] <= w - 1)
                 & (uv[..., 1] >= 0) & (uv[..., 1] <= h - 1))
        if self.valid_pixels is not None:
            grid = 2 * (torch.nan_to_num(uv).reshape(len(self.K), -1, 1, 2) + .5) / uv.new_tensor((w, h)) - 1
            support = F.grid_sample(self.valid_pixels[:, None].to(uv.dtype), grid,
                                    align_corners=False, mode="bilinear").reshape(valid.shape)
            valid = valid & (support >= 1 - 1e-5)
        return valid & _expand(self.available, uv)

    def _radial(self, theta, points):
        coeff = _expand(self.distortion[..., :6], points)
        theta2 = theta.square()
        power = theta2
        scale, derivative = torch.ones_like(theta), torch.ones_like(theta)
        for i in range(6):
            scale = scale + coeff[..., i] * power
            derivative = derivative + (2 * i + 3) * coeff[..., i] * power
            power = power * theta2
        return theta * scale, derivative

    def _tangential(self, xy):
        c = _expand(self.distortion, xy)
        x, y = xy.unbind(-1)
        r2 = x*x + y*y
        p, q, a, b, c2, d = [c[..., i] for i in range(6, 12)]
        dx = p*(3*x*x+y*y) + 2*q*x*y + a*r2 + b*r2*r2
        dy = q*(x*x+3*y*y) + 2*p*x*y + c2*r2 + d*r2*r2
        j00 = 1+6*p*x+2*q*y+2*a*x+4*b*r2*x
        j01 = 2*p*y+2*q*x+2*a*y+4*b*r2*y
        j10 = 2*q*x+2*p*y+2*c2*x+4*d*r2*x
        j11 = 1+6*q*y+2*p*x+2*c2*y+4*d*r2*y
        return xy + torch.stack((dx, dy), -1), (j00, j01, j10, j11)

    @geometry_precision
    def project(self, points, *, require_image_support=True):
        """Project points; feature sampling needs image support, metric errors do not.

        A finite, front-facing prediction outside the image still incurs its full
        reprojection error. Lens-domain and finite/positive-depth checks remain.
        """
        if points.shape[0] != len(self.K) or points.shape[-1] != 3:
            raise ValueError("points must be [N,...,3]")
        finite = torch.isfinite(points).all(-1)
        p = torch.nan_to_num(points, nan=0., posinf=0., neginf=0.)
        xy, z = p[..., :2], p[..., 2]
        radius = torch.linalg.vector_norm(xy, dim=-1)
        theta = torch.atan2(radius, z + 1e-12)
        radial, derivative = self._radial(theta, p)
        # At the forward optical axis the limit is xy/z; avoid a zero derivative.
        factor = torch.where(radius > 1e-7, radial / radius.clamp_min(1e-7),
                             z.clamp_min(1e-7).reciprocal())
        fish_xy, _ = self._tangential(xy * factor[..., None])
        pin_xy = xy / z.clamp_min(1e-7)[..., None]
        is_pin = _expand(self.model == PINHOLE, p)
        normalized = torch.where(is_pin[..., None], pin_xy, fish_xy)
        h = torch.cat((normalized, torch.ones_like(z[..., None])), -1)
        uv = (_expand(self.K, p) @ h[..., None]).squeeze(-1)[..., :2]
        support = (self._pixel_valid(uv) if require_image_support else
                   torch.isfinite(uv).all(-1) & _expand(self.available, uv))
        valid = (finite & (p.norm(dim=-1) > 1e-8)
                 & (theta <= _expand(self.max_angle, p)) & (derivative > 0)
                 & (~is_pin | (z > 1e-8)) & support)
        return uv, valid

    @geometry_precision
    def unproject(self, uv):
        if uv.shape[0] != len(self.K) or uv.shape[-1] != 2:
            raise ValueError("pixels must be [N,...,2]")
        valid = self._pixel_valid(uv)
        clean = torch.nan_to_num(uv, nan=0., posinf=0., neginf=0.)
        h = torch.cat((clean, torch.ones_like(clean[..., :1])), -1)
        normalized = torch.linalg.solve(_expand(self.K, uv), h[..., None]).squeeze(-1)[..., :2]
        xy = normalized
        for _ in range(8):
            distorted, (a, b, c, d) = self._tangential(xy)
            ex, ey = (distorted - normalized).unbind(-1)
            det = a*d-b*c
            safe_det = torch.where(det.abs() > 1e-8, det, torch.ones_like(det))
            delta = torch.stack(((d*ex-b*ey)/safe_det, (a*ey-c*ex)/safe_det), -1)
            xy = xy - delta.clamp(-.5, .5)
        radius = xy.norm(dim=-1)
        theta = radius.clamp(0, math.pi - 1e-4)
        for _ in range(16):
            value, derivative = self._radial(theta, uv)
            delta = (value - radius) / derivative.clamp_min(1e-6)
            theta = (theta - delta.clamp(-.5, .5)).clamp(0, math.pi - 1e-4)
        factor = torch.where(radius > 1e-7, theta.sin() / radius.clamp_min(1e-7),
                             torch.ones_like(radius))
        fish = torch.cat((xy * factor[..., None], theta.cos()[..., None]), -1)
        pin = F.normalize(torch.cat((normalized, torch.ones_like(radius[..., None])), -1), dim=-1)
        is_pin = _expand(self.model == PINHOLE, uv)
        rays = F.normalize(torch.where(is_pin[..., None], pin, fish), dim=-1)
        check_uv, check_valid = self.project(rays)
        valid = valid & check_valid & ((check_uv - clean).norm(dim=-1) < .02)
        return torch.where(valid[..., None], rays, 0), valid

    @geometry_precision
    def ray_map(self):
        grid = pixel_grid(self.image_hw, self.K.device, self.K.dtype)
        rays, valid = self.unproject(grid[None].expand(len(self.K), -1, -1, -1))
        return rays.permute(0, 3, 1, 2), valid

    @geometry_precision
    def grid_features(self, grid_hw):
        """Center direction, per-token horizontal/vertical ray change, validity (10D)."""
        gh, gw = grid_hw
        h, w = self.image_hw
        grid = pixel_grid(grid_hw, self.K.device, self.K.dtype)
        uv = ((grid + .5) * grid.new_tensor((w/gw, h/gh)) - .5).reshape(1, -1, 2)
        uv = uv.expand(len(self.K), -1, -1)
        directions, masks = [], []
        for offset in [(0, 0), (-w/gw/4, 0), (w/gw/4, 0), (0, -h/gh/4), (0, h/gh/4)]:
            ray, mask = self.unproject(uv + uv.new_tensor(offset))
            directions.append(ray); masks.append(mask)
        valid = torch.stack(masks).all(0)
        feature = torch.cat((directions[0], directions[2]-directions[1],
                             directions[4]-directions[3], valid[..., None]), -1)
        return uv, torch.where(valid[..., None], feature, 0), valid

    @geometry_precision
    def ray_variance(self, uv, variance_px):
        # Calibrated finite-difference Jacobian; no fx/fy approximation on fisheye.
        jac, valid = [], self._pixel_valid(uv)
        for offset in [(0.25, 0), (0, 0.25)]:
            plus, vp = self.unproject(uv + uv.new_tensor(offset))
            minus, vm = self.unproject(uv - uv.new_tensor(offset))
            jac.append((plus - minus) / .5); valid = valid & vp & vm
        jac = torch.stack(jac, -1)
        variance = (jac.square() * variance_px[..., None, :]).sum((-1, -2))
        return variance, valid

    @geometry_precision
    def lift_depth(self, depth, pixel_valid, kind):
        """kind[N]: 0=optical-axis Z (positive forward), 1=positive ray range."""
        if depth.shape != (len(self.K), *self.image_hw) or pixel_valid.shape != depth.shape:
            raise ValueError("registered depth and masks must match camera image")
        if kind.shape != (len(self.K),) or bool(((kind < 0) | (kind > 1)).any()):
            raise ValueError("depth kind must explicitly be 0 (Z) or 1 (range)")
        rays, valid = self.ray_map()
        rays = rays.permute(0, 2, 3, 1)
        is_z = kind[:, None, None] == 0
        valid = valid & pixel_valid.bool() & torch.isfinite(depth) & (depth > 0)
        valid = valid & (~is_z | (rays[..., 2] > 1e-4))
        clean = torch.where(valid, depth, 0)
        distance = torch.where(is_z, clean / rays[..., 2].clamp_min(1e-4), clean)
        xyz = torch.where(valid[..., None], distance[..., None] * rays, 0)
        return xyz, valid
