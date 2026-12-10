"""MiroHand hand reconstruction model with a pretrained Wan video encoder."""
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from ..geometry.mano_mean import mano_pkl_mean
from ..geometry.rotations import COLUMNS_6D, matrix_to_rotation_6d, rotation_6d_to_matrix
from .decoder import TemporalUpdate
from .mano import ManoCameraLayer
from .attention import RayDepthEncoder, RaySpatialBlock
from .camera import RayFourier, RayTokenEncoder, camera_metadata, place_middle_mcp, select_camera
from .localization import HeatmapOffsetHead
from .ray_geometry import decode_virtual

from .depth_guard import guard_mcp_range
from .encoder import AceWanEncoder
from .mixed_rays import fixed_ray_field


class MiroHandModel(nn.Module):
    architecture_version = 'mirohand_1_0_wan22_t8'
    queries_per_hand = 23

    def __init__(self, backbone, *, mano_root, dim=512, layers=3, heads=8):
        super().__init__()
        self.encoder = AceWanEncoder(backbone, output_dim=dim)
        self.config = SimpleNamespace(decoder_dim=dim)
        self.with_depth = True
        self.pyramid_scales = (1,2,4)
        self.canonical_focal_px = 1000.
        self.preset_camera = dict(preset_focal_factor=1.,preset_center_fraction=[.5,.5])
        self.hand_queries = nn.Parameter(torch.randn(2,dim)*.02)
        self.side_embedding = nn.Parameter(torch.randn(2,dim)*.02)
        self.joint_queries = nn.Parameter(torch.randn(2,21,dim)*.02)
        self.presence_queries = nn.Parameter(torch.randn(2,1,dim)*.02)
        self.position = nn.Sequential(nn.Linear(2,dim),nn.GELU(),nn.Linear(dim,dim))
        self.ray_position = nn.Sequential(RayFourier(6),nn.Linear(39,dim))
        self.camera_encoder = RayTokenEncoder(dim,6)
        self.depth_encoder = RayDepthEncoder(dim)
        self.scale_embedding = nn.Parameter(torch.zeros(3,dim))
        self.spatial = nn.ModuleList(RaySpatialBlock(dim, heads) for _ in range(layers))
        self.temporal = nn.ModuleList(TemporalUpdate(dim,heads,True,False,
            position_mode='relative_bias',attention_mode='bidirectional') for _ in range(layers))
        self.localizer = HeatmapOffsetHead(dim, fp32_logits=True)
        self.rotation_head = nn.Linear(dim,96)
        nn.init.zeros_(self.rotation_head.weight)
        with torch.no_grad():
            self.rotation_head.bias.copy_(torch.tensor([1.,0,0,0,1,0]).repeat(16))
        self.shape_head = nn.Linear(dim,10)
        nn.init.zeros_(self.shape_head.weight);nn.init.zeros_(self.shape_head.bias)
        self.shape_score = nn.Linear(dim,1)
        nn.init.zeros_(self.shape_score.weight);nn.init.zeros_(self.shape_score.bias)
        self.presence_head = nn.Linear(dim,1)
        self.log_distance_head = nn.Linear(dim,1)
        nn.init.zeros_(self.log_distance_head.weight)
        nn.init.constant_(self.log_distance_head.bias,math.log(.6))
        mean,self.mano_hashes = mano_pkl_mean(mano_root)
        self.register_buffer('mean_local',torch.tensor(mean,dtype=torch.float32))
        self.mano_layer = ManoCameraLayer(mano_root,fix_left_shapedirs=True).requires_grad_(False)

    def get_extra_state(self):
        return dict(architecture=self.architecture_version,rotation_6d_convention=COLUMNS_6D,
            anchor=9,root_frame='virtual_ray',local_frame='official_mean_right_delta',
            mano_hashes=self.mano_hashes,activation_checkpointing=False,camera_head=False,
            presence='wearer_hand_in_valid_viewport',temporal='bidirectional_t8_relative_bias')

    def set_extra_state(self,state):
        if state!=self.get_extra_state():
            raise ValueError('Model architecture metadata mismatch')

    def _fuse_fixed(self, batch, features, field, condition):
        b, t, _, h, w = batch["rgb"].shape
        n, dim = b*t, self.config.decoder_dim
        gh, gw = features.grid_hw
        frame = batch["frame_valid"].bool()
        raw = features.tokens.float()
        pixels = batch.get("image_pixel_valid", torch.ones((b, t, h, w), device=raw.device, dtype=torch.bool))
        support = F.adaptive_avg_pool2d(pixels.reshape(n, 1, h, w).float(), (gh, gw))
        support *= frame.reshape(n, 1, 1, 1)
        raw_grid = raw.transpose(1, 2).reshape(n, dim, gh, gw)
        rgb_levels, masks = [], []
        for level, scale in enumerate(self.pyramid_scales):
            size = (max(1, math.ceil(gh/scale)), max(1, math.ceil(gw/scale)))
            mass = F.adaptive_avg_pool2d(support, size)
            pooled = F.adaptive_avg_pool2d(raw_grid*support, size)/mass.clamp_min(1e-6)
            uv, geometry, valid_ray = field.grid_features(size)
            coordinates = (uv+.5)/raw.new_tensor((w, h))
            ray_position = self.ray_position(geometry[..., :3])
            active = valid_ray & condition.reshape(n, 1)
            valid = mass.flatten(1) > 0
            tokens = (pooled.flatten(2).transpose(1, 2)+self.position(coordinates)+self.scale_embedding[level]
                      +torch.where(active[..., None], ray_position, 0))
            rgb_levels.append(torch.where(valid[..., None], tokens, 0))
            masks.append(valid)
        rgb, rgb_valid = torch.cat(rgb_levels, 1), torch.cat(masks, 1)
        uv, geometry, camera_valid = field.grid_features(((gh+1)//2, (gw+1)//2))
        camera_valid &= condition.reshape(n, 1)
        camera_tokens = self.camera_encoder(geometry)+self.position((uv+.5)/raw.new_tensor((w, h)))
        camera_tokens = torch.where(camera_valid[..., None], camera_tokens, 0)
        depth_tokens = raw.new_zeros((n, gh*gw, dim))
        depth_valid = torch.zeros((n, gh*gw), device=raw.device, dtype=torch.bool)
        depth_active = torch.zeros_like(frame)
        if self.with_depth:
            depth_active = batch.get("depth_input_available", torch.zeros_like(frame)).bool() & frame
            if bool(depth_active.any()):
                if any(key not in batch for key in ("depth_m", "depth_pixel_valid", "depth_kind")):
                    raise ValueError("Depth needs aligned values, explicit validity and Z/range kind")
                kind = torch.where(depth_active, batch["depth_kind"], 0).reshape(n)
                valid = (batch["depth_pixel_valid"].reshape(n, h, w).bool()
                         & pixels.reshape(n, h, w).bool() & depth_active.reshape(n, 1, 1))
                depth_tokens, depth_valid, _ = self.depth_encoder(
                    field, batch["depth_m"].reshape(n, h, w).float(), valid, kind, (gh, gw))
                fine_uv, _, _ = field.grid_features((gh, gw))
                depth_tokens = torch.where(depth_valid[..., None], depth_tokens+self.position((fine_uv+.5)/raw.new_tensor((w, h))), 0)
                depth_active &= depth_valid.any(1).reshape(b, t)
        seeds = torch.cat(((self.hand_queries+self.side_embedding)[:, None],
                           self.joint_queries+self.side_embedding[:, None],
                           self.presence_queries+self.side_embedding[:, None]), 1)
        hand = seeds.reshape(1, 2*self.queries_per_hand, dim).expand(n, -1, -1)
        for spatial, temporal in zip(self.spatial, self.temporal):
            hand, rgb, camera_tokens, depth_tokens = spatial(
                hand, rgb, camera_tokens, camera_valid, depth_tokens, depth_valid, rgb_valid)
            hand, _ = temporal(hand.reshape(b, t, 2*self.queries_per_hand, dim), frame)
            hand = hand.reshape(n, 2*self.queries_per_hand, dim)
        # Localization remains on the finest grid, after attention to all scales.
        return hand.reshape(b, t, 2, self.queries_per_hand, dim), rgb[:, :gh*gw], masks[0], depth_active

    def forward(self,batch):
        b,t,channels,h,w = batch['rgb'].shape
        frame = batch['frame_valid'].bool()
        if channels!=3 or frame.shape!=(b,t) or not frame.any(1).all():
            raise ValueError('Expected full-frame clips with valid frames')
        features = self.encoder(batch['rgb'], frame)
        camera,calibrated,condition = select_camera(batch,self.preset_camera)
        field = fixed_ray_field(camera)
        queries,memory,valid,depth_active = self._fuse_fixed(batch,features,field,condition)
        mano,joint,presence = queries[...,0,:],queries[...,1:22,:],queries[...,22,:]
        loc = self.localizer(joint,memory,valid,features.grid_hw,(h,w))
        uv = loc['uv']
        ell = self.log_distance_head(mano).float().squeeze(-1)+math.log(self.canonical_focal_px/max(h,w))
        presence_logit = self.presence_head(presence).float().squeeze(-1)
        with torch.autocast(device_type=uv.device.type,enabled=False):
            delta = rotation_6d_to_matrix(self.rotation_head(mano.float()).reshape(b,t,2,16,6),convention=COLUMNS_6D)
            geometry = decode_virtual(field,uv[...,9,:].reshape(b*t,2,2),ell.reshape(b*t,2),
                delta[...,0,:,:].reshape(b*t,2,3,3),self.canonical_focal_px)
            anchor, root, mcp_range, mcp_range_valid = guard_mcp_range(
                geometry, camera.model, frame, presence_logit, delta[...,0,:,:])
            local = self.mean_local@delta[...,1:,:,:]
            rotations = torch.cat((root[...,None,:,:],local),-3)
        scores = self.shape_score(mano).float().squeeze(-1).masked_fill(~frame[...,None],-1e9)
        weights = scores.softmax(1)*frame[...,None]
        weights = weights/weights.sum(1,keepdim=True).clamp_min(1e-8)
        shape = self.shape_head((mano*weights[...,None]).sum(1)).float()
        expanded = shape[:,None].expand(-1,t,-1,-1)
        with torch.autocast(device_type=uv.device.type,enabled=False):
            vertices,joints,wrist = place_middle_mcp(self.mano_layer,rotations.float(),expanded,anchor)
        return dict(architecture_version=self.architecture_version,rotation_6d_convention=COLUMNS_6D,
            mano_rotation_matrices=rotations,local_delta_rotation=delta[...,1:,:,:],
            mano_rotations_6d=matrix_to_rotation_6d(rotations,convention=COLUMNS_6D),
            middle_mcp_translation=anchor,wrist_root_translation=wrist,joints_camera=joints,
            mcp_range_m=mcp_range,mcp_range_valid=mcp_range_valid,
            vertices_camera=vertices,mano_shape=expanded,mano_shape_sequence=shape,
            virtual_root_rotation=delta[...,0,:,:],virtual_log_distance=ell,
            direct_uv_px=uv,heatmap_logits=loc['heatmap_logits'],heatmap_offsets=loc['offsets'],
            heatmap_grid_hw=features.grid_hw,presence_logit=presence_logit,
            presence_output_valid=frame[...,None].expand(b,t,2),
            camera_calibration_known=calibrated,camera_condition_available=condition,
            depth_input_available_effective=depth_active,preset_camera=self.preset_camera,
            canonical_focal_px=self.canonical_focal_px,**camera_metadata(camera,b,t))
