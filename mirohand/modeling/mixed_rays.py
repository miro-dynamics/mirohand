"""Evaluate calibrated fisheye rays at feature and hand locations."""
import torch
from torch.nn import functional as F

from ..geometry.central_camera import CentralCamera, PINHOLE, pixel_grid

from .ray_geometry import RayField, minimum_ray_rotation


class PinholeRayField(RayField):
    def __init__(self,camera):
        self.camera=camera;self.image_hw=camera.image_hw
        self.inverse=torch.linalg.inv(camera.K.float())
        uv=pixel_grid(self.image_hw,camera.K.device)
        homogeneous=torch.cat((uv,torch.ones_like(uv[...,:1])),-1)
        self.rays=F.normalize(torch.einsum('nij,hwj->nihw',self.inverse,homogeneous),dim=1)
        self.valid=camera.available[:,None,None].expand(-1,*self.image_hw)
        if camera.valid_pixels is not None:self.valid=self.valid&camera.valid_pixels

    def _at(self,uv):
        h,w=self.image_hw
        finite=torch.isfinite(uv).all(-1)
        clean=torch.nan_to_num(uv,nan=0.,posinf=float(max(h,w)),neginf=0.)
        homogeneous=torch.cat((clean,torch.ones_like(clean[...,:1])),-1)
        direction=torch.einsum('nij,n...j->n...i',self.inverse,homogeneous)
        norm=direction.norm(dim=-1,keepdim=True).clamp_min(1e-8)
        ray=direction/norm
        shape=(len(uv),*([1]*(uv.ndim-2)),3)
        derivatives=[]
        for axis in (0,1):
            tangent=self.inverse[:,:,axis].reshape(shape)
            derivatives.append((tangent-ray*(ray*tangent).sum(-1,keepdim=True))/norm)
        du,dv=derivatives
        area=torch.linalg.cross(du,dv,dim=-1).norm(dim=-1)
        focal=area.clamp_min(1e-10).rsqrt().clamp(1.,100000.)
        support=self.camera._pixel_valid(clean)&finite
        inside=(clean[...,0]>=0)&(clean[...,0]<=w-1)&(clean[...,1]>=0)&(clean[...,1]<=h-1)
        # Padding and out-of-image UV retain exact differentiable geometry; they
        # still cannot become valid image features or MCP auxiliary targets.
        return dict(ray=ray,du=du,dv=dv,focal_px=focal,rotation=minimum_ray_rotation(ray),
                    regular=support&(area>1e-10),in_image=inside&support,
                    extrapolated=~inside&finite)


class MixedRayField(PinholeRayField):
    def __init__(self, camera):
        super().__init__(camera)
        self.fish = torch.where(camera.model != PINHOLE)[0]
        i = self.fish
        self.fisheye = CentralCamera(camera.K[i], camera.model[i], camera.distortion[i],
            camera.max_angle[i], camera.image_hw, camera.valid_pixels[i], camera.available[i])
        # The current fisheye source carries no depth.
        self.valid.index_fill_(0, i, False)

    def _at(self, uv):
        base = super()._at(uv)
        fish_uv = uv[self.fish]
        h, w = self.image_hw
        with torch.no_grad():
            finite = torch.isfinite(fish_uv).all(-1)
            clean = torch.nan_to_num(fish_uv, nan=0., posinf=float(max(h,w)), neginf=0.)
            lo = torch.stack([self.fisheye.valid_pixels.any(-2).to(torch.uint8).argmax(-1),
                              self.fisheye.valid_pixels.any(-1).to(torch.uint8).argmax(-1)],-1)
            hi = clean.new_tensor((w-1,h-1)) - torch.stack([
                self.fisheye.valid_pixels.any(-2).flip(-1).to(torch.uint8).argmax(-1),
                self.fisheye.valid_pixels.any(-1).flip(-1).to(torch.uint8).argmax(-1)],-1)
            view = (len(self.fish), *([1]*(clean.ndim-2)), 2)
            center = clean.maximum(lo.reshape(view)).minimum(hi.reshape(view))
            offsets = center.new_tensor(((0.,0.),(1.,0.),(-1.,0.),(0.,1.),(0.,-1.)))
            samples, valid = self.fisheye.unproject((center[...,None,:]+offsets).contiguous())
            ray, u1, u0, v1, v0 = samples.unbind(-2)
            ok, vu1, vu0, vv1, vv0 = valid.unbind(-1)
            derivatives = []
            for a,b,va,vb in ((u1,u0,vu1,vu0),(v1,v0,vv1,vv0)):
                difference = torch.where((va&vb)[...,None],(a-b)/2,
                    torch.where(va[...,None],a-ray,torch.where(vb[...,None],ray-b,0.)))
                derivatives.append(torch.where(ok[...,None],difference,0.))
            du,dv = derivatives
            fallback = base['ray'][self.fish].detach()
            ray = torch.where(ok[...,None],ray,fallback)
            du = torch.where(ok[...,None],du,base['du'][self.fish].detach())
            dv = torch.where(ok[...,None],dv,base['dv'][self.fish].detach())
            area = torch.linalg.cross(du,dv,dim=-1).norm(dim=-1)
            inside = (clean==center).all(-1)
        # Keep the local coordinate gradient without backpropagating through the inverse lens solve.
        offset = torch.where(finite[...,None],fish_uv-center,0.)
        ray = F.normalize(ray + du*offset[...,:1] + dv*offset[...,1:],dim=-1)
        values = dict(ray=ray,du=du,dv=dv,focal_px=area.clamp_min(1e-10).rsqrt().clamp(1.,100000.),
                      rotation=minimum_ray_rotation(ray),regular=ok&finite&(area>1e-10),
                      in_image=inside&ok&finite,extrapolated=~inside&finite)
        return {name:value.index_copy(0,self.fish,values[name]) for name,value in base.items()}


@torch.no_grad()
def fixed_ray_field(camera):
    return PinholeRayField(camera) if bool((camera.model==PINHOLE).all()) else MixedRayField(camera)
