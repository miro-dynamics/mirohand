"""Calibrated native FISHEYE624 rays -> one pinhole optimization frame."""
import numpy as np

def camera_class(cfg=None):
    from mirohand.geometry.central_camera import CentralCamera
    return CentralCamera

def expand(a,n,shape,name,dtype=np.float32):
 a=np.asarray(a,dtype=dtype)
 if a.shape==shape:a=np.broadcast_to(a,(n,*shape)).copy()
 if a.shape!=(n,*shape) or not np.isfinite(a).all():raise ValueError(f'{name}: expected {shape} or {(n,*shape)}, finite')
 return a

def pinhole_K(K):
 if not np.isfinite(K).all() or not np.allclose(K[...,2,:],[0,0,1]) or np.any(K[...,0,0]<=0) or np.any(K[...,1,1]<=0) or not np.allclose(K[...,0,1],0) or not np.allclose(K[...,1,0],0):
  raise ValueError('Rectified pinhole K needs positive fx/fy, zero skew and last row [0,0,1]')

def pixel_rotation(hw,degrees):
 h,w=hw
 if degrees==0:return np.eye(3,dtype=np.float32)
 if degrees==90:return np.array([[0,-1,h-1],[1,0,0],[0,0,1]],np.float32)
 if degrees==180:return np.array([[-1,0,w-1],[0,-1,h-1],[0,0,1]],np.float32)
 if degrees==270:return np.array([[0,1,0],[-1,0,w-1],[0,0,1]],np.float32)
 raise ValueError('image_rotation_cw must be 0, 90, 180 or 270')

def validate_fisheye(cal,n,hw,mode):
 if cal.get('image_model')!='fisheye624_native':raise ValueError('Expected explicitly declared fisheye624_native image_model')
 if tuple(cal['image_size_hw'])!=tuple(hw):raise ValueError('Raw image dimensions do not match native calibration')
 if cal.get('ray_axes')!='native_sensor':raise ValueError('ray_axes must explicitly be native_sensor')
 if mode=='rgb_k_depth':raise ValueError('This official native FISHEYE624 release supports RGB / RGB+K only; depth must not be silently ignored')
 K=expand(cal['K'],n,(3,3),'native K');pinhole_K(K)
 d=expand(cal['distortion'],n,(12,),'FISHEYE624 k0..k5,p0,p1,s0..s3')
 a=expand(cal['max_angle'],n,(),'max_angle (radians)')
 if np.any((a<=0)|(a>np.pi/2)):raise ValueError('FISHEYE624 max_angle must be in (0, pi/2] radians')
 degrees=cal['image_rotation_cw'];aff=pixel_rotation(hw,degrees)
 opt=cal['optimization_camera'];ko=expand(opt['K'],n,(3,3),'optimization K',dtype=None);pinhole_K(ko)
 R=expand(opt['R_from_native'],n,(3,3),'R_from_native')
 if not np.allclose(R@R.transpose(0,2,1),np.eye(3),atol=1e-6) or not np.allclose(np.linalg.det(R),1,atol=1e-6):raise ValueError('R_from_native must be a proper rotation, det=+1 (no reflections)')
 ohw=tuple(opt['image_size_hw'])
 if len(ohw)!=2 or any(not isinstance(v,int) or v<2 for v in ohw):raise ValueError('Invalid optimization image dimensions')
 return dict(native_K=K,distortion=d,max_angle=a,model_K=aff@K,R_from_native=R,optimization_K=ko,native_hw=np.array(hw),optimization_hw=np.array(ohw),image_rotation_cw=np.array(degrees))

def make_camera(cfg,K,distortion,angle,hw,valid=None):
 import torch
 return camera_class(cfg)(torch.as_tensor(K),torch.full((len(K),),2,dtype=torch.long),torch.as_tensor(distortion),torch.as_tensor(angle),tuple(hw),None if valid is None else torch.as_tensor(valid))

def rectification_maps(cfg,geometry,i):
 """Inverse map: target pinhole ray -> native sensor -> raw fisheye pixel."""
 import torch
 h,w=geometry['optimization_hw'];y,x=np.mgrid[:h,:w]
 uv=np.stack((x,y,np.ones_like(x)),-1).astype('f4')
 rays=uv@np.linalg.inv(geometry['optimization_K'][i]).T@geometry['R_from_native'][i]
 camera=make_camera(cfg,geometry['native_K'][i:i+1],geometry['distortion'][i:i+1],geometry['max_angle'][i:i+1],geometry['native_hw'])
 with torch.no_grad():xy,good=camera.project(torch.from_numpy(rays[None].astype('f4')))
 xy=xy[0].numpy();good=good[0].numpy();xy[~good]=-1
 return xy[...,0].astype('f4'),xy[...,1].astype('f4'),good

def remap_prediction(cfg,r,arrays,geom,Kopt):
 """Keep native MANO articulation/shape; convert root, points and direct 2D rays."""
 import torch
 n=len(Kopt);R=geom['R_from_native']
 Rt=R.transpose(0,2,1)[:,None]
 j=r['joints_camera'][:n]@Rt;v=r['vertices_camera'][:n]@Rt;rot=r['mano_rotation_matrices'][:n].copy();rot[:,:,0]=R[:,None]@rot[:,:,0]
 camera=make_camera(cfg,r['geometry_camera_K'][:n],r['geometry_camera_distortion'][:n],r['geometry_camera_max_angle'][:n],(512,896),arrays['image_pixel_valid'][:n])
 with torch.no_grad():ray,good=camera.unproject(torch.tensor(r['direct_uv_px'][:n]))
 ray=ray.numpy()@Rt
 ray_ok=good.numpy().astype(bool)
 ray_opt=ray/np.maximum(np.linalg.norm(ray,axis=-1,keepdims=True),1e-12)
 ray_opt[~ray_ok]=np.nan
 q=np.einsum('tij,tskj->tski',Kopt.astype(np.float64),ray)
 good=ray_ok&(q[...,2]>1e-8)
 uv=q[...,:2]/np.maximum(q[...,2:],1e-8);uv[~good]=np.nan
 # Inspect the same official differential geometry used by decode_virtual.
 from mirohand.modeling.mixed_rays import fixed_ray_field
 with torch.no_grad():
  geometry=fixed_ray_field(camera).at(torch.tensor(r['direct_uv_px'][:n,:,9]))
 regular=geometry['regular'].numpy();focal=geometry['focal_px'].numpy()
 return dict(rotation=rot,beta=r['mano_shape'][:n],wrist=j[:,:,0],joints=j,vertex_probe=v[:,:,[0,110,320,442,671,744]],direct_uv_canvas=uv.astype('f4'),raster_affine=np.broadcast_to(np.eye(3,dtype='f4'),(n,3,3)).copy(),direct_ray_valid=good,direct_ray_opt=ray_opt.astype('f4'),direct_ray_opt_valid=ray_ok,anchor_ray_regular=regular,local_focal_px=focal,native_direct_uv=r['direct_uv_px'][:n])

def geometry_status(mapped,r,provenance):
 """Accept a verified official repair, never reinterpret its pre-repair validity.

 mcp_range_valid describes the ORIGINAL decoder range. False is not a
 detection rejection and does not mean the repaired MANO is invalid.
 """
 n=len(mapped['joints']);shape=mapped['joints'].shape[:2]
 finite=np.isfinite(mapped['joints']).all((2,3))&np.isfinite(mapped['rotation']).all((2,3,4))&np.isfinite(mapped['beta']).all(2)&np.isfinite(mapped['vertex_probe']).all((2,3))
 repaired=np.zeros(shape,bool);accepted=np.zeros(shape,bool)
 guard=provenance.get('mcp_range_guard')
 if guard is not None and 'mcp_range_m' in r and 'mcp_range_valid' in r:
  distance=np.asarray(r['mcp_range_m'][:n]);original=np.asarray(r['mcp_range_valid'][:n],bool)
  if distance.shape!=shape or original.shape!=shape:raise ValueError('Invalid official MCP guard output shape')
  # Verify the actual decoded anchor as well as the reported repaired range.
  anchor=np.asarray(r['joints_camera'][:n,:,9]);actual=np.linalg.norm(anchor,axis=-1)
  safe=np.isfinite(distance)&(distance>0)&(distance<=float(guard['max_m'])+1e-5)&(anchor[...,2]>0)&np.isclose(actual,distance,rtol=1e-4,atol=1e-5)
  repaired=~original
  accepted=repaired&safe&finite
  bad=~finite|~safe|(~mapped['anchor_ray_regular']&~accepted)
 else:
  bad=~finite|~mapped['anchor_ray_regular']
 return bad,repaired,accepted
