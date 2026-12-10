"""Portable CPU contract tests: python -m postprocessing.tests."""
import unittest
import numpy as np

from postprocessing.common import entropy_confidence,source_uv
from postprocessing.contract import validate
from postprocessing.inference import predict_sequence
from postprocessing.camera import pixel_rotation,validate_fisheye,geometry_status

def raw_fixture(n=8):
    return dict(rotation=np.tile(np.eye(3,dtype='f4'),(n,2,16,1,1)),
        beta=np.zeros((n,2,10),'f4'),wrist=np.tile([0,0,.5],(n,2,1)).astype('f4'),
        joints=np.tile([0,0,.5],(n,2,21,1)).astype('f4'),valid=np.ones((n,2),bool),
        score=np.ones((n,2),'f4'),direct_uv_canvas=np.zeros((n,2,21,2),'f4'),
        raster_affine=np.tile(np.eye(3,dtype='f4'),(n,1,1)),
        K=np.tile(np.diag([100.,100.,1.]).astype('f4'),(n,1,1)),
        image_hw=np.array([64,64]),frame_ids=np.arange(n),timestamps_s=np.arange(n)/30.)

class FakeEngine:
    def __init__(self):self.lengths=[]
    def predict_clip(self,rgb,K,**kw):
        self.lengths.append(len(rgb));r=raw_fixture(8)
        return dict(mano_rotation_matrices=r['rotation'],mano_shape=r['beta'],
            wrist_root_translation=r['wrist'],joints_camera=r['joints'],
            direct_uv_px=r['direct_uv_canvas'],display_keep=r['valid'],
            presence_score=r['score'],presence_output_valid=r['valid'],
            heatmap_logits=np.zeros((8,2,21,3,3))),dict(checkpoint_sha256='test',
                preprocessing=dict(input_rectified_to_canvas=r['raster_affine'].tolist()))

class Contracts(unittest.TestCase):
    def test_entropy(self):
        x=np.zeros((2,2,21,4,4))
        np.testing.assert_allclose(entropy_confidence(x),0,atol=1e-6)
        x[...,0,0]=1000
        np.testing.assert_array_equal(entropy_confidence(x),np.ones((2,2,21),'f4'))
        np.testing.assert_array_equal(entropy_confidence(x),entropy_confidence(x.reshape(2,2,21,-1)))
        x[...,0,0]=np.nan
        with self.assertRaises(ValueError):entropy_confidence(x)

    def test_affine_roundtrip(self):
        r=raw_fixture();r['raster_affine'][:]=[[2,0,7],[0,3,9],[0,0,1]]
        r['direct_uv_canvas'][...]=[19,33]
        np.testing.assert_array_equal(source_uv(r),np.broadcast_to([6,8],(8,2,21,2)))

    def test_contract_errors(self):
        r=raw_fixture();cf=np.ones((8,2,21))
        validate(r,cf,'rgb',None)
        with self.assertRaises(ValueError):validate(r,cf,'rgb_k_depth',None)
        with self.assertRaises(ValueError):validate(r,cf,'rgb',np.ones((8,64,64)))
        for key in ('native_root', 'ray', 'uv3'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate({**r, key: r['wrist']}, cf, 'rgb', None)
        with self.assertRaises(ValueError):validate(dict(r,timestamps_s=np.zeros(8)),cf,'rgb',None)
        with self.assertRaises(ValueError):validate(dict(r,output_frame='native_sensor'),cf,'rgb',None)
        with self.assertRaises(ValueError):validate(r,cf*2,'rgb',None)
        with self.assertRaises(ValueError):validate(dict(r,mode='rgb_k'),'bad','rgb',None)

    def test_tails_one_through_eight(self):
        for tail in range(1,9):
            n=8+tail;engine=FakeEngine();r=raw_fixture(n)
            out,cf,receipts=predict_sequence(engine,np.zeros((n,64,64,3),'u1'),r['K'],
                frame_ids=r['frame_ids'],timestamps_s=r['timestamps_s'],expected_sha256='test')
            self.assertEqual(engine.lengths,[8,tail])
            self.assertEqual(out['rotation'].shape[0],n)
            self.assertEqual(cf.shape,(n,2,21))
            self.assertEqual(len(receipts),2)

    def test_weight_identity(self):
        r=raw_fixture(1)
        with self.assertRaises(ValueError):
            predict_sequence(FakeEngine(),np.zeros((1,64,64,3),'u1'),r['K'],
                frame_ids=r['frame_ids'],timestamps_s=r['timestamps_s'],expected_sha256='wrong')

    def test_pixel_rotations(self):
        np.testing.assert_array_equal(pixel_rotation((10,20),90)@[3,4,1],[5,3,1])
        with self.assertRaises(ValueError):pixel_rotation((10,20),30)

    def test_native_depth_rejected(self):
        c=dict(image_model='fisheye624_native',image_size_hw=[10,20],ray_axes='native_sensor')
        with self.assertRaises(ValueError):validate_fisheye(c,8,(10,20),'rgb_k_depth')

    def test_native_ray_axes(self):
        import torch
        from postprocessing.camera import make_camera
        K=np.array([[[120.,0,150],[0,120,100],[0,0,1]]],dtype='f4')
        camera=make_camera(None,K,np.zeros((1,12),'f4'),np.ones(1,'f4'),(200,300))
        rays=torch.tensor([[[.1,.2,1.],[-.1,.1,1.]]])
        uv,valid=camera.project(rays)
        direction,good=camera.unproject(uv)
        np.testing.assert_allclose(direction.numpy()/direction.numpy()[...,2:],rays.numpy(),atol=1e-6)
        rotated=make_camera(None,pixel_rotation((200,300),90)@K,np.zeros((1,12),'f4'),np.ones(1,'f4'),(300,200))
        uv2,good2=rotated.project(rays)
        expected=np.stack([199-uv.numpy()[...,1],uv.numpy()[...,0]],-1)
        np.testing.assert_allclose(uv2.numpy(),expected,atol=2e-5)
        self.assertTrue(valid.all() and good.all() and good2.all())

    def test_guard_repair_is_not_detection_failure(self):
        r=raw_fixture(1)
        mapped=dict(joints=r['joints'],rotation=r['rotation'],beta=r['beta'],
            vertex_probe=r['joints'][:,:,:6],anchor_ray_regular=np.zeros((1,2),bool))
        result=dict(joints_camera=r['joints'],mcp_range_m=np.full((1,2),.5),mcp_range_valid=np.zeros((1,2),bool))
        bad,repaired,accepted=geometry_status(mapped,result,dict(mcp_range_guard=dict(max_m=2)))
        self.assertFalse(bad.any());self.assertTrue(repaired.all());self.assertTrue(accepted.all())
        result['mcp_range_m'][:]=100
        self.assertTrue(geometry_status(mapped,result,dict(mcp_range_guard=dict(max_m=2)))[0].all())

if __name__=='__main__':
    from .test_refiner import RefinerTests

    unittest.main(verbosity=2)
