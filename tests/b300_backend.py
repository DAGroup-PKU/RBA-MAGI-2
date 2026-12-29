"""CPU smoke test for the unified B300 entry, without weights or GPU execution."""
import torch
from magi_cache.dit import Plan,Residual
from magi_sparse.protect import SKIP
import inference.backends as b
from inference.model import magi2 as m
from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import patch
from inference.common.magi2_config import DataProxyConfig
from magi_cache.dit import PackedKV
from magi_sparse.protect import overlay as ov
from magi_sparse import protect
from torch import nn

def residual_test():
    for n in (0,32):
        r=Residual(Plan(SKIP,gain=.65,feedback=.7),16)
        for i in range(16):
            x=torch.ones(n,3,dtype=torch.bfloat16)
            if r.begin(x):assert torch.isfinite(r.predict(x)).all()
            elif i<14:r.update(x,x+i)
        assert list(r.manager.get_cached_steps())==list(SKIP)
        r.close()
    print("Cache-DiT verified")


class Attention(nn.Module):
    num_heads_q, num_heads_kv, head_dim, sinks = 64, 8, 128, None
    def forward(self,x,rope,ctx):
        return x
    def pre_norm(self,x,sizes):
        return x
    def linear_proj(self,x,sizes):
        return x

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention=Attention()
    def forward(self,x,rope,ctx):
        return self.attention(x,rope,ctx)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.block=nn.Module()
        self.block.layers=nn.ModuleList([Block() for _ in range(40)])
    def forward(self,x,rope,ctx):
        for layer in self.block.layers:
            x=layer(x,rope,ctx)
        return x

def project(self,attn,x,rope,ctx):
    size=self.active_total if self._reuse else self.total
    return x,x.new_zeros((size,1)),None

def trajectory(model,seq,**kw):
    start,end=m.parallel.row_range(seq.total)
    ctx=m.ForwardContext(seq.modality[start:end],seq.valid)
    x=torch.ones(end-start,1,dtype=torch.bfloat16)
    rope=torch.ones(end-start,96)
    for _ in range(kw['steps']):
        y=model(x,rope,ctx)
        assert y.shape==x.shape and torch.equal(x,y)
    return seq.grid,seq.A

@contextmanager
def no_moe(owner,seq):
    yield None

def backend_test():
    # Exercise the entry, real Sequence, cache manager and layer bindings.
    # The toy model has no trained weights. GPU math and collectives are stubbed.
    engine=object.__new__(b.B300AcceleratedPipeline)
    engine.ec=NS(vae_stride=(4,16,16),z_dim=48,num_inference_steps=16,
                 shift=7.,audio_shift=3.,data_proxy_config=DataProxyConfig())
    engine.device=torch.device('cpu')
    engine.model=Model().eval()
    engine._b300_opts=b.BackendOptions()
    engine._decode_video=lambda x,t:x
    engine._decode_audio=lambda x:x
    layers=engine.model.block.layers
    with patch.object(b.parallel,'world_size',return_value=8), patch.object(b.parallel,'broadcast_object',lambda x:x), \
         patch.object(b.parallel,'gather_rows',lambda x:torch.cat([x]*8)),patch.object(torch.distributed,'broadcast',lambda x,**k:x.fill_(1)), \
         patch.object(torch.cuda,'get_device_capability',return_value=(10,3)),patch.object(b,'print_mem_info_rank_0',lambda *a:None), \
         patch.object(b,'denoise',trajectory),patch.object(b,'sample_noise',lambda *a,**k: [None]), \
         patch.object(protect,'_neon',no_moe),patch.object(PackedKV,'project',project), \
         patch.object(PackedKV,'attend',lambda self,q,*a:q),patch.object(ov.Predictor,'prepare',lambda *a:None), \
         patch.object(ov,'route',lambda *a:None),patch.object(ov,'apply',lambda p,sel,q,*a:q):
        for seconds,res,aspect,fps,txt in [(4,'720p','16:9',25.,925),(10,'720p','16:9',25.,925),
                                          (6.25,'540p','1:1',12.5,347),(7,'720p','9:16',25.,1024)]:
            engine._encode_conditions=lambda *a:dict(ref_audios=[],ref_videos=[],ref_images=[],audio_parents=[],text=torch.ones(txt,1))
            req=b.Request('test',seconds=seconds,resolution=res,aspect_ratio=aspect,fps=fps)
            grid,audio=engine.generate(req)
            t,a=b.latent_lengths(seconds,fps,4)
            w,h=b.SIZES[res][aspect]
            assert grid==(t,h//16,w//16) and a==audio
            assert engine.model.block.layers is layers
            assert not engine.model._forward_hooks and all('forward' not in vars(x.attention) for x in layers)
    print('Passed four complete 16-step CPU backend flows with mock math and real Cache-DiT')

def binding_test():
    # Exercise the actual instance binding and restoration without CUDA.
    from magi_sparse.protect import neon_long
    class MoE(nn.Module):
        def forward(self, x, ctx):
            return x

    class FakeImpl:
        def __init__(self, module, model, valid):
            self.valid,self.rows=neon_long.bounds(valid)
            self.ready=True
            self.buffer=object()
            self.candidate=lambda layer,x,ctx: x+1

    owner=NS(model=nn.ModuleList([MoE() for _ in range(36)]),_b300_long=None)
    with patch.object(m,'MoELayer',MoE),patch.object(neon_long,'OptIn',FakeImpl):
        for valid in (94701,228156,163331,163331,95000,262144):
            seq=NS(total=8*((valid+7)//8),valid=valid)
            active=12288 < seq.total//8 < 32768
            with protect._neon(owner,seq) as impl:
                assert (impl is not None)==active
                if active:
                    assert impl.rows==seq.total//8 and impl.valid==valid
                assert all(layer(1,None)==1+active for layer in owner.model)
            assert all('forward' not in vars(layer) and layer(1,None)==1 for layer in owner.model)
    print('Passed six Neon workspace selection and method restoration cases with mock MoE')


if __name__=='__main__':
    residual_test()
    binding_test()
    backend_test()
