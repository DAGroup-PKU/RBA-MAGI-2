"""MAGI-2 GQA path. Keep local queries, asynchronously gather K/V only."""
import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _project(QKV, W, INV, ROPE, OUT, M1, M2, EPS:tl.constexpr, MULTI:tl.constexpr, KV:tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1)
    src = tl.load(INV + row)
    c = tl.arange(0, 128)[None,:]
    h = tl.arange(0, 8)[:,None] + group * 8
    if KV:
        base = (src * 80 + 64 + h) * 128
        dest = (row * 16 + h) * 128
        tl.store(OUT + dest + 1024 + c, tl.load(QKV + base + 1024 + c))
    else:
        base = (src * 80 + h) * 128
        dest = (row * 64 + h) * 128
    if MULTI:
        W += ((src >= M1).to(tl.int32) + (src >= M2).to(tl.int32)) * 128
    x = tl.load(QKV + base + c).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x*x,axis=1) * 0.0078125 + EPS)[:,None]
    v = x * inv * tl.load(W + c)
    i = tl.where(c < 48,c,c-48)
    j = tl.where(c < 48,c+48,c-48)
    sn = tl.load(ROPE+row*96+i,c<96,0.)
    cs = tl.load(ROPE+row*96+i+48,c<96,1.)
    z = tl.load(QKV+base+j,c<96,0.).to(tl.float32) * inv * tl.load(W+j)
    tl.store(OUT+dest+c, v*cs + z*tl.where(c<48,-sn,sn))


@triton.jit
def _finish(O,L,S,G,PERM,Y,Rows,LocalValid,SH:tl.constexpr,SS:tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1)
    src = tl.load(PERM+row)
    h = tl.arange(0,8)[:,None] + group * 8
    c = tl.arange(0,128)[None,:]
    v = tl.load(O+src*SS+h*SH+c).to(tl.float32)
    w = tl.sigmoid(tl.load(L+h*Rows+src) - tl.load(S+h))
    g = tl.sigmoid(tl.load(G+row*64+h))
    v = (v*w).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+(row*64+h)*128+c,tl.where(src<LocalValid,v*g,0.))


def _qkv(self,x,rope,ctx,ws):
    rows = x.shape[0]
    qkv = self.linear_qkv(x,ctx.sizes)
    rope = rope.contiguous()
    local = x.new_empty((rows,16,128))
    all_kv = x.new_empty((rows*ws,16,128))
    def project(norm, dst, kv):
        _project[(rows,1 if kv else 8)](qkv, norm.weight, ctx.inv_perm, rope, dst,
            ctx.sizes[0],sum(ctx.sizes[:2]),norm.eps,norm.num_modality>1,kv,
            enable_fp_fusion=False,num_warps=4)
    project(self.k_norm,local,True)
    op = dist.all_gather_into_tensor(all_kv,local,async_op=True)
    q = x.new_empty((rows,64,128))
    project(self.q_norm,q,False)
    g = self.linear_g(x.float(),ctx.sizes)
    op.wait()
    return q,all_kv,g


def _attend(q,kv,g,ctx,sinks,rank,backend):
    rows = q.shape[0]
    k,v = kv[None,:ctx.valid].split((8,8),2)
    if backend == 'fa4':
        from flash_attn.cute.interface import flash_attn_func
        o,lse = flash_attn_func(q[None],k,v,return_lse=True)
    elif backend == 'cudnn':
        o,lse = torch.ops.aten._scaled_dot_product_cudnn_attention(
            q[None].transpose(1,2),k.transpose(1,2),v.transpose(1,2),None,True)[:2]
        o = o.transpose(1,2)
    else:
        raise ValueError(backend)
    y = q.new_empty((rows,8192))
    _finish[(rows,8)](o,lse.contiguous(),sinks,g,ctx.perm,y,rows,ctx.valid-rows*rank,o.stride(2),o.stride(1))
    return y


def install(m,backend="fa4",pack=True):
    previous=m.Attention.forward
    p=m.parallel
    def forward(self,x,rope,ctx):
        if (not pack or backend not in ('fa4','cudnn') or p.world_size() < 2 or
            (self.num_heads_q,self.num_heads_kv,self.head_dim,rope.size(-1)) != (64,8,128,96)):
            return previous(self,x,rope,ctx)
        x=self.pre_norm(x,ctx.sizes)
        q,kv,g=_qkv(self,x,rope,ctx,p.world_size())
        y=_attend(q,kv,g,ctx,self.sinks,p.rank(),backend)
        return self.linear_proj(y,ctx.sizes)
    m.Attention.forward=forward
