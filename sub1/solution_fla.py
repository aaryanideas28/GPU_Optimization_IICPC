import os
import torch
import triton
import triton.language as tl
from gdnbench import reference
from gdnbench.backbone import SlotBackbone
from gdnbench.slots import Slots


@triton.jit
def _grn_kernel(x_ptr, z_ptr, w_ptr, y_ptr, N, eps, D: tl.constexpr, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, D)
    mask = rows[:, None] < N
    offs = rows[:, None] * D + cols[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(z_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols)
    r = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    y = x * r[:, None] * w[None, :] * (z * tl.sigmoid(z))
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


def gated_rmsnorm(x, z, weight, eps):
    N, D = x.shape
    y = torch.empty_like(x)
    _grn_kernel[(triton.cdiv(N, 4),)](x, z, weight, y, N, eps, D=D, BLOCK_R=4)
    return y


@triton.jit
def _conv_dec_kernel(x_ptr, st_ptr, w_ptr, y_ptr, C, K: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    cs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = cs < C
    base = st_ptr + b * C * K + cs * K
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for j in tl.static_range(K - 1):
        v = tl.load(base + j + 1, mask=m, other=0.0)
        tl.store(base + j, v, mask=m)
        acc += v.to(tl.float32) * tl.load(w_ptr + cs * K + j, mask=m, other=0.0).to(tl.float32)
    xv = tl.load(x_ptr + b * C + cs, mask=m, other=0.0)
    tl.store(base + K - 1, xv, mask=m)
    acc += xv.to(tl.float32) * tl.load(w_ptr + cs * K + K - 1, mask=m, other=0.0).to(tl.float32)
    y = acc * tl.sigmoid(acc)
    tl.store(y_ptr + b * C + cs, y.to(y_ptr.dtype.element_ty), mask=m)


def conv1d_decode(x, conv_state, weight):
    B, C = x.shape
    K = weight.shape[1]
    y = torch.empty_like(x)
    _conv_dec_kernel[(B, triton.cdiv(C, 256))](x, conv_state, weight, y, C, K=K, BLOCK=256)
    return y


@triton.jit
def _conv_pre_kernel(x_ptr, w_ptr, y_ptr, T, C, K: tl.constexpr,
                     BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):
    b = tl.program_id(0)
    t = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = c < C
    acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
    for j in tl.static_range(K):
        tt = t - (K - 1) + j
        m = (tt[:, None] >= 0) & (tt[:, None] < T) & cm[None, :]
        xv = tl.load(x_ptr + (b * T + tt[:, None]) * C + c[None, :], mask=m, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + c * K + j, mask=cm, other=0.0).to(tl.float32)
        acc += xv * wv[None, :]
    y = acc * tl.sigmoid(acc)
    om = (t[:, None] < T) & cm[None, :]
    tl.store(y_ptr + (b * T + t[:, None]) * C + c[None, :], y.to(y_ptr.dtype.element_ty), mask=om)


def conv1d_prefill(x, weight):
    B, T, C = x.shape
    K = weight.shape[1]
    y = torch.empty_like(x)
    grid = (B, triton.cdiv(T, 32), triton.cdiv(C, 128))
    _conv_pre_kernel[grid](x, weight, y, T, C, K=K, BLOCK_T=32, BLOCK_C=128)
    xs = torch.nn.functional.pad(x, (0, 0, max(0, K - T), 0))
    state = xs[:, -K:, :].transpose(1, 2).contiguous()
    return y, state


@triton.jit
def _gdn_dec_kernel(qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, st_ptr, o_ptr,
                    H: tl.constexpr, D: tl.constexpr, BV: tl.constexpr):
    bi = tl.program_id(0)
    h = tl.program_id(1)
    vb = tl.program_id(2)
    HD: tl.constexpr = H * D
    C = 3 * HD
    kd = tl.arange(0, D)
    vd = vb * BV + tl.arange(0, BV)
    q = tl.load(qkv_ptr + bi * C + h * D + kd).to(tl.float32)
    k = tl.load(qkv_ptr + bi * C + HD + h * D + kd).to(tl.float32)
    v = tl.load(qkv_ptr + bi * C + 2 * HD + h * D + vd).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q) + 1e-6) * (D ** -0.5)
    k = k * tl.rsqrt(tl.sum(k * k) + 1e-6)
    a = tl.load(a_ptr + bi * H + h).to(tl.float32)
    bb = tl.load(b_ptr + bi * H + h).to(tl.float32)
    x = a + tl.load(dtb_ptr + h)
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    g = -tl.exp(tl.load(alog_ptr + h)) * sp
    beta = tl.sigmoid(bb)
    sp_ptr = st_ptr + ((bi * H + h) * D + kd[:, None]) * D + vd[None, :]
    S = tl.load(sp_ptr) * tl.exp(g)
    kv = tl.sum(S * k[:, None], axis=0)
    delta = (v - kv) * beta
    S = S + k[:, None] * delta[None, :]
    o = tl.sum(S * q[:, None], axis=0)
    tl.store(sp_ptr, S)
    tl.store(o_ptr + (bi * H + h) * D + vd, o.to(o_ptr.dtype.element_ty))


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    B = qkv.shape[0]
    H = A_log.numel()
    D = qkv.shape[1] // (3 * H)
    o = torch.empty(B, H, D, device=qkv.device, dtype=qkv.dtype)
    _gdn_dec_kernel[(B, H, D // 32)](qkv, a, b, A_log, dt_bias, state, o, H=H, D=D, BV=32)
    return o


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    with reference.exact_fp32():
        q, k, v, g, beta = reference.prepare(qkv, a, b, A_log, dt_bias)
        out = chunk_gated_delta_rule(q, k, v, g, beta, scale=1.0, output_final_state=True)
    return out[0].to(qkv.dtype).contiguous(), out[1].float().contiguous()


class Backbone(SlotBackbone):
    def __init__(self, weights, dims):
        k = Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm)
        super().__init__(weights, dims, k)


try:
    from backbone_exp import GraphBackbone

    class Backbone(GraphBackbone):
        def __init__(self, weights, dims):
            super().__init__(weights, dims, Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm))
except Exception as ex:
    print("GraphBackbone unavailable:", ex)
