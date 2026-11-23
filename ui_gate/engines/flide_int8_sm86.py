#!/usr/bin/env python3
"""Composable Ampere sm_86+ INT8 (W8A8 cuBLAS Tensor Core) plugin for Flide.

Plugs cleanly into `flide` at launch without modifying site-packages. On Ampere
GPUs (compute capability 8.0/8.6), `torch._int_mm` executes on native INT8
Tensor Cores while halving decoder VRAM, enabling single-8GB-GPU execution for
4B multimodal System-One models (e.g. OneJev1.6-4B).

Environment flags:
  FLIDE_OPT_V2=1            Single-pass register quant (K<=4096) + 2D-tiled dequant
  FLIDE_FUSED_FFN=1         Fuse gate_up dequant + SwiGLU + down INT8 quant
  FLIDE_FUSED_RMS=1         Fuse RMSNorm (+ residual add) -> INT8 quant (QAct)
  FLIDE_INT8_VISION=mlp     ViT mode: "0" | "graphs" | "mlp" (recommended) | "full"
  FLIDE_COMPACT_GRAPHS=0    Optional compact RequestGraphs cap (e.g. 2048)
"""
from __future__ import annotations

import os
import subprocess
import sys

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

INT8 = torch.int8
INT8_MAX = 127.0

OPT_V2 = os.environ.get("FLIDE_OPT_V2", "1") == "1"
OPT_FUSED_FFN = os.environ.get("FLIDE_FUSED_FFN", "1") == "1"
OPT_FUSED_RMS = os.environ.get("FLIDE_FUSED_RMS", "1") == "1"
OPT_INT8_VISION = os.environ.get("FLIDE_INT8_VISION", "mlp").lower()
OPT_COMPACT_GRAPHS = int(os.environ.get("FLIDE_COMPACT_GRAPHS", "0") or "0")


def check_gpu_power_cap(max_watts: float) -> None:
    """Optional NVML safety guard via nvidia-smi when UI_GATE_MAX_GPU_WATTS > 0."""
    if max_watts <= 0:
        return
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,power.limit", "--format=csv,noheader,nounits"],
        text=True,
    )
    for line in out.strip().splitlines():
        idx, lim = [x.strip() for x in line.split(",")]
        if float(lim) > max_watts + 0.5:
            raise RuntimeError(f"GPU {idx} enforced power limit {lim}W exceeds UI_GATE_MAX_GPU_WATTS={max_watts}W")


def supported_i8(device) -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(device) >= (8, 0)


def quantize_rows_i8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, K) weight -> (N, K) int8 and (N, 1) float32 per-row scale (in-place low peak VRAM)."""
    wf = w.float()
    scale = wf.abs().amax(dim=1, keepdim=True).clamp_(min=1e-12).mul_(1.0 / INT8_MAX)
    wf.div_(scale).round_().clamp_(-INT8_MAX, INT8_MAX)
    q = wf.to(INT8).contiguous()
    del wf
    return q, scale.contiguous()


@triton.jit
def _quantize_tokens_1pass_kernel(X, Q, S, M, K, sx, sq, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < K
    if row >= M:
        tl.store(Q + row.to(tl.int64) * sq + cols, tl.zeros([BLOCK], dtype=tl.int8), mask=mask)
        return
    row64 = row.to(tl.int64)
    x = tl.load(X + row64 * sx + cols, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), 0)
    s = tl.maximum(amax, 1e-12) * (1.0 / 127.0)
    tl.store(S + row64, s)
    q = tl.extra.cuda.libdevice.rint(x * (1.0 / s))
    q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
    tl.store(Q + row64 * sq + cols, q, mask=mask)


@triton.jit
def _quantize_tokens_2pass_kernel(X, Q, S, M, K, sx, sq, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    if row >= M:
        for k0 in range(0, K, BLOCK):
            cols = k0 + tl.arange(0, BLOCK)
            tl.store(Q + row64 * sq + cols, tl.zeros([BLOCK], dtype=tl.int8), mask=cols < K)
        return
    amax = tl.zeros([BLOCK], dtype=tl.float32)
    for k0 in range(0, K, BLOCK):
        cols = k0 + tl.arange(0, BLOCK)
        x = tl.load(X + row64 * sx + cols, mask=cols < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.abs(x))
    s = tl.maximum(tl.max(amax, 0), 1e-12) * (1.0 / 127.0)
    inv_s = 1.0 / s
    tl.store(S + row64, s)
    for k0 in range(0, K, BLOCK):
        cols = k0 + tl.arange(0, BLOCK)
        x = tl.load(X + row64 * sx + cols, mask=cols < K, other=0.0).to(tl.float32)
        q = tl.extra.cuda.libdevice.rint(x * inv_s)
        q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
        tl.store(Q + row64 * sq + cols, q, mask=cols < K)


def quantize_tokens_i8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    M, K = x.shape
    M_pad = 32 if 0 < M <= 16 else M
    q = torch.empty((M_pad, K), device=x.device, dtype=INT8)
    s = torch.empty((M,), device=x.device, dtype=torch.float32)
    if M_pad:
        if OPT_V2 and K <= 4096:
            block = max(128, 1 << (K - 1).bit_length())
            _quantize_tokens_1pass_kernel[(M_pad,)](
                x, q, s, M, K, x.stride(0), q.stride(0), BLOCK=block, num_warps=8 if block >= 2048 else 4
            )
        else:
            _quantize_tokens_2pass_kernel[(M_pad,)](x, q, s, M, K, x.stride(0), q.stride(0), BLOCK=2048, num_warps=8)
    return q, s, M


@triton.jit
def _dequant_i32_2d_kernel(
    Y_I32, SX, SW, BIAS, OUT,
    M, N, sy, so,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < M
    cmask = cols < N
    mask = rmask[:, None] & cmask[None, :]
    sx = tl.load(SX + rows, mask=rmask, other=0.0)
    sw = tl.load(SW + cols, mask=cmask, other=0.0)
    yi = tl.load(Y_I32 + rows[:, None].to(tl.int64) * sy + cols[None, :], mask=mask, other=0).to(tl.float32)
    val = yi * (sx[:, None] * sw[None, :])
    if HAS_BIAS:
        b = tl.load(BIAS + cols, mask=cmask, other=0.0).to(tl.float32)
        val = val + b[None, :]
    tl.store(OUT + rows[:, None].to(tl.int64) * so + cols[None, :], val.to(OUT.dtype.element_ty), mask=mask)


def dequant_i32_into(
    y_i32: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    out: torch.Tensor,
    M: int,
    bias: torch.Tensor | None = None,
) -> None:
    N = sw.numel()
    if M == 0 or N == 0:
        return
    grid = (triton.cdiv(M, 16), triton.cdiv(N, 128))
    b_ptr = bias if bias is not None else sw
    _dequant_i32_2d_kernel[grid](
        y_i32, sx, sw, b_ptr, out,
        M, N, y_i32.stride(0), out.stride(0),
        HAS_BIAS=(bias is not None), BLOCK_M=16, BLOCK_N=128, num_warps=4,
    )


@triton.jit
def _dequant_swiglu_quant_i8_kernel(
    Y_I32, SX, SW_G, SW_U, Q_OUT, S_OUT,
    M, INTER, sy, sq,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    if row >= M:
        for c0 in range(0, INTER, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            tl.store(Q_OUT + row64 * sq + cols, tl.zeros([BLOCK], dtype=tl.int8), mask=cols < INTER)
        return
    sx = tl.load(SX + row64)
    amax = tl.zeros([BLOCK], dtype=tl.float32)
    base_g = row64 * sy
    base_u = base_g + INTER
    for c0 in range(0, INTER, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        mask = cols < INTER
        g = tl.load(Y_I32 + base_g + cols, mask=mask, other=0).to(tl.float32) * (sx * tl.load(SW_G + cols, mask=mask, other=0.0))
        u = tl.load(Y_I32 + base_u + cols, mask=mask, other=0).to(tl.float32) * (sx * tl.load(SW_U + cols, mask=mask, other=0.0))
        amax = tl.maximum(amax, tl.abs((g * tl.sigmoid(g)) * u))
    s = tl.maximum(tl.max(amax, 0), 1e-12) * (1.0 / 127.0)
    inv_s = 1.0 / s
    tl.store(S_OUT + row64, s)
    for c0 in range(0, INTER, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        mask = cols < INTER
        g = tl.load(Y_I32 + base_g + cols, mask=mask, other=0).to(tl.float32) * (sx * tl.load(SW_G + cols, mask=mask, other=0.0))
        u = tl.load(Y_I32 + base_u + cols, mask=mask, other=0).to(tl.float32) * (sx * tl.load(SW_U + cols, mask=mask, other=0.0))
        q = tl.extra.cuda.libdevice.rint(((g * tl.sigmoid(g)) * u) * inv_s)
        tl.store(Q_OUT + row64 * sq + cols, tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8), mask=mask)


def dequant_swiglu_quant_i8(
    y_i32: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor, inter: int, M: int
) -> tuple[torch.Tensor, torch.Tensor]:
    M_pad = 32 if 0 < M <= 16 else M
    q_out = torch.empty((M_pad, inter), device=y_i32.device, dtype=INT8)
    s_out = torch.empty((M,), device=y_i32.device, dtype=torch.float32)
    if M_pad:
        _dequant_swiglu_quant_i8_kernel[(M_pad,)](
            y_i32, sx, sw, sw[inter:], q_out, s_out,
            M, inter, y_i32.stride(0), q_out.stride(0), BLOCK=2048, num_warps=8,
        )
    return q_out, s_out


@triton.jit
def _dequant_bias_gelu_quant_i8_kernel(
    Y_I32, SX, SW, BIAS, Q_OUT, S_OUT,
    M, N, sy, sq,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    if row >= M:
        tl.store(Q_OUT + row64 * sq + cols, tl.zeros([BLOCK], dtype=tl.int8), mask=mask)
        return
    sx = tl.load(SX + row64)
    sw = tl.load(SW + cols, mask=mask, other=0.0)
    b = tl.load(BIAS + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(Y_I32 + row64 * sy + cols, mask=mask, other=0).to(tl.float32) * (sx * sw) + b
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    act = tl.where(mask, 0.5 * x * (1.0 + (2.0 * tl.sigmoid(2.0 * inner) - 1.0)), 0.0)
    s = tl.maximum(tl.max(tl.abs(act), 0), 1e-12) * (1.0 / 127.0)
    tl.store(S_OUT + row64, s)
    q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(act * (1.0 / s)), -127.0), 127.0).to(tl.int8)
    tl.store(Q_OUT + row64 * sq + cols, q, mask=mask)


def vit_mlp_fused_int8(fc1: "Int8Weight", fc2: "Int8Weight", x: torch.Tensor) -> torch.Tensor:
    if x.stride(-1) != 1:
        x = x.contiguous()
    M = x.shape[0]
    if M == 0:
        return torch.empty((0, fc2.shape[0]), device=x.device, dtype=fc2.out_dtype)
    xq, sx, _ = quantize_tokens_i8(x)
    y1 = torch._int_mm(xq, fc1.q_t)
    N = fc1.n_q
    M_pad = 32 if 0 < M <= 16 else M
    q_mid = torch.empty((M_pad, N), device=x.device, dtype=INT8)
    s_mid = torch.empty((M,), device=x.device, dtype=torch.float32)
    block = 1 << (N - 1).bit_length()
    if block <= 4096:
        _dequant_bias_gelu_quant_i8_kernel[(M_pad,)](
            y1, sx, fc1.scale, fc1.bias, q_mid, s_mid,
            M, N, y1.stride(0), q_mid.stride(0), BLOCK=block, num_warps=8 if block >= 2048 else 4,
        )
    else:
        tmp = torch.empty((M, N), device=x.device, dtype=fc1.out_dtype)
        dequant_i32_into(y1, sx, fc1.scale, tmp, M, bias=fc1.bias)
        q_mid, s_mid, _ = quantize_tokens_i8(F.gelu(tmp, approximate="tanh"))
    y2 = torch._int_mm(q_mid, fc2.q_t)
    out = torch.empty((M, fc2.shape[0]), device=x.device, dtype=fc2.out_dtype)
    dequant_i32_into(y2, s_mid, fc2.scale, out, M, bias=fc2.bias)
    return out


class QAct:
    """Pre-quantized activation carrier produced by fused RMSNorm -> INT8."""
    __slots__ = ("xq", "sx", "M", "K", "bf16", "shape", "device", "dtype")

    def __init__(self, xq: torch.Tensor, sx: torch.Tensor, M: int, K: int, bf16: torch.Tensor | None, dtype: torch.dtype):
        self.xq, self.sx, self.M, self.K, self.bf16 = xq, sx, M, K, bf16
        self.shape, self.device, self.dtype = (M, K), xq.device, dtype

    def index_select(self, dim: int, idx: torch.Tensor):
        if self.bf16 is not None:
            return self.bf16.index_select(dim, idx)
        raise RuntimeError("QAct without bf16 cannot index_select")


@triton.jit
def _rms_quant_i8_kernel(
    X, D, W, H_OUT, Y_OUT, Q_OUT, S_OUT,
    M, N, sx, sd, sh, sy, sq, eps,
    ADD: tl.constexpr, OFFSET: tl.constexpr, WRITE_Y: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    if row >= M:
        tl.store(Q_OUT + row64 * sq + cols, tl.zeros([BLOCK], dtype=tl.int8), mask=m)
        return
    x = tl.load(X + row64 * sx + cols, mask=m, other=0.0)
    if ADD:
        x = (x.to(tl.float32) + tl.load(D + row64 * sd + cols, mask=m, other=0.0).to(tl.float32)).to(X.dtype.element_ty)
        tl.store(H_OUT + row64 * sh + cols, x, mask=m)
    xf = x.to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(xf * xf, 0) / N + eps)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    if OFFSET:
        w = 1.0 + w
    yf = tl.where(m, xf * inv * w, 0.0)
    if WRITE_Y:
        tl.store(Y_OUT + row64 * sy + cols, yf.to(Y_OUT.dtype.element_ty), mask=m)
    s = tl.maximum(tl.max(tl.abs(yf), 0), 1e-12) * (1.0 / 127.0)
    tl.store(S_OUT + row64, s)
    q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(yf * (1.0 / s)), -127.0), 127.0).to(tl.int8)
    tl.store(Q_OUT + row64 * sq + cols, q, mask=m)


def rms_quant_i8(x: torch.Tensor, w: torch.Tensor, eps: float, residual=None, write_y: bool = True, dtype=None):
    M, N = x.shape
    out_dt = x.dtype if dtype is None else dtype
    M_pad = 32 if 0 < M <= 16 else M
    q_out = torch.empty((M_pad, N), device=x.device, dtype=INT8)
    s_out = torch.empty((M,), device=x.device, dtype=torch.float32)
    h = torch.empty_like(x) if residual is not None else x
    y = torch.empty((M, N), device=x.device, dtype=out_dt) if write_y else x
    if M_pad:
        d = residual if residual is not None else x
        _rms_quant_i8_kernel[(M_pad,)](
            x, d, w, h, y, q_out, s_out,
            M, N, x.stride(0), d.stride(0), h.stride(0), y.stride(0), q_out.stride(0), eps,
            ADD=(residual is not None), OFFSET=True, WRITE_Y=write_y,
            BLOCK=triton.next_power_of_2(N), num_warps=8 if N > 2048 else 4,
        )
    qa = QAct(q_out, s_out, M, N, y if write_y else None, out_dt)
    return (h, qa) if residual is not None else qa


class Int8Weight:
    """Drop-in Ampere sm_86+ W8A8 INT8 Tensor Core weight compatible with Flide's Fp8Weight API."""

    def __init__(self, q: torch.Tensor, scale: torch.Tensor, tail: torch.Tensor | None, out_dtype: torch.dtype, bias: torch.Tensor | None = None):
        self.q = q.contiguous()
        self.q_t = self.q.t()
        self.scale = scale.reshape(-1).contiguous()
        self.tail = tail.contiguous() if tail is not None else None
        self.bias = bias.contiguous() if bias is not None else None
        self.out_dtype = out_dtype
        self.n_q = self.q.shape[0]
        self.n_tail = 0 if self.tail is None else self.tail.shape[0]
        self.shape = (self.n_q + self.n_tail, self.q.shape[1])

    @classmethod
    def from_weight(cls, w: torch.Tensor, tail_rows: int = 0, bias: torch.Tensor | None = None) -> "Int8Weight":
        n = w.shape[0] - tail_rows
        q, s = quantize_rows_i8(w[:n])
        return cls(q, s, w[n:].clone() if tail_rows else None, w.dtype, bias=bias)

    def __getitem__(self, rows) -> "Int8Weight":
        if self.tail is not None:
            raise ValueError("a weight with tail rows does not slice")
        idx = torch.arange(self.n_q, device=self.q.device)[rows] if isinstance(rows, slice) else rows
        b = self.bias[idx] if self.bias is not None else None
        return Int8Weight(self.q[idx], self.scale[idx], None, self.out_dtype, bias=b)

    def split(self, n: int) -> tuple["Int8Weight", "Int8Weight"]:
        if self.tail is not None:
            raise ValueError("a weight with tail rows does not split")
        b0 = self.bias[:n] if self.bias is not None else None
        b1 = self.bias[n:] if self.bias is not None else None
        return (
            Int8Weight(self.q[:n], self.scale[:n], None, self.out_dtype, bias=b0),
            Int8Weight(self.q[n:], self.scale[n:], None, self.out_dtype, bias=b1),
        )

    def _run_into(self, x, out: torch.Tensor) -> None:
        if isinstance(x, QAct):
            if x.M == 0:
                return
            y_i32 = torch._int_mm(x.xq, self.q_t)
            dequant_i32_into(y_i32, x.sx, self.scale, out, x.M, bias=self.bias)
            if self.tail is not None:
                torch.mm(x.bf16, self.tail.t(), out=out[:, self.n_q :])
            return
        if x.stride(-1) != 1:
            x = x.contiguous()
        M = x.shape[0]
        if M == 0:
            return
        xq, sx, _ = quantize_tokens_i8(x)
        y_i32 = torch._int_mm(xq, self.q_t)
        dequant_i32_into(y_i32, sx, self.scale, out, M, bias=self.bias)
        if self.tail is not None:
            torch.mm(x, self.tail.t(), out=out[:, self.n_q :])

    def into(self, x, out: torch.Tensor) -> None:
        self._run_into(x, out)

    def __call__(self, x) -> torch.Tensor:
        out = torch.empty((x.shape[0], self.shape[0]), device=x.device, dtype=self.out_dtype)
        self._run_into(x, out)
        return out


def ffn_fused_int8(w: dict, x) -> torch.Tensor:
    gu_w, dn_w = w["gate_up"], w["down"]
    if isinstance(gu_w, Int8Weight) and isinstance(dn_w, Int8Weight) and gu_w.tail is None and dn_w.tail is None:
        if isinstance(x, QAct):
            M, xq, sx = x.M, x.xq, x.sx
        else:
            if x.stride(-1) != 1:
                x = x.contiguous()
            M = x.shape[0]
            if M == 0:
                return torch.empty((0, dn_w.shape[0]), device=x.device, dtype=dn_w.out_dtype)
            xq, sx, _ = quantize_tokens_i8(x)
        if M == 0:
            return torch.empty((0, dn_w.shape[0]), device=x.device, dtype=dn_w.out_dtype)
        y_gu = torch._int_mm(xq, gu_w.q_t)
        q_mid, s_mid = dequant_swiglu_quant_i8(y_gu, sx, gu_w.scale, w["inter"], M)
        y_dn = torch._int_mm(q_mid, dn_w.q_t)
        out = torch.empty((M, dn_w.shape[0]), device=x.device, dtype=dn_w.out_dtype)
        dequant_i32_into(y_dn, s_mid, dn_w.scale, out, M)
        return out
    from flide.backbones.qwen35.ops import swiglu
    from flide.kernels.fp8 import mm
    return mm(swiglu(mm(x, gu_w), w["inter"]), dn_w)


def _quantize_visual_blocks_i8(visual, mode: str) -> None:
    if getattr(visual, "_i8_blocks", None) is not None:
        return
    i8_blocks = []
    for blk in visual.blocks:
        a, mlp = blk.attn, blk.mlp
        entry = {
            "fc1": Int8Weight.from_weight(mlp.linear_fc1.weight.data, bias=mlp.linear_fc1.bias.data if mlp.linear_fc1.bias is not None else None),
            "fc2": Int8Weight.from_weight(mlp.linear_fc2.weight.data, bias=mlp.linear_fc2.bias.data if mlp.linear_fc2.bias is not None else None),
        }
        to_free = [mlp.linear_fc1, mlp.linear_fc2]
        if mode in ("1", "full"):
            entry["qkv"] = Int8Weight.from_weight(a.qkv.weight.data, bias=a.qkv.bias.data if a.qkv.bias is not None else None)
            entry["proj"] = Int8Weight.from_weight(a.proj.weight.data, bias=a.proj.bias.data if a.proj.bias is not None else None)
            to_free.extend([a.qkv, a.proj])
        for mod in to_free:
            mod.weight.data = torch.empty(0, device=mod.weight.device, dtype=mod.weight.dtype)
        i8_blocks.append(entry)
    visual._i8_blocks = i8_blocks
    torch.cuda.empty_cache()


def install_int8_patch() -> None:
    import flide.kernels.fp8 as fp8_mod

    fp8_mod.FP8 = INT8
    fp8_mod.FP8_MAX = INT8_MAX
    fp8_mod.supported = supported_i8
    fp8_mod.quantize_rows = quantize_rows_i8
    fp8_mod.quantize_tokens = quantize_tokens_i8
    fp8_mod.Fp8Weight = Int8Weight

    if OPT_FUSED_FFN:
        import flide.backbones.qwen35.decoder as qdec
        import flide.backbones.qwen35.graphs as qgr
        import flide.backbones.qwen35.ops as qops
        qops.ffn = ffn_fused_int8
        qdec.ffn = ffn_fused_int8
        qgr.ffn = ffn_fused_int8

    if OPT_FUSED_RMS:
        import flide.backbones.qwen35.decoder as qdec
        import flide.backbones.qwen35.ops as qops

        def fused_rms(x, w, eps: float, dtype=None):
            return rms_quant_i8(x, w, eps, residual=None, write_y=True, dtype=dtype)

        def fused_add_rms(h, d, w, eps: float, dtype=None):
            return rms_quant_i8(h, w, eps, residual=d, write_y=True, dtype=dtype)

        qops.rms = fused_rms
        qops.add_rms = fused_add_rms
        qdec.rms = fused_rms
        qdec.add_rms = fused_add_rms

    if OPT_COMPACT_GRAPHS > 0:
        import flide.backbones.qwen35.graphs as qgr
        cap = OPT_COMPACT_GRAPHS
        qgr.SEQUENCE_LADDER = tuple(x for x in qgr.SEQUENCE_LADDER if x <= cap)
        qgr.FLAT_LADDER = tuple(x for x in qgr.FLAT_LADDER if x <= cap)
        qgr.CONT_LADDER = tuple(x for x in qgr.CONT_LADDER if x <= min(cap, 1024))
        qgr.TAIL_LADDER = tuple(x for x in qgr.TAIL_LADDER if x <= min(cap, 512))
        qgr.KMAX = cap
        qgr.BRANCH_TOKENS = cap
        qgr.FLAT_REQUESTS = 16
        orig_init = qgr.RequestGraphs.__init__

        def compact_init(self, bb, *args, **kwargs):
            return orig_init(
                self, bb,
                sequence_ladder=qgr.SEQUENCE_LADDER, width_ladder=qgr.WIDTH_LADDER,
                batch_ladder=qgr.BATCH_LADDER, kmax=qgr.KMAX, branch_tokens=qgr.BRANCH_TOKENS,
                cont_ladder=qgr.CONT_LADDER, tail_ladder=qgr.TAIL_LADDER,
            )

        qgr.RequestGraphs.__init__ = compact_init

    if OPT_INT8_VISION in ("1", "full", "mlp", "graphs"):
        import flide.backbones.qwen35.decoder as qdec
        import flide.backbones.qwen35.vision as qvis
        from flide.kernels import attention as attn_kernel, vision as vk

        if OPT_INT8_VISION in ("1", "full", "mlp"):
            mode = OPT_INT8_VISION
            orig_vg_init = qvis.VisionGraphs.__init__

            def i8_vg_init(self, vlm, *args, **kwargs):
                orig_vg_init(self, vlm, *args, **kwargs)
                _quantize_visual_blocks_i8(self.visual, mode)

            def i8_vg_body(self, pixels, consts):
                pos, cos, sin, meta, R, cfg, segs = consts
                v = self.visual
                pe = v.patch_embed.proj
                n = pixels.shape[0]
                x = F.linear(pixels.reshape(n, -1).to(pe.weight.dtype), pe.weight.reshape(pe.weight.shape[0], -1), pe.bias)
                blocks, i8_blocks = v.blocks, v._i8_blocks
                dt = x.dtype
                od = dt if self.residual32 else None
                if self.residual32:
                    x = x.float()
                h, x = vk.layer_norm(x, blocks[0].norm1.weight, blocks[0].norm1.bias, blocks[0].norm1.eps,
                                     residual=pos.to(x.dtype), out_dtype=od)
                for bi, (blk, bw) in enumerate(zip(blocks, i8_blocks)):
                    a = blk.attn
                    qkv = (bw["qkv"](x) if "qkv" in bw else F.linear(x, a.qkv.weight, a.qkv.bias)).view(n, 3, a.num_heads, -1)
                    q, k = vk.rope(qkv, cos, sin)
                    o = attn_kernel.attention(q, k, qkv[:, 2], k, qkv[:, 2], meta, meta, meta, R, a.scaling, 0, cfg) if segs is None else qvis._segment_attention(q, k, qkv[:, 2], segs, a.scaling)
                    d = bw["proj"](o.view(n, -1)) if "proj" in bw else F.linear(o.view(n, -1), a.proj.weight, a.proj.bias)
                    h, x = vk.layer_norm(h, blk.norm2.weight, blk.norm2.bias, blk.norm2.eps, residual=d, out_dtype=od)
                    d = vit_mlp_fused_int8(bw["fc1"], bw["fc2"], x)
                    if bi + 1 < len(blocks):
                        nxt = blocks[bi + 1].norm1
                        h, x = vk.layer_norm(h, nxt.weight, nxt.bias, nxt.eps, residual=d, out_dtype=od)
                    else:
                        h = h + d
                if not self.residual32:
                    return v.merger(h)
                m = v.merger
                x = h.view(-1, m.hidden_size) if m.use_postshuffle_norm else h
                x = vk.layer_norm(x.contiguous(), m.norm.weight, m.norm.bias, m.norm.eps, out_dtype=dt).view(-1, m.hidden_size)
                return m.linear_fc2(m.act_fn(m.linear_fc1(x)))

            qvis.VisionGraphs.__init__ = i8_vg_init
            qvis.VisionGraphs._body = i8_vg_body

            orig_q35_init = qdec.Qwen35.__init__

            def i8_q35_init(self, *args, **kwargs):
                orig_q35_init(self, *args, **kwargs)
                if self.vlm is not None:
                    _quantize_visual_blocks_i8(self.vlm.visual, mode)

            qdec.Qwen35.__init__ = i8_q35_init

        orig_enc = qdec.Qwen35.encode_vision

        def i8_encode_vision(self, ids, h, visions, graphs=None, host_ids=None):
            if graphs is None and self.vlm is not None and self.device.type == "cuda":
                if getattr(self, "_vision_graphs", None) is None:
                    self._vision_graphs = qvis.VisionGraphs(self.vlm, tf32=self.float32_vision)
                graphs = self._vision_graphs
            return orig_enc(self, ids, h, visions, graphs=graphs, host_ids=host_ids)

        qdec.Qwen35.encode_vision = i8_encode_vision


def main() -> int:
    max_w = float(os.environ.get("UI_GATE_MAX_GPU_WATTS", "0") or "0")
    check_gpu_power_cap(max_w)
    install_int8_patch()
    from flide.cli import main as flide_main
    return int(flide_main() or 0)


if __name__ == "__main__":
    sys.exit(main())
