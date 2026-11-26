"""Unit & integration tests for ui_gate.engines.flide_int8_sm86.

Covers initialization & configuration, CPU-side mocked compute paths,
CUDA sm_86+ Triton kernel compute paths, failure / abstain behavior,
minimal-install packaging/API contract checks, and the install/main wiring
against isolated fake ``flide.*`` modules.

Tests that require ``torch`` + ``triton`` or CUDA sm_86+ are gated via
``tests._flide_gate`` rather than silent class-level skip decorators:

* Install CPU/mocked dependencies with ``pip install -e ".[flide-test]"``
  (enforced fail-closed in CI with ``UI_GATE_REQUIRE_FLIDE_DEPS=1``).
* Enforce GPU Triton kernel execution on Ampere+ hosts with
  ``UI_GATE_REQUIRE_FLIDE_CUDA=1``.
* Any remaining skips emit an explicit ASCII summary to ``stderr`` and
  ``GITHUB_STEP_SUMMARY`` unless ``UI_GATE_SKIP_SUMMARY=0``.
"""
from __future__ import annotations

import ast
import importlib
import os
import subprocess
import sys
import tomllib
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    from _flide_gate import (
        probe_flide_cuda,
        require_flide_cuda_class,
        require_flide_deps_class,
    )
except ImportError:  # pragma: no cover - when invoked as tests.test_flide_engine
    from tests._flide_gate import (
        probe_flide_cuda,
        require_flide_cuda_class,
        require_flide_deps_class,
    )

try:
    import torch
    import triton

    from ui_gate.engines import flide_int8_sm86 as flide_mod
    from ui_gate.engines.flide_int8_sm86 import (
        INT8,
        INT8_MAX,
        Int8Weight,
        QAct,
        check_gpu_power_cap,
        quantize_rows_i8,
        supported_i8,
    )

    HAS_DEPS = True
    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - minimal install without torch/triton
    torch = None
    triton = None
    flide_mod = None
    INT8 = INT8_MAX = Int8Weight = QAct = check_gpu_power_cap = quantize_rows_i8 = supported_i8 = None
    HAS_DEPS = False
    _IMPORT_ERROR = exc


CUDA_OK, _CUDA_DETAIL = probe_flide_cuda(
    has_deps=HAS_DEPS,
    torch_mod=torch,
    flide_mod=flide_mod,
    import_error=_IMPORT_ERROR,
    device=0,
)

_require_flide_deps = require_flide_deps_class(
    has_deps=HAS_DEPS,
    import_error=_IMPORT_ERROR,
    category="flide-engine-deps",
)
_require_flide_cuda = require_flide_cuda_class(
    has_deps=HAS_DEPS,
    cuda_ok=CUDA_OK,
    cuda_detail=_CUDA_DETAIL,
    category="flide-engine-cuda",
)


def _make_fake_flide_modules():
    """Build an isolated fake ``flide`` module tree for install_int8_patch tests."""
    flide = types.ModuleType("flide")
    kernels = types.ModuleType("flide.kernels")
    fp8 = types.ModuleType("flide.kernels.fp8")
    fp8.FP8 = "fp8_sentinel"
    fp8.FP8_MAX = 128.0
    fp8.supported = lambda device: False
    fp8.quantize_rows = lambda w: (w, None)
    fp8.quantize_tokens = lambda x: (x, None, 0)
    fp8.Fp8Weight = "fp8_weight_sentinel"
    attention = types.ModuleType("flide.kernels.attention")
    vk = types.ModuleType("flide.kernels.vision")
    kernels.fp8 = fp8
    kernels.attention = attention
    kernels.vision = vk

    backbones = types.ModuleType("flide.backbones")
    q35 = types.ModuleType("flide.backbones.qwen35")
    decoder = types.ModuleType("flide.backbones.qwen35.decoder")
    graphs = types.ModuleType("flide.backbones.qwen35.graphs")
    ops = types.ModuleType("flide.backbones.qwen35.ops")
    vision = types.ModuleType("flide.backbones.qwen35.vision")
    backbones.qwen35 = q35
    q35.decoder = decoder
    q35.graphs = graphs
    q35.ops = ops
    q35.vision = vision
    flide.kernels = kernels
    flide.backbones = backbones

    graph_state = {"orig_init_kwargs": []}

    class FakeRequestGraphs:
        def __init__(self, bb, *args, **kwargs):
            graph_state["orig_init_kwargs"].append({"bb": bb, "args": args, "kwargs": dict(kwargs)})
            self.bb = bb

    graphs.SEQUENCE_LADDER = (64, 128, 512, 1024, 2048)
    graphs.FLAT_LADDER = (128, 256, 512, 1024, 2048)
    graphs.CONT_LADDER = (64, 128, 512, 1024, 2048)
    graphs.TAIL_LADDER = (256, 512, 1024)
    graphs.KMAX = 32768
    graphs.BRANCH_TOKENS = 16384
    graphs.FLAT_REQUESTS = 64
    graphs.WIDTH_LADDER = (16, 32)
    graphs.BATCH_LADDER = (2, 4)
    graphs.RequestGraphs = FakeRequestGraphs
    graphs.ffn = "graph_ffn_sentinel"
    graphs.rms = "graph_rms_sentinel"

    class FakeQwen35:
        def __init__(self, vlm=None, device="cpu", float32_vision=False):
            self.vlm = vlm
            self.device = types.SimpleNamespace(type=device)
            self.float32_vision = float32_vision

        def encode_vision(self, ids, h, visions, graphs=None, host_ids=None):
            return {"graphs": graphs, "host_ids": host_ids}

    decoder.Qwen35 = FakeQwen35
    decoder.ffn = "decoder_ffn_sentinel"
    decoder.rms = "decoder_rms_sentinel"
    decoder.add_rms = "decoder_add_rms_sentinel"

    ops.ffn = "ops_ffn_sentinel"
    ops.rms = "ops_rms_sentinel"
    ops.add_rms = "ops_add_rms_sentinel"
    ops.swiglu = "ops_swiglu_sentinel"

    class FakeVisionGraphs:
        init_count = 0

        def __init__(self, vlm, *args, **kwargs):
            FakeVisionGraphs.init_count += 1
            self.vlm = vlm
            self.visual = vlm.visual
            self.orig_args = args
            self.orig_kwargs = kwargs

        def _body(self, pixels, consts):
            return "vision_body_sentinel"

    vision.VisionGraphs = FakeVisionGraphs
    vision._segment_attention = "segment_attention_sentinel"

    cli = types.ModuleType("flide.cli")
    cli.main = lambda: 0

    modules = {
        "flide": flide,
        "flide.kernels": kernels,
        "flide.kernels.fp8": fp8,
        "flide.kernels.attention": attention,
        "flide.kernels.vision": vk,
        "flide.backbones": backbones,
        "flide.backbones.qwen35": q35,
        "flide.backbones.qwen35.decoder": decoder,
        "flide.backbones.qwen35.graphs": graphs,
        "flide.backbones.qwen35.ops": ops,
        "flide.backbones.qwen35.vision": vision,
        "flide.cli": cli,
    }
    return modules, graph_state, vision.VisionGraphs


def _make_visual(with_bias=True):
    """Build a fake visual model with blocks matching the expected structure."""
    torch_mod = torch

    class FakeLinear:
        def __init__(self, weight, bias):
            self.weight = weight
            self.bias = bias

    class FakeAttn:
        def __init__(self, n, k):
            self.qkv = FakeLinear(
                torch_mod.randn(3 * k, k), torch_mod.randn(3 * k) if with_bias else None
            )
            self.proj = FakeLinear(
                torch_mod.randn(k, k), torch_mod.randn(k) if with_bias else None
            )
            self.num_heads = 2
            self.scaling = 0.5

    class FakeMlp:
        def __init__(self, n, k):
            self.linear_fc1 = FakeLinear(
                torch_mod.randn(n, k), torch_mod.randn(n) if with_bias else None
            )
            self.linear_fc2 = FakeLinear(
                torch_mod.randn(k, n), torch_mod.randn(k) if with_bias else None
            )

    class FakeBlock:
        def __init__(self, n, k):
            self.attn = FakeAttn(n, k)
            self.mlp = FakeMlp(n, k)

    class FakeVisual:
        def __init__(self):
            self.blocks = [FakeBlock(16, 8), FakeBlock(16, 8)]

    return FakeVisual()


@_require_flide_deps
class TestModuleConstants(unittest.TestCase):
    def test_module_constants_exist(self):
        self.assertIs(flide_mod.INT8, torch.int8)
        self.assertEqual(flide_mod.INT8_MAX, 127.0)

    def test_env_var_flags(self):
        self.assertIsInstance(flide_mod.OPT_V2, bool)
        self.assertIsInstance(flide_mod.OPT_FUSED_FFN, bool)
        self.assertIsInstance(flide_mod.OPT_FUSED_RMS, bool)
        self.assertIsInstance(flide_mod.OPT_INT8_VISION, str)
        self.assertIn(flide_mod.OPT_INT8_VISION, ("0", "1", "graphs", "mlp", "full"))
        self.assertIsInstance(flide_mod.OPT_COMPACT_GRAPHS, int)

    def test_env_var_flags_reloaded(self):
        env = {
            "FLIDE_OPT_V2": "0",
            "FLIDE_FUSED_FFN": "0",
            "FLIDE_FUSED_RMS": "0",
            "FLIDE_INT8_VISION": "full",
            "FLIDE_COMPACT_GRAPHS": "2048",
        }
        original = (
            flide_mod.OPT_V2,
            flide_mod.OPT_FUSED_FFN,
            flide_mod.OPT_FUSED_RMS,
            flide_mod.OPT_INT8_VISION,
            flide_mod.OPT_COMPACT_GRAPHS,
        )
        try:
            with mock.patch.dict(os.environ, env):
                importlib.reload(flide_mod)
                self.assertFalse(flide_mod.OPT_V2)
                self.assertFalse(flide_mod.OPT_FUSED_FFN)
                self.assertFalse(flide_mod.OPT_FUSED_RMS)
                self.assertEqual(flide_mod.OPT_INT8_VISION, "full")
                self.assertEqual(flide_mod.OPT_COMPACT_GRAPHS, 2048)
        finally:
            importlib.reload(flide_mod)  # restore original env
        self.assertEqual(
            (
                flide_mod.OPT_V2,
                flide_mod.OPT_FUSED_FFN,
                flide_mod.OPT_FUSED_RMS,
                flide_mod.OPT_INT8_VISION,
                flide_mod.OPT_COMPACT_GRAPHS,
            ),
            original,
        )


@_require_flide_deps
class TestSupportedI8(unittest.TestCase):
    def test_false_when_cuda_unavailable(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            self.assertFalse(flide_mod.supported_i8(0))

    def test_false_below_8_0(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(7, 5)
        ):
            self.assertFalse(flide_mod.supported_i8(0))

    def test_true_for_8_0(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(8, 0)
        ):
            self.assertTrue(flide_mod.supported_i8(0))

    def test_true_for_8_6(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(8, 6)
        ):
            self.assertTrue(flide_mod.supported_i8(0))


@_require_flide_deps
class TestQAct(unittest.TestCase):
    def test_init(self):
        xq = torch.zeros((8, 16), dtype=flide_mod.INT8)
        sx = torch.zeros((4,), dtype=torch.float32)
        bf16 = torch.randn((4, 16), dtype=torch.bfloat16)
        qa = flide_mod.QAct(xq, sx, 4, 16, bf16, torch.bfloat16)
        self.assertEqual(qa.shape, (4, 16))
        self.assertEqual(qa.device, xq.device)
        self.assertIs(qa.dtype, torch.bfloat16)
        self.assertIs(qa.bf16, bf16)
        self.assertIs(qa.xq, xq)
        self.assertIs(qa.sx, sx)
        self.assertEqual(qa.M, 4)
        self.assertEqual(qa.K, 16)

    def test_index_select_with_bf16(self):
        bf16 = torch.randn((8, 16), dtype=torch.bfloat16)
        qa = flide_mod.QAct(
            torch.zeros((8, 16), dtype=flide_mod.INT8),
            torch.zeros((8,), dtype=torch.float32),
            8,
            16,
            bf16,
            torch.bfloat16,
        )
        idx = torch.tensor([0, 2, 7])
        out = qa.index_select(0, idx)
        self.assertTrue(torch.equal(out, bf16.index_select(0, idx)))

    def test_index_select_without_bf16_raises(self):
        qa = flide_mod.QAct(
            torch.zeros((4, 16), dtype=flide_mod.INT8),
            torch.zeros((4,), dtype=torch.float32),
            4,
            16,
            None,
            torch.bfloat16,
        )
        with self.assertRaises(RuntimeError):
            qa.index_select(0, torch.tensor([0, 1]))


@_require_flide_deps
class TestInt8WeightCPU(unittest.TestCase):
    def _make_weight(self, n=24, k=16, tail_rows=0, with_bias=False, dtype=None):
        dt = torch.float32 if dtype is None else dtype
        w = torch.randn(n, k, dtype=dt)
        bias = torch.randn(n, dtype=dt) if with_bias else None
        return w, bias

    def test_init_q_t_scale_tail(self):
        w, _ = self._make_weight(24, 16)
        q, s = flide_mod.quantize_rows_i8(w)
        iw = flide_mod.Int8Weight(q, s, None, torch.float32)
        self.assertEqual(iw.n_q, 24)
        self.assertEqual(iw.n_tail, 0)
        self.assertEqual(iw.shape, (24, 16))
        self.assertTrue(iw.q.is_contiguous())
        self.assertTrue(iw.scale.is_contiguous())
        self.assertEqual(iw.q_t.shape, (16, 24))
        self.assertIsNone(iw.tail)
        self.assertIsNone(iw.bias)

    def test_from_weight_without_bias_without_tail(self):
        w, _ = self._make_weight(24, 16)
        iw = flide_mod.Int8Weight.from_weight(w)
        self.assertEqual(iw.n_q, 24)
        self.assertEqual(iw.n_tail, 0)
        self.assertEqual(iw.shape, (24, 16))
        self.assertIsNone(iw.tail)
        self.assertIsNone(iw.bias)
        self.assertTrue(iw.q.is_contiguous())
        self.assertTrue(iw.scale.is_contiguous())

    def test_from_weight_with_bias(self):
        w, bias = self._make_weight(24, 16, with_bias=True)
        iw = flide_mod.Int8Weight.from_weight(w, bias=bias)
        self.assertIsNotNone(iw.bias)
        self.assertEqual(iw.bias.shape, (24,))
        self.assertTrue(iw.bias.is_contiguous())
        self.assertTrue(torch.allclose(iw.bias, bias))

    def test_from_weight_tail_rows_clones_tail(self):
        w, _ = self._make_weight(24, 16)
        tail_slice = w[20:].clone()
        iw = flide_mod.Int8Weight.from_weight(w, tail_rows=4)
        self.assertEqual(iw.n_q, 20)
        self.assertEqual(iw.n_tail, 4)
        self.assertEqual(iw.shape, (24, 16))
        self.assertTrue(iw.tail.is_contiguous())
        self.assertTrue(torch.allclose(iw.tail, tail_slice))
        # clone: mutating the source must not affect the stored tail
        w[20:] = 123.0
        self.assertTrue(torch.allclose(iw.tail, tail_slice))
        # quantized head covers rows [0, 20)
        self.assertEqual(iw.q.shape, (20, 16))
        self.assertEqual(iw.scale.shape, (20,))

    def test_getitem_slice_and_tensor_index(self):
        w, _ = self._make_weight(24, 16)
        iw = flide_mod.Int8Weight.from_weight(w)
        part = iw[2:5]
        self.assertEqual(part.q.shape, (3, 16))
        self.assertEqual(part.n_q, 3)
        self.assertEqual(part.scale.shape, (3,))
        self.assertTrue(part.q.is_contiguous())

        idx = torch.tensor([0, 1, 2])
        part2 = iw[idx]
        self.assertEqual(part2.q.shape, (3, 16))
        self.assertTrue(torch.allclose(part2.q, iw.q[idx]))

        with_bias = flide_mod.Int8Weight.from_weight(w, bias=torch.arange(24, dtype=torch.float32))
        part_bias = with_bias[slice(2, 5)]
        self.assertTrue(torch.allclose(part_bias.bias, torch.tensor([2.0, 3.0, 4.0])))

    def test_getitem_with_tail_raises(self):
        w, _ = self._make_weight(24, 16)
        iw = flide_mod.Int8Weight.from_weight(w, tail_rows=4)
        with self.assertRaises(ValueError):
            iw[0:4]

    def test_split_without_tail(self):
        w, _ = self._make_weight(24, 16)
        iw = flide_mod.Int8Weight.from_weight(w)
        a, b = iw.split(10)
        self.assertEqual(a.shape, (10, 16))
        self.assertEqual(b.shape, (14, 16))
        self.assertTrue(torch.allclose(a.q, iw.q[:10]))
        self.assertTrue(torch.allclose(b.q, iw.q[10:]))

    def test_split_with_bias_and_tail(self):
        w, _ = self._make_weight(24, 16)
        iw = flide_mod.Int8Weight.from_weight(w, bias=torch.arange(24, dtype=torch.float32))
        a, b = iw.split(10)
        self.assertTrue(torch.allclose(a.bias, torch.arange(10, dtype=torch.float32)))
        self.assertTrue(torch.allclose(b.bias, torch.arange(10, 24, dtype=torch.float32)))
        iw_tail = flide_mod.Int8Weight.from_weight(w, tail_rows=2)
        with self.assertRaises(ValueError):
            iw_tail.split(10)

    def test_call_cpu_mocked(self):
        w, _ = self._make_weight(32, 16, with_bias=True)
        bias = torch.ones(32)
        iw = flide_mod.Int8Weight.from_weight(w, bias=bias)
        x = torch.randn(4, 16)

        captured = {}

        def fake_quant(xin):
            M, K = xin.shape
            captured["quant_shape"] = (M, K)
            return torch.zeros((M, K), dtype=flide_mod.INT8), torch.ones((M,), dtype=torch.float32), M

        def fake_dequant(y_i32, sx, sw, out, M, bias=None):
            n = sw.numel()
            out[:, :n] = 0.75
            captured["dequant_bias"] = bias
            captured["out_shape"] = (out.shape[0], n)

        with mock.patch.object(flide_mod, "quantize_tokens_i8", fake_quant), mock.patch.object(
            flide_mod, "dequant_i32_into", fake_dequant
        ):
            out = iw(x)
        self.assertEqual(out.shape, (4, 32))
        self.assertTrue(torch.allclose(out, torch.full((4, 32), 0.75)))
        self.assertTrue(torch.allclose(captured["dequant_bias"], bias))
        self.assertEqual(captured["quant_shape"], (4, 16))

    def test_call_with_tail_cpu_mocked(self):
        w, _ = self._make_weight(32, 16)
        tail_slice = w[28:].clone()
        iw = flide_mod.Int8Weight.from_weight(w, tail_rows=4)
        x = torch.randn(4, 16)

        def fake_quant(xin):
            M, K = xin.shape
            return torch.zeros((M, K), dtype=flide_mod.INT8), torch.ones((M,), dtype=torch.float32), M

        def fake_dequant(y_i32, sx, sw, out, M, bias=None):
            n = sw.numel()
            out[:, :n] = 0.25

        with mock.patch.object(flide_mod, "quantize_tokens_i8", fake_quant), mock.patch.object(
            flide_mod, "dequant_i32_into", fake_dequant
        ):
            out = iw(x)
        self.assertEqual(out.shape, (4, 32))
        self.assertTrue(torch.allclose(out[:, :28], torch.full((4, 28), 0.25)))
        self.assertTrue(torch.allclose(out[:, 28:], x @ tail_slice.t(), atol=1e-5))

    def test_into_qact_cpu_mocked_with_tail(self):
        w, _ = self._make_weight(32, 16, tail_rows=4, dtype=torch.bfloat16)
        w = w.bfloat16()
        tail_slice = w[28:].clone()
        iw = flide_mod.Int8Weight.from_weight(w, tail_rows=4)
        bf16 = torch.randn((4, 16), dtype=torch.bfloat16)
        qa = flide_mod.QAct(
            torch.zeros((32, 16), dtype=flide_mod.INT8),
            torch.ones((4,), dtype=torch.float32),
            4,
            16,
            bf16,
            torch.bfloat16,
        )
        out = torch.empty((4, 32), dtype=torch.bfloat16)

        def fake_dequant(y_i32, sx, sw, out_, M, bias=None):
            n = sw.numel()
            out_[:, :n] = 0.5

        with mock.patch.object(flide_mod, "dequant_i32_into", fake_dequant):
            iw.into(qa, out)
        self.assertTrue(torch.allclose(out[:, :28], torch.full((4, 28), 0.5, dtype=torch.bfloat16), atol=1e-2))
        tail_ref = bf16.float() @ tail_slice.float().t()
        self.assertTrue(torch.allclose(out[:, 28:].float(), tail_ref, atol=0.2))

    def test_into_non_contiguous_cpu_mocked(self):
        w, _ = self._make_weight(32, 16)
        iw = flide_mod.Int8Weight.from_weight(w)
        big = torch.randn(4, 32)
        x = big[:, ::2]  # shape (4, 16) with last-dim stride 2
        self.assertNotEqual(x.stride(-1), 1)

        def fake_quant(xin):
            self.assertEqual(xin.stride(-1), 1)  # re-contiguized before quant
            M, K = xin.shape
            return torch.zeros((M, K), dtype=flide_mod.INT8), torch.ones((M,), dtype=torch.float32), M

        def fake_dequant(y_i32, sx, sw, out, M, bias=None):
            out[:, : sw.numel()] = 1.0

        with mock.patch.object(flide_mod, "quantize_tokens_i8", fake_quant), mock.patch.object(
            flide_mod, "dequant_i32_into", fake_dequant
        ):
            out = torch.empty((4, 32), dtype=torch.float32)
            iw.into(x, out)
        self.assertTrue(torch.allclose(out, torch.ones((4, 32))))

    def test_call_length_mismatch_bias(self):
        # bias with length == n_q must land on the quantized region only
        w, _ = self._make_weight(32, 16)
        bias = torch.arange(32, dtype=torch.float32)
        iw = flide_mod.Int8Weight.from_weight(w, bias=bias)

        def fake_quant(xin):
            M, K = xin.shape
            return torch.zeros((M, K), dtype=flide_mod.INT8), torch.ones((M,), dtype=torch.float32), M

        seen = {}

        def fake_dequant(y_i32, sx, sw, out, M, bias=None):
            seen["bias"] = bias
            out[:, : sw.numel()] = 0.0

        with mock.patch.object(flide_mod, "quantize_tokens_i8", fake_quant), mock.patch.object(
            flide_mod, "dequant_i32_into", fake_dequant
        ):
            iw(torch.randn(2, 16))
        self.assertTrue(torch.allclose(seen["bias"], bias))


@_require_flide_deps
class TestQuantizeRowsI8(unittest.TestCase):
    def test_float32_reconstruction_accuracy(self):
        torch.manual_seed(0)
        w = torch.randn(64, 128)
        w_orig = w.clone()
        q, s = flide_mod.quantize_rows_i8(w)
        self.assertEqual(q.shape, (64, 128))
        self.assertEqual(s.shape, (64, 1))
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(s.dtype, torch.float32)
        recon = q.float() * s
        err = (recon - w_orig).abs().max().item()
        self.assertLessEqual(err, s.max().item())

    def test_bfloat16_reconstruction_accuracy(self):
        torch.manual_seed(1)
        w = torch.randn(32, 64, dtype=torch.bfloat16)
        w_orig = w.clone()
        q, s = flide_mod.quantize_rows_i8(w)
        self.assertEqual(q.shape, (32, 64))
        recon = q.float() * s
        err = (recon - w_orig.float()).abs().max().item()
        self.assertLessEqual(err, s.max().item() * 2)

    def test_non_contiguous_input(self):
        torch.manual_seed(2)
        base = torch.randn(64, 256)
        w = base[::2, ::2]
        self.assertFalse(w.is_contiguous())
        w_orig = w.clone()
        q, s = flide_mod.quantize_rows_i8(w)
        self.assertEqual(q.shape, (32, 128))
        self.assertTrue(q.is_contiguous())
        self.assertTrue(s.is_contiguous())
        recon = q.float() * s
        self.assertLessEqual((recon - w_orig.float()).abs().max().item(), s.max().item())

    def test_int8_range(self):
        torch.manual_seed(3)
        w = torch.randn(64, 128) * 100
        q, _ = flide_mod.quantize_rows_i8(w)
        self.assertLessEqual(q.abs().max().item(), 127.0)

    def test_all_zero_row_stability(self):
        w = torch.zeros(4, 32)
        q, s = flide_mod.quantize_rows_i8(w)
        self.assertTrue(torch.all(q == 0))
        self.assertTrue(torch.isfinite(s).all())
        self.assertTrue((s > 0).all())


@_require_flide_deps
class TestCheckGpuPowerCap(unittest.TestCase):
    def test_zero_max_watts_abstains(self):
        with mock.patch("subprocess.check_output") as mock_out:
            flide_mod.check_gpu_power_cap(0)
            mock_out.assert_not_called()

    def test_negative_max_watts_abstains(self):
        with mock.patch("subprocess.check_output") as mock_out:
            flide_mod.check_gpu_power_cap(-1)
            mock_out.assert_not_called()

    def test_limits_within_cap_pass(self):
        fake_output = "0,250.0\n1,180.5\n"
        with mock.patch("subprocess.check_output", return_value=fake_output):
            flide_mod.check_gpu_power_cap(250.5)  # 250 <= 251.0 and 180.5 <= 251.0

    def test_limit_exceeding_cap_raises(self):
        fake_output = "0,500.0\n"
        with mock.patch("subprocess.check_output", return_value=fake_output):
            with self.assertRaises(RuntimeError) as ctx:
                flide_mod.check_gpu_power_cap(100)
        msg = str(ctx.exception)
        self.assertIn("GPU 0", msg)
        self.assertIn("UI_GATE_MAX_GPU_WATTS", msg)

    def test_boundary_limit_passes(self):
        # limit exactly at max_watts + 0.5 is inclusive
        with mock.patch("subprocess.check_output", return_value="0,100.5\n"):
            flide_mod.check_gpu_power_cap(100.0)

    def test_nvidia_smi_failure_propagates(self):
        err = subprocess.CalledProcessError(1, ["nvidia-smi"])
        with mock.patch("subprocess.check_output", side_effect=err):
            with self.assertRaises(subprocess.CalledProcessError):
                flide_mod.check_gpu_power_cap(100)


@_require_flide_deps
class TestMain(unittest.TestCase):
    def _run_main(self, env, flide_main_result, check_side_effect=None):
        fake_cli = types.ModuleType("flide.cli")
        fake_cli.main = lambda: flide_main_result
        with mock.patch.dict(os.environ, env), mock.patch.object(
            flide_mod, "check_gpu_power_cap", side_effect=check_side_effect
        ) as check_mock, mock.patch.object(flide_mod, "install_int8_patch") as install_mock, mock.patch.dict(
            sys.modules, {"flide.cli": fake_cli, "flide": types.ModuleType("flide")}
        ):
            rc = flide_mod.main()
        return rc, check_mock, install_mock

    def test_main_defaults_to_zero_and_none_to_zero(self):
        rc, check_mock, install_mock = self._run_main({}, None)
        self.assertEqual(rc, 0)
        check_mock.assert_called_once_with(0.0)
        install_mock.assert_called_once()

    def test_main_reads_env_var(self):
        rc, check_mock, install_mock = self._run_main({"UI_GATE_MAX_GPU_WATTS": "250"}, None)
        self.assertEqual(rc, 0)
        check_mock.assert_called_once_with(250.0)

    def test_main_propagates_nonzero_exit_code(self):
        rc, check_mock, install_mock = self._run_main({}, 3)
        self.assertEqual(rc, 3)

    def test_main_aborts_before_install_on_power_cap_failure(self):
        err = RuntimeError("GPU 0 enforced power limit 500.0W exceeds UI_GATE_MAX_GPU_WATTS=100.0W")
        fake_cli = types.ModuleType("flide.cli")
        fake_cli.main = lambda: 0
        with mock.patch.dict(os.environ, {}), mock.patch.object(
            flide_mod, "check_gpu_power_cap", side_effect=err
        ), mock.patch.object(flide_mod, "install_int8_patch") as install_mock, mock.patch.dict(
            sys.modules, {"flide.cli": fake_cli, "flide": types.ModuleType("flide")}
        ):
            with self.assertRaises(RuntimeError):
                flide_mod.main()
        install_mock.assert_not_called()


@_require_flide_deps
class TestQuantizeVisualBlocksI8(unittest.TestCase):
    def test_mlp_mode_quantizes_fc1_fc2_only(self):
        visual = _make_visual(with_bias=True)
        with mock.patch.object(torch.cuda, "empty_cache"):
            flide_mod._quantize_visual_blocks_i8(visual, "mlp")
        self.assertIsNotNone(visual._i8_blocks)
        self.assertEqual(len(visual._i8_blocks), 2)
        for entry in visual._i8_blocks:
            self.assertIn("fc1", entry)
            self.assertIn("fc2", entry)
            self.assertNotIn("qkv", entry)
            self.assertNotIn("proj", entry)
            self.assertEqual(entry["fc1"].shape[0], 16)
            self.assertEqual(entry["fc1"].out_dtype, torch.float32)
            self.assertTrue(entry["fc1"].q.is_contiguous())
            # weights emptied after quantization
            self.assertEqual(entry["fc1"].q.numel(), 16 * 8)
        self.assertEqual(visual.blocks[0].mlp.linear_fc1.weight.data.numel(), 0)
        self.assertEqual(visual.blocks[0].mlp.linear_fc2.weight.data.numel(), 0)
        self.assertGreater(visual.blocks[0].attn.qkv.weight.data.numel(), 0)
        self.assertGreater(visual.blocks[0].attn.proj.weight.data.numel(), 0)

    def test_full_mode_quantizes_qkv_proj_too(self):
        visual = _make_visual(with_bias=True)
        with mock.patch.object(torch.cuda, "empty_cache"):
            flide_mod._quantize_visual_blocks_i8(visual, "full")
        for entry in visual._i8_blocks:
            self.assertIn("fc1", entry)
            self.assertIn("fc2", entry)
            self.assertIn("qkv", entry)
            self.assertIn("proj", entry)
        self.assertLess(visual.blocks[0].attn.qkv.weight.data.numel(), 1)
        self.assertLess(visual.blocks[0].attn.proj.weight.data.numel(), 1)

    def test_idempotent_second_call_abstains(self):
        visual = _make_visual(with_bias=True)
        with mock.patch.object(torch.cuda, "empty_cache"):
            flide_mod._quantize_visual_blocks_i8(visual, "mlp")
            blocks = visual._i8_blocks
            first_ptr = visual.blocks[0].mlp.linear_fc1.weight.data.data_ptr()
            flide_mod._quantize_visual_blocks_i8(visual, "mlp")
            self.assertIs(visual._i8_blocks, blocks)
            self.assertEqual(visual.blocks[0].mlp.linear_fc1.weight.data.data_ptr(), first_ptr)

    def test_mode_1_alias_and_no_bias_blocks(self):
        visual = _make_visual(with_bias=False)
        with mock.patch.object(torch.cuda, "empty_cache"):
            flide_mod._quantize_visual_blocks_i8(visual, "1")
        self.assertEqual(len(visual._i8_blocks), 2)
        for entry in visual._i8_blocks:
            for key in ("fc1", "fc2", "qkv", "proj"):
                self.assertIn(key, entry)
                self.assertIsNone(entry[key].bias)
        self.assertEqual(visual.blocks[0].attn.qkv.weight.data.numel(), 0)
        self.assertEqual(visual.blocks[0].attn.proj.weight.data.numel(), 0)


@_require_flide_deps
class TestInstallInt8Patch(unittest.TestCase):
    def test_fp8_patching(self):
        modules, _, _ = _make_fake_flide_modules()
        with mock.patch.dict(sys.modules, modules):
            flide_mod.install_int8_patch()
            fp8 = sys.modules["flide.kernels.fp8"]
            self.assertIs(fp8.FP8, torch.int8)
            self.assertEqual(fp8.FP8_MAX, 127.0)
            self.assertIs(fp8.supported, flide_mod.supported_i8)
            self.assertIs(fp8.quantize_rows, flide_mod.quantize_rows_i8)
            self.assertIs(fp8.quantize_tokens, flide_mod.quantize_tokens_i8)
            self.assertIs(fp8.Fp8Weight, flide_mod.Int8Weight)

    def test_fused_ffn_on_and_off(self):
        for on in (True, False):
            modules, _, _ = _make_fake_flide_modules()
            with mock.patch.object(flide_mod, "OPT_FUSED_FFN", on), mock.patch.dict(sys.modules, modules):
                flide_mod.install_int8_patch()
                qops = sys.modules["flide.backbones.qwen35.ops"]
                qdec = sys.modules["flide.backbones.qwen35.decoder"]
                qgr = sys.modules["flide.backbones.qwen35.graphs"]
                if on:
                    self.assertIs(qops.ffn, flide_mod.ffn_fused_int8)
                    self.assertIs(qdec.ffn, flide_mod.ffn_fused_int8)
                    self.assertIs(qgr.ffn, flide_mod.ffn_fused_int8)
                else:
                    self.assertEqual(qops.ffn, "ops_ffn_sentinel")
                    self.assertEqual(qdec.ffn, "decoder_ffn_sentinel")
                    self.assertEqual(qgr.ffn, "graph_ffn_sentinel")

    def test_fused_rms_on_and_off(self):
        for on in (True, False):
            modules, _, _ = _make_fake_flide_modules()
            with mock.patch.object(flide_mod, "OPT_FUSED_RMS", on), mock.patch.dict(sys.modules, modules):
                flide_mod.install_int8_patch()
                qops = sys.modules["flide.backbones.qwen35.ops"]
                qdec = sys.modules["flide.backbones.qwen35.decoder"]
                if on:
                    self.assertNotEqual(qops.rms, "ops_rms_sentinel")
                    self.assertNotEqual(qdec.rms, "decoder_rms_sentinel")
                    self.assertNotEqual(qops.add_rms, "ops_add_rms_sentinel")
                    self.assertNotEqual(qdec.add_rms, "decoder_add_rms_sentinel")
                    # fused_rms wiring: residual=None, write_y=True, dtype passthrough
                    captured = {}

                    def fake_rms(x, w, eps, residual=None, write_y=False, dtype=None):
                        captured["call"] = (x, w, eps, residual, write_y, dtype)
                        return "rms_sentinel"

                    with mock.patch.object(flide_mod, "rms_quant_i8", fake_rms):
                        out = qops.rms("x", "w", 1e-6, dtype=torch.bfloat16)
                        self.assertEqual(out, "rms_sentinel")
                        self.assertEqual(captured["call"], ("x", "w", 1e-6, None, True, torch.bfloat16))
                        out2 = qops.add_rms("h", "d", "w2", 1e-5, dtype=torch.float32)
                        self.assertEqual(captured["call"], ("h", "w2", 1e-5, "d", True, torch.float32))
                        self.assertEqual(out2, "rms_sentinel")
                else:
                    self.assertEqual(qops.rms, "ops_rms_sentinel")
                    self.assertEqual(qdec.rms, "decoder_rms_sentinel")
                    self.assertEqual(qops.add_rms, "ops_add_rms_sentinel")
                    self.assertEqual(qdec.add_rms, "decoder_add_rms_sentinel")

    def test_compact_graphs_off_leaves_unchanged(self):
        modules, _, _ = _make_fake_flide_modules()
        with mock.patch.object(flide_mod, "OPT_COMPACT_GRAPHS", 0), mock.patch.dict(sys.modules, modules):
            flide_mod.install_int8_patch()
            qgr = sys.modules["flide.backbones.qwen35.graphs"]
            self.assertEqual(qgr.SEQUENCE_LADDER, (64, 128, 512, 1024, 2048))
            self.assertEqual(qgr.FLAT_LADDER, (128, 256, 512, 1024, 2048))
            self.assertEqual(qgr.CONT_LADDER, (64, 128, 512, 1024, 2048))
            self.assertEqual(qgr.TAIL_LADDER, (256, 512, 1024))
            self.assertEqual(qgr.KMAX, 32768)
            self.assertEqual(qgr.BRANCH_TOKENS, 16384)
            self.assertEqual(qgr.FLAT_REQUESTS, 64)

    def test_compact_graphs_on_clamps_ladders_and_kmax(self):
        modules, graph_state, _ = _make_fake_flide_modules()
        with mock.patch.object(flide_mod, "OPT_COMPACT_GRAPHS", 512), mock.patch.dict(sys.modules, modules):
            flide_mod.install_int8_patch()
            qgr = sys.modules["flide.backbones.qwen35.graphs"]
            self.assertEqual(qgr.SEQUENCE_LADDER, (64, 128, 512))
            self.assertEqual(qgr.FLAT_LADDER, (128, 256, 512))
            self.assertEqual(qgr.CONT_LADDER, (64, 128, 512))  # capped at min(512, 1024)=512
            self.assertEqual(qgr.TAIL_LADDER, (256, 512))  # capped at min(512, 512)=512
            self.assertEqual(qgr.KMAX, 512)
            self.assertEqual(qgr.BRANCH_TOKENS, 512)
            self.assertEqual(qgr.FLAT_REQUESTS, 16)

            # RequestGraphs.__init__ is wrapped and forwards the clamped values
            graph_state["orig_init_kwargs"] = []

            inst = qgr.RequestGraphs("BB")
            self.assertEqual(len(graph_state["orig_init_kwargs"]), 1)
            captured = graph_state["orig_init_kwargs"][0]
            self.assertEqual(captured["bb"], "BB")
            self.assertEqual(captured["kwargs"]["sequence_ladder"], (64, 128, 512))
            self.assertEqual(captured["kwargs"]["width_ladder"], (16, 32))
            self.assertEqual(captured["kwargs"]["batch_ladder"], (2, 4))
            self.assertEqual(captured["kwargs"]["kmax"], 512)
            self.assertEqual(captured["kwargs"]["branch_tokens"], 512)
            self.assertEqual(captured["kwargs"]["cont_ladder"], (64, 128, 512))
            self.assertEqual(captured["kwargs"]["tail_ladder"], (256, 512))

    def test_int8_vision_off_patches_nothing(self):
        modules, _, _ = _make_fake_flide_modules()
        with mock.patch.object(flide_mod, "OPT_INT8_VISION", "0"), mock.patch.dict(sys.modules, modules):
            original_qvis_init = sys.modules["flide.backbones.qwen35.vision"].VisionGraphs.__init__
            original_qdec_init = sys.modules["flide.backbones.qwen35.decoder"].Qwen35.__init__
            original_qdec_enc = sys.modules["flide.backbones.qwen35.decoder"].Qwen35.encode_vision
            flide_mod.install_int8_patch()
            qvis = sys.modules["flide.backbones.qwen35.vision"]
            qdec = sys.modules["flide.backbones.qwen35.decoder"]
            self.assertIs(qvis.VisionGraphs.__init__, original_qvis_init)
            self.assertIs(qdec.Qwen35.__init__, original_qdec_init)
            self.assertIs(qdec.Qwen35.encode_vision, original_qdec_enc)

    def test_int8_vision_graphs_mode_patches_encode_vision_only(self):
        modules, _, _ = _make_fake_flide_modules()
        with mock.patch.object(flide_mod, "OPT_INT8_VISION", "graphs"), mock.patch.dict(sys.modules, modules):
            original_qdec_init = sys.modules["flide.backbones.qwen35.decoder"].Qwen35.__init__
            original_enc = sys.modules["flide.backbones.qwen35.decoder"].Qwen35.encode_vision
            flide_mod.install_int8_patch()
            qdec = sys.modules["flide.backbones.qwen35.decoder"]
            self.assertIs(qdec.Qwen35.__init__, original_qdec_init)  # not wrapped
            self.assertIsNot(qdec.Qwen35.encode_vision, original_enc)  # wrapped

    def test_int8_vision_mlp_and_full_patch_and_quantize(self):
        for mode in ("mlp", "full"):
            modules, graph_state, _ = _make_fake_flide_modules()
            with mock.patch.object(flide_mod, "OPT_INT8_VISION", mode), mock.patch.dict(sys.modules, modules):
                original_qvis_init = sys.modules["flide.backbones.qwen35.vision"].VisionGraphs.__init__
                original_qdec_init = sys.modules["flide.backbones.qwen35.decoder"].Qwen35.__init__
                original_qvis_body = sys.modules["flide.backbones.qwen35.vision"].VisionGraphs._body
                flide_mod.install_int8_patch()
                qvis = sys.modules["flide.backbones.qwen35.vision"]
                qdec = sys.modules["flide.backbones.qwen35.decoder"]
                self.assertIsNot(qvis.VisionGraphs.__init__, original_qvis_init)
                self.assertIsNot(qvis.VisionGraphs._body, original_qvis_body)
                self.assertIsNot(qdec.Qwen35.__init__, original_qdec_init)

                visual = _make_visual(with_bias=True)
                vlm = types.SimpleNamespace(visual=visual)
                qvis.VisionGraphs.init_count = 0
                with mock.patch.object(torch.cuda, "empty_cache"):
                    graph = qvis.VisionGraphs(vlm)
                self.assertIsInstance(visual._i8_blocks, list)
                self.assertEqual(len(visual._i8_blocks), 2)
                entry = visual._i8_blocks[0]
                self.assertIn("fc1", entry)
                self.assertIn("fc2", entry)
                if mode == "full":
                    self.assertIn("qkv", entry)
                    self.assertIn("proj", entry)
                else:
                    self.assertNotIn("qkv", entry)
                    self.assertNotIn("proj", entry)
                # Qwen35.__init__ quantizes vlm.visual when vlm is present, abstains when vlm is None
                qdec_no_vlm = qdec.Qwen35(vlm=None)
                self.assertIsNone(qdec_no_vlm.vlm)
                visual2 = _make_visual(with_bias=True)
                with mock.patch.object(torch.cuda, "empty_cache"):
                    qdec_with_vlm = qdec.Qwen35(vlm=types.SimpleNamespace(visual=visual2))
                self.assertIsNotNone(qdec_with_vlm.vlm.visual._i8_blocks)
                self.assertEqual(len(qdec_with_vlm.vlm.visual._i8_blocks), 2)

    def test_i8_encode_vision_cuda_vs_cpu(self):
        modules, _, _ = _make_fake_flide_modules()
        with mock.patch.object(flide_mod, "OPT_INT8_VISION", "graphs"), mock.patch.dict(sys.modules, modules):
            flide_mod.install_int8_patch()
            qdec = sys.modules["flide.backbones.qwen35.decoder"]
            qvis = sys.modules["flide.backbones.qwen35.vision"]

            FakeQwen = qdec.Qwen35

            def make_engine(device_type, vlm):
                return FakeQwen(vlm=vlm, device=device_type, float32_vision=True)

            qvis.VisionGraphs.init_count = 0

            # graphs provided: passed through unchanged
            inst = make_engine("cuda", types.SimpleNamespace(visual=_make_visual(with_bias=True)))
            sentinel = object()
            out = inst.encode_vision(1, 2, 3, graphs=sentinel)
            self.assertEqual(out["graphs"], sentinel)

            # graphs=None with CPU device: no VisionGraphs created
            inst_cpu = make_engine("cpu", types.SimpleNamespace(visual=_make_visual(with_bias=True)))
            out_cpu = inst_cpu.encode_vision(1, 2, 3)
            self.assertIsNone(out_cpu["graphs"])

            # graphs=None with CUDA device and vlm=None: no VisionGraphs created
            inst_no_vlm = make_engine("cuda", None)
            out_novlm = inst_no_vlm.encode_vision(1, 2, 3)
            self.assertIsNone(out_novlm["graphs"])

            # graphs=None with CUDA device and vlm: graphs created once and cached
            inst_cuda = make_engine("cuda", types.SimpleNamespace(visual=_make_visual(with_bias=True)))
            with mock.patch.object(torch.cuda, "empty_cache"):
                out1 = inst_cuda.encode_vision(1, 2, 3)
                out2 = inst_cuda.encode_vision(1, 2, 3)
            self.assertIsNotNone(out1["graphs"])
            self.assertIs(out1["graphs"], out2["graphs"])
            self.assertEqual(qvis.VisionGraphs.init_count, 1)


@_require_flide_deps
class TestFfnFusedInt8CPU(unittest.TestCase):
    def _weights(self):
        gu_w = torch.randn(48, 16)
        dn_w = torch.randn(16, 24)
        gu = flide_mod.Int8Weight.from_weight(gu_w)
        dn = flide_mod.Int8Weight.from_weight(dn_w)
        return {"gate_up": gu, "down": dn, "inter": 24}

    def test_fused_path_cpu_mocked(self):
        w = self._weights()
        x = torch.randn(4, 16)
        captured = {}

        def fake_quant(xin):
            M, K = xin.shape
            return torch.zeros((M, K), dtype=flide_mod.INT8), torch.ones((M,), dtype=torch.float32), M

        def fake_swiglu(y_i32, sx, sw, inter, M):
            captured["swiglu_called"] = True
            captured["swiglu_M"] = M
            captured["swiglu_inter"] = inter
            return torch.zeros((M, inter), dtype=flide_mod.INT8), torch.ones((M,), dtype=torch.float32)

        def fake_dequant(y_i32, sx, sw, out, M, bias=None):
            captured["dequant_called"] = True
            out[:, : sw.numel()] = 1.0

        with mock.patch.object(flide_mod, "quantize_tokens_i8", fake_quant), mock.patch.object(
            flide_mod, "dequant_swiglu_quant_i8", fake_swiglu
        ), mock.patch.object(flide_mod, "dequant_i32_into", fake_dequant):
            out = flide_mod.ffn_fused_int8(w, x)
        self.assertEqual(out.shape, (4, 16))
        self.assertTrue(captured["swiglu_called"])
        self.assertEqual(captured["swiglu_M"], 4)
        self.assertEqual(captured["swiglu_inter"], 24)
        self.assertTrue(captured["dequant_called"])
        self.assertTrue(torch.allclose(out, torch.ones((4, 16))))

    def test_fused_path_with_qact_cpu_mocked(self):
        w = self._weights()
        bf16 = torch.randn((4, 16), dtype=torch.bfloat16)
        qa = flide_mod.QAct(
            torch.zeros((32, 16), dtype=flide_mod.INT8),
            torch.ones((4,), dtype=torch.float32),
            4,
            16,
            bf16,
            torch.bfloat16,
        )
        captured = {}

        def fake_swiglu(y_i32, sx, sw, inter, M):
            captured["M"] = M
            return torch.zeros((M, inter), dtype=flide_mod.INT8), torch.ones((M,), dtype=torch.float32)

        def fake_dequant(y_i32, sx, sw, out, M, bias=None):
            out[:, : sw.numel()] = 0.5

        with mock.patch.object(flide_mod, "dequant_swiglu_quant_i8", fake_swiglu), mock.patch.object(
            flide_mod, "dequant_i32_into", fake_dequant
        ):
            out = flide_mod.ffn_fused_int8(w, qa)
        self.assertEqual(out.shape, (4, 16))
        self.assertEqual(captured["M"], 4)
        self.assertTrue(torch.allclose(out, torch.full((4, 16), 0.5)))

    def test_fused_path_empty_batch_raw(self):
        w = self._weights()
        x = torch.randn(0, 16)

        def sentinel_quant(x):
            raise AssertionError("quantize_tokens_i8 must not be called for M=0")

        with mock.patch.object(flide_mod, "quantize_tokens_i8", sentinel_quant):
            out = flide_mod.ffn_fused_int8(w, x)
        self.assertEqual(out.shape, (0, 16))

    def test_fused_path_empty_batch_qact(self):
        w = self._weights()
        qa = flide_mod.QAct(
            torch.zeros((0, 16), dtype=flide_mod.INT8),
            torch.zeros((0,), dtype=torch.float32),
            0,
            16,
            None,
            torch.bfloat16,
        )
        out = flide_mod.ffn_fused_int8(w, qa)
        self.assertEqual(out.shape, (0, 16))

    def test_fallback_path_non_int8_weights(self):
        modules, _, _ = _make_fake_flide_modules()
        qops = modules["flide.backbones.qwen35.ops"]
        fp8_mod = modules["flide.kernels.fp8"]

        w = {"gate_up": torch.randn(48, 16), "down": torch.randn(16, 48), "inter": 24}
        x = torch.randn(2, 16)

        calls = []

        def fake_mm(a, b):
            calls.append(("mm", a.shape, b.shape if isinstance(b, torch.Tensor) else type(b)))
            return torch.randn(a.shape[0], 48)

        def fake_swiglu(v, inter):
            calls.append(("swiglu", v.shape, inter))
            return v[:, :inter] * 0 + 0.1

        qops.swiglu = fake_swiglu
        fp8_mod.mm = fake_mm
        with mock.patch.dict(sys.modules, modules):
            out = flide_mod.ffn_fused_int8(w, x)
        self.assertTrue(any(c[0] == "swiglu" for c in calls))
        self.assertEqual(out.shape, (2, 48))

    def test_fallback_path_int8_with_tail(self):
        modules, _, _ = _make_fake_flide_modules()
        qops = modules["flide.backbones.qwen35.ops"]
        fp8_mod = modules["flide.kernels.fp8"]

        gu_w = flide_mod.Int8Weight.from_weight(torch.randn(24, 16), tail_rows=2)
        dn_w = flide_mod.Int8Weight.from_weight(torch.randn(16, 24))
        w = {"gate_up": gu_w, "down": dn_w, "inter": 12}
        x = torch.randn(2, 16)

        calls = []

        def fake_mm(a, b):
            calls.append(("mm", a))
            return torch.ones(a.shape[0], 24)

        def fake_swiglu(v, inter):
            calls.append(("swiglu", v.shape, inter))
            return torch.ones(v.shape[0], inter)

        qops.swiglu = fake_swiglu
        fp8_mod.mm = fake_mm
        with mock.patch.dict(sys.modules, modules):
            out = flide_mod.ffn_fused_int8(w, x)
        self.assertTrue(any(c[0] == "swiglu" for c in calls))
        self.assertEqual(out.shape, (2, 24))


@_require_flide_deps
class TestEmptyBatchCPU(unittest.TestCase):
    def test_quantize_tokens_i8_m0(self):
        q, s, M = flide_mod.quantize_tokens_i8(torch.zeros(0, 64))
        self.assertEqual(q.shape, (0, 64))
        self.assertEqual(s.shape, (0,))
        self.assertEqual(M, 0)

    def test_dequant_i32_into_m0_and_n0(self):
        out = torch.zeros(0, 8)
        flide_mod.dequant_i32_into(torch.zeros(0, 8, dtype=torch.int32), torch.zeros(0), torch.ones(8), out, 0)
        out_n0 = torch.zeros(2, 0)
        flide_mod.dequant_i32_into(torch.zeros(2, 0, dtype=torch.int32), torch.zeros(2), torch.zeros(0), out_n0, 2)
        self.assertEqual(out_n0.shape, (2, 0))

    def test_dequant_swiglu_quant_i8_m0(self):
        q, s = flide_mod.dequant_swiglu_quant_i8(torch.zeros(0, 8, dtype=torch.int32), torch.zeros(0), torch.ones(8), 4, 0)
        self.assertEqual(q.shape, (0, 4))
        self.assertEqual(s.shape, (0,))

    def test_rms_quant_i8_m0(self):
        qa = flide_mod.rms_quant_i8(torch.zeros(0, 8), torch.ones(8), 1e-6)
        self.assertEqual(qa.xq.shape, (0, 8))
        self.assertEqual(qa.sx.shape, (0,))
        h, qa2 = flide_mod.rms_quant_i8(torch.zeros(0, 8), torch.ones(8), 1e-6, residual=torch.zeros(0, 8))
        self.assertEqual(h.shape, (0, 8))

    def test_vit_mlp_fused_int8_m0(self):
        fc1 = flide_mod.Int8Weight.from_weight(torch.randn(8, 4))
        fc2 = flide_mod.Int8Weight.from_weight(torch.randn(4, 8))
        out = flide_mod.vit_mlp_fused_int8(fc1, fc2, torch.zeros(0, 4))
        self.assertEqual(out.shape, (0, 4))

    def test_int8weight_call_m0(self):
        iw = flide_mod.Int8Weight.from_weight(torch.randn(8, 4))
        out = iw(torch.zeros(0, 4))
        self.assertEqual(out.shape, (0, 8))

    def test_int8weight_into_m0(self):
        iw = flide_mod.Int8Weight.from_weight(torch.randn(8, 4))
        out = torch.empty((0, 8))
        iw.into(torch.zeros(0, 4), out)
        self.assertEqual(out.shape, (0, 8))


@_require_flide_cuda
class TestCudaKernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def _ref_quantize(self, x):
        xf = x.float()
        amax = xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        s = amax / 127.0
        q = torch.round(xf / s).clamp(-127, 127).to(torch.int8)
        return q, s.squeeze(1)

    def test_quantize_tokens_i8_v2_true(self):
        for K in (64, 128, 256):
            for M in (0, 1, 7, 16, 17, 32):
                with self.subTest(K=K, M=M):
                    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
                    q, s, m = flide_mod.quantize_tokens_i8(x)
                    M_pad = 32 if 0 < M <= 16 else M
                    self.assertEqual(q.shape, (M_pad, K))
                    self.assertEqual(s.shape, (M,))
                    self.assertEqual(m, M)
                    self.assertEqual(q.dtype, torch.int8)
                    self.assertEqual(s.dtype, torch.float32)
                    if M == 0:
                        continue
                    q_ref, s_ref = self._ref_quantize(x)
                    err = (q[0:M].float() - q_ref.float()).abs().max().item()
                    self.assertLessEqual(err, 1.0)
                    self.assertTrue(torch.allclose(s, s_ref, rtol=1e-2, atol=1e-2))
                    if M <= 16:
                        self.assertTrue(torch.all(q[M:] == 0))

    def test_quantize_tokens_i8_v2_false_two_pass(self):
        with mock.patch.object(flide_mod, "OPT_V2", False):
            for K in (64, 128, 256):
                for M in (0, 1, 7, 16, 17, 32):
                    with self.subTest(K=K, M=M):
                        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
                        q, s, m = flide_mod.quantize_tokens_i8(x)
                        M_pad = 32 if 0 < M <= 16 else M
                        self.assertEqual(q.shape, (M_pad, K))
                        self.assertEqual(s.shape, (M,))
                        self.assertEqual(m, M)
                        if M == 0:
                            continue
                        q_ref, s_ref = self._ref_quantize(x)
                        err = (q[0:M].float() - q_ref.float()).abs().max().item()
                        self.assertLessEqual(err, 1.0)
                        if M <= 16:
                            self.assertTrue(torch.all(q[M:] == 0))

    def test_quantize_tokens_i8_large_k_two_pass(self):
        x = torch.randn(7, 4608, device="cuda", dtype=torch.bfloat16)
        with mock.patch.object(flide_mod, "OPT_V2", True):
            q, s, m = flide_mod.quantize_tokens_i8(x)
        self.assertEqual(q.shape, (32, 4608))
        self.assertEqual(s.shape, (7,))
        self.assertTrue(torch.all(q[7:] == 0))

    def test_dequant_i32_into_with_bias(self):
        torch.manual_seed(1)
        M, N = 16, 128
        y_i32 = torch.randint(-10, 10, (M, N), device="cuda", dtype=torch.int32)
        sx = torch.rand(M, device="cuda") + 0.5
        sw = torch.rand(N, device="cuda") + 0.5
        bias = torch.randn(N, device="cuda")
        out = torch.zeros((M, N), device="cuda", dtype=torch.float32)
        flide_mod.dequant_i32_into(y_i32, sx, sw, out, M, bias=bias)
        ref = y_i32.float() * (sx[:, None] * sw[None, :]) + bias[None, :]
        self.assertTrue(torch.allclose(out, ref, atol=1e-3))

    def test_dequant_i32_into_without_bias(self):
        torch.manual_seed(2)
        M, N = 8, 64
        y_i32 = torch.randint(-10, 10, (M, N), device="cuda", dtype=torch.int32)
        sx = torch.rand(M, device="cuda") + 0.5
        sw = torch.rand(N, device="cuda") + 0.5
        out = torch.zeros((M, N), device="cuda", dtype=torch.float32)
        flide_mod.dequant_i32_into(y_i32, sx, sw, out, M)
        ref = y_i32.float() * (sx[:, None] * sw[None, :])
        self.assertTrue(torch.allclose(out, ref, atol=1e-3))

    def test_dequant_i32_into_m0_n0(self):
        out = torch.zeros(0, 8, device="cuda")
        flide_mod.dequant_i32_into(torch.zeros(0, 8, dtype=torch.int32, device="cuda"), torch.zeros(0, device="cuda"), torch.ones(8, device="cuda"), out, 0)
        out_n0 = torch.zeros(4, 0, device="cuda")
        flide_mod.dequant_i32_into(torch.zeros(4, 0, dtype=torch.int32, device="cuda"), torch.ones(4, device="cuda"), torch.zeros(0, device="cuda"), out_n0, 4)
        self.assertEqual(out_n0.shape, (4, 0))

    def test_dequant_swiglu_quant_i8(self):
        torch.manual_seed(3)
        inter = 32
        ref_inter = inter
        for M in (0, 1, 7, 16, 17, 32):
            with self.subTest(M=M):
                y_i32 = torch.randint(-10, 10, (M, 2 * ref_inter), device="cuda", dtype=torch.int32)
                sx = torch.rand(M, device="cuda") * 0.5 + 0.5
                sw = torch.rand(2 * ref_inter, device="cuda") * 0.5 + 0.5
                q_out, s_out = flide_mod.dequant_swiglu_quant_i8(y_i32, sx, sw, inter, M)
                M_pad = 32 if 0 < M <= 16 else M
                self.assertEqual(q_out.shape, (M_pad, inter))
                self.assertEqual(s_out.shape, (M,))
                if M == 0:
                    continue
                g = y_i32[:, :inter].float() * (sx[:, None] * sw[:inter])
                u = y_i32[:, inter:].float() * (sx[:, None] * sw[inter:])
                act = g * torch.sigmoid(g) * u
                s_ref = act.abs().amax(dim=1).clamp(min=1e-12) / 127.0
                q_ref = torch.round(act / s_ref[:, None]).clamp(-127, 127).to(torch.int8)
                self.assertEqual(q_out.dtype, torch.int8)
                self.assertEqual(s_out.dtype, torch.float32)
                err = (q_out[0:M].float() - q_ref.float()).abs().max().item()
                self.assertLessEqual(err, 1.0)
                self.assertTrue(torch.allclose(s_out, s_ref, rtol=1e-2, atol=1e-3))
                if M <= 16:
                    self.assertTrue(torch.all(q_out[M:] == 0))

    def test_rms_quant_i8_with_residual(self):
        torch.manual_seed(4)
        N = 128
        for M in (0, 1, 7, 16, 17, 32):
            with self.subTest(M=M):
                x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
                residual = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
                w = torch.rand(N, device="cuda") * 0.1 - 0.05
                eps = 1e-6
                h, qa = flide_mod.rms_quant_i8(x, w, eps, residual=residual, write_y=True, dtype=torch.float32)
                self.assertEqual(h.shape, (M, N))
                self.assertEqual(qa.xq.shape, (32 if 0 < M <= 16 else M, N))
                self.assertEqual(qa.sx.shape, (M,))
                self.assertIs(qa.bf16.dtype, torch.float32)
                if M == 0:
                    continue
                h_ref = x.float() + residual.float()
                self.assertTrue(torch.allclose(h.float(), h_ref, atol=0.02))
                inv = torch.rsqrt(h_ref.pow(2).mean(dim=1, keepdim=True) + eps)
                y_ref = h_ref * inv * (1.0 + w.float())
                self.assertTrue(torch.allclose(qa.bf16.float(), y_ref, atol=2e-2))
                s_ref = y_ref.abs().amax(dim=1).clamp(min=1e-12) / 127.0
                q_ref = torch.round(y_ref / s_ref[:, None]).clamp(-127, 127).to(torch.int8)
                err = (qa.xq[0:M].float() - q_ref.float()).abs().max().item()
                self.assertLessEqual(err, 1.0)
                self.assertTrue(torch.allclose(qa.sx, s_ref, rtol=1e-2, atol=1e-3))
                if M <= 16:
                    self.assertTrue(torch.all(qa.xq[M:] == 0))

    def test_rms_quant_i8_without_residual_write_y_false(self):
        torch.manual_seed(5)
        M, N = 8, 64
        x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
        w = torch.rand(N, device="cuda") * 0.1 - 0.05
        qa = flide_mod.rms_quant_i8(x, w, 1e-6, write_y=False)
        self.assertIsNone(qa.bf16)
        self.assertEqual(qa.xq.shape, (32, N))
        self.assertTrue(torch.all(qa.xq[M:] == 0))

    def test_rms_quant_i8_without_residual_write_y_true(self):
        torch.manual_seed(6)
        M, N = 8, 64
        x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
        w = torch.rand(N, device="cuda") * 0.1 - 0.05
        qa = flide_mod.rms_quant_i8(x, w, 1e-6, write_y=True)
        self.assertIsNotNone(qa.bf16)
        self.assertEqual(qa.bf16.shape, (M, N))

    def test_int8weight_cuda_end_to_end(self):
        torch.manual_seed(7)
        K = 128
        for M in (0, 1, 5, 24, 32):
            with self.subTest(M=M):
                w = torch.randn(64, K, device="cuda", dtype=torch.bfloat16)
                iw = flide_mod.Int8Weight.from_weight(w)
                x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
                out = iw(x)
                self.assertEqual(out.shape, (M, 64))
                self.assertEqual(out.dtype, torch.bfloat16)
                if M == 0:
                    continue
                ref = torch.nn.functional.linear(x.float(), w.float())
                err = (out.float() - ref).abs().max().item()
                self.assertLess(err, 0.1 * max(1.0, ref.abs().max().item()))

    def test_int8weight_cuda_non_contiguous(self):
        torch.manual_seed(8)
        K = 128
        w = torch.randn(48, K, device="cuda", dtype=torch.bfloat16)
        iw = flide_mod.Int8Weight.from_weight(w)
        big = torch.randn(4, 2 * K, device="cuda", dtype=torch.bfloat16)
        x = big[:, ::2]
        self.assertNotEqual(x.stride(-1), 1)
        out = iw(x)
        ref = torch.nn.functional.linear(x.float().contiguous(), w.float())
        err = (out.float() - ref).abs().max().item()
        self.assertLess(err, 0.1 * max(1.0, ref.abs().max().item()))

    def test_int8weight_cuda_qact(self):
        torch.manual_seed(9)
        K = 128
        M = 5
        w = torch.randn(64, K, device="cuda", dtype=torch.bfloat16)
        iw = flide_mod.Int8Weight.from_weight(w)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        xq, sx, _ = flide_mod.quantize_tokens_i8(x)
        qa = flide_mod.QAct(xq, sx, M, K, x, torch.bfloat16)
        out = iw(qa)
        ref = torch.nn.functional.linear(x.float(), w.float())
        err = (out.float() - ref).abs().max().item()
        self.assertLess(err, 0.1 * max(1.0, ref.abs().max().item()))

    def test_int8weight_cuda_bias(self):
        torch.manual_seed(10)
        K = 64
        w = torch.randn(32, K, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(32, device="cuda", dtype=torch.float32)
        iw = flide_mod.Int8Weight.from_weight(w, bias=bias)
        x = torch.randn(7, K, device="cuda", dtype=torch.bfloat16)
        out = iw(x)
        ref = torch.nn.functional.linear(x.float(), w.float(), bias.float())
        err = (out.float() - ref).abs().max().item()
        self.assertLess(err, 0.1 * max(1.0, ref.abs().max().item()))

    def test_int8weight_cuda_tail_rows(self):
        torch.manual_seed(11)
        K = 64
        w = torch.randn(32, K, device="cuda", dtype=torch.bfloat16)
        tail_slice = w[24:].clone()
        iw = flide_mod.Int8Weight.from_weight(w, tail_rows=8)
        x = torch.randn(3, K, device="cuda", dtype=torch.bfloat16)
        out = iw(x)
        self.assertEqual(out.shape, (3, 32))
        ref_head = torch.nn.functional.linear(x.float(), w[:24].float())
        ref_tail = x.float() @ tail_slice.float().t()
        err_head = (out[:, :24].float() - ref_head).abs().max().item()
        err_tail = (out[:, 24:].float() - ref_tail).abs().max().item()
        self.assertLess(err_head, 0.1 * max(1.0, ref_head.abs().max().item()))
        self.assertLess(err_tail, 0.1 * max(1.0, ref_tail.abs().max().item()))

    def test_ffn_fused_int8_cuda_end_to_end(self):
        torch.manual_seed(12)
        K = 128
        inter = 32
        x = torch.randn(7, K, device="cuda", dtype=torch.bfloat16)
        gu_w = torch.randn(2 * inter, K, device="cuda", dtype=torch.bfloat16)
        dn_w = torch.randn(K, inter, device="cuda", dtype=torch.bfloat16)
        w = {
            "gate_up": flide_mod.Int8Weight.from_weight(gu_w),
            "down": flide_mod.Int8Weight.from_weight(dn_w),
            "inter": inter,
        }
        out = flide_mod.ffn_fused_int8(w, x)
        self.assertEqual(out.shape, (7, K))
        gu_ref = torch.nn.functional.linear(x.float(), gu_w.float())
        g, u = gu_ref[:, :inter], gu_ref[:, inter:]
        ref = torch.nn.functional.linear(torch.nn.functional.silu(g) * u, dn_w.float())
        err = (out.float() - ref).abs().max().item()
        self.assertLess(err, 0.1 * max(1.0, ref.abs().max().item()))

    def test_ffn_fused_int8_cuda_qact_and_empty(self):
        torch.manual_seed(13)
        K = 128
        inter = 32
        x = torch.randn(4, K, device="cuda", dtype=torch.bfloat16)
        gu_w = torch.randn(2 * inter, K, device="cuda", dtype=torch.bfloat16)
        dn_w = torch.randn(K, inter, device="cuda", dtype=torch.bfloat16)
        w = {
            "gate_up": flide_mod.Int8Weight.from_weight(gu_w),
            "down": flide_mod.Int8Weight.from_weight(dn_w),
            "inter": inter,
        }
        xq, sx, _ = flide_mod.quantize_tokens_i8(x)
        qa = flide_mod.QAct(xq, sx, 4, K, x, torch.bfloat16)
        out_qa = flide_mod.ffn_fused_int8(w, qa)
        gu_ref = torch.nn.functional.linear(x.float(), gu_w.float())
        g, u = gu_ref[:, :inter], gu_ref[:, inter:]
        ref = torch.nn.functional.linear(torch.nn.functional.silu(g) * u, dn_w.float())
        err = (out_qa.float() - ref).abs().max().item()
        self.assertLess(err, 0.1 * max(1.0, ref.abs().max().item()))

        out0 = flide_mod.ffn_fused_int8(w, torch.zeros(0, K, device="cuda", dtype=torch.bfloat16))
        self.assertEqual(out0.shape, (0, K))

    def test_vit_mlp_fused_int8_cuda_end_to_end(self):
        torch.manual_seed(14)
        K = 64
        N = 128
        for M, noncontig in ((0, False), (5, False), (20, False), (4, True)):
            with self.subTest(M=M, noncontig=noncontig):
                fc1_w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
                fc2_w = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
                fc1_b = torch.randn(N, device="cuda", dtype=torch.float32)
                fc2_b = torch.randn(K, device="cuda", dtype=torch.float32)
                fc1 = flide_mod.Int8Weight.from_weight(fc1_w, bias=fc1_b)
                fc2 = flide_mod.Int8Weight.from_weight(fc2_w, bias=fc2_b)
                if noncontig:
                    big = torch.randn(M, 2 * K, device="cuda", dtype=torch.bfloat16)
                    x = big[:, ::2]
                else:
                    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
                out = flide_mod.vit_mlp_fused_int8(fc1, fc2, x)
                self.assertEqual(out.shape, (M, K))
                if M == 0:
                    continue
                ref = torch.nn.functional.linear(
                    torch.nn.functional.gelu(
                        torch.nn.functional.linear(x.float().contiguous(), fc1_w.float(), fc1_b.float()),
                        approximate="tanh",
                    ),
                    fc2_w.float(),
                    fc2_b.float(),
                )
                err = (out.float() - ref).abs().max().item()
                self.assertLess(err, 0.1 * max(1.0, ref.abs().max().item()))

    def test_vit_mlp_fused_int8_cuda_fallback_large_block(self):
        torch.manual_seed(15)
        K = 64
        N = 4608
        M = 4
        fc1_w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
        fc2_w = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
        fc1_b = torch.randn(N, device="cuda", dtype=torch.float32)
        fc2_b = torch.randn(K, device="cuda", dtype=torch.float32)
        fc1 = flide_mod.Int8Weight.from_weight(fc1_w, bias=fc1_b)
        fc2 = flide_mod.Int8Weight.from_weight(fc2_w, bias=fc2_b)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        out = flide_mod.vit_mlp_fused_int8(fc1, fc2, x)
        self.assertEqual(out.shape, (M, K))
        ref = torch.nn.functional.linear(
            torch.nn.functional.gelu(
                torch.nn.functional.linear(x.float(), fc1_w.float(), fc1_b.float()),
                approximate="tanh",
            ),
            fc2_w.float(),
            fc2_b.float(),
        )
        err = (out.float() - ref).abs().max().item()
        self.assertLess(err, 0.1 * max(1.0, ref.abs().max().item()))

    def test_vit_mlp_fused_int8_cuda_no_bias_fallback(self):
        # fused path crashes with bias=None (known bug); fallback path must work
        torch.manual_seed(16)
        K = 64
        N = 4608
        fc1 = flide_mod.Int8Weight.from_weight(torch.randn(N, K, device="cuda", dtype=torch.bfloat16))
        fc2 = flide_mod.Int8Weight.from_weight(torch.randn(K, N, device="cuda", dtype=torch.bfloat16))
        x = torch.randn(3, K, device="cuda", dtype=torch.bfloat16)
        out = flide_mod.vit_mlp_fused_int8(fc1, fc2, x)
        self.assertEqual(out.shape, (3, K))

    def test_vit_mlp_fused_int8_cuda_no_bias_fused_raises_documented(self):
        # fused path (block <= 4096) currently requires a bias pointer: documents the crash
        torch.manual_seed(17)
        K = 64
        N = 128
        fc1 = flide_mod.Int8Weight.from_weight(torch.randn(N, K, device="cuda", dtype=torch.bfloat16))
        fc2 = flide_mod.Int8Weight.from_weight(torch.randn(K, N, device="cuda", dtype=torch.bfloat16))
        x = torch.randn(3, K, device="cuda", dtype=torch.bfloat16)
        with self.assertRaises(Exception):
            flide_mod.vit_mlp_fused_int8(fc1, fc2, x)


class TestFlideEngineMinimalInstallContract(unittest.TestCase):
    """Always-on contract tests that execute even in minimal installs without torch/triton."""

    def test_flide_engine_source_syntax_symbols_and_env_flags(self):
        engine_path = (
            Path(__file__).resolve().parent.parent
            / "ui_gate"
            / "engines"
            / "flide_int8_sm86.py"
        )
        self.assertTrue(engine_path.is_file(), f"Missing engine module: {engine_path}")
        source = engine_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(engine_path))

        defined = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        defined.add(target.id)

        expected_symbols = {
            "INT8",
            "INT8_MAX",
            "OPT_V2",
            "OPT_FUSED_FFN",
            "OPT_FUSED_RMS",
            "OPT_INT8_VISION",
            "OPT_COMPACT_GRAPHS",
            "QAct",
            "Int8Weight",
            "check_gpu_power_cap",
            "supported_i8",
            "quantize_rows_i8",
            "quantize_tokens_i8",
            "dequant_i32_into",
            "dequant_swiglu_quant_i8",
            "rms_quant_i8",
            "vit_mlp_fused_int8",
            "ffn_fused_int8",
            "install_int8_patch",
            "main",
        }
        missing = expected_symbols - defined
        self.assertFalse(missing, f"Missing expected flide_int8_sm86 symbols: {sorted(missing)}")

        for flag in (
            "FLIDE_OPT_V2",
            "FLIDE_FUSED_FFN",
            "FLIDE_FUSED_RMS",
            "FLIDE_INT8_VISION",
            "FLIDE_COMPACT_GRAPHS",
            "UI_GATE_MAX_GPU_WATTS",
        ):
            self.assertIn(flag, source)

    def test_pyproject_declares_flide_test_extra(self):
        pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        extras = data["project"]["optional-dependencies"]
        self.assertIn("flide-test", extras)
        joined = "\n".join(extras["flide-test"])
        self.assertIn("torch", joined)
        self.assertIn("triton", joined)


if __name__ == "__main__":
    unittest.main()
