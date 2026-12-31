"""Offline CPU verification for SM103 token-level SparseEngine presets, KKT packer, and overlay.

Runs without CUDA, Triton, or FlashAttention-4 installed:
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tests/b300_sm103_token.py
"""

from __future__ import annotations

import json
import os
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch


def _import_sm103_token_submodules():
    """Import sm103_token directly even on CPU environments without Triton."""
    import importlib.util
    import sys
    import types
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    pkg_dir = root / "magi_sparse" / "sm103_token"
    if "magi_sparse" not in sys.modules:
        pkg = types.ModuleType("magi_sparse")
        pkg.__path__ = [str(root / "magi_sparse")]
        sys.modules["magi_sparse"] = pkg
    if "magi_sparse.sm103_token" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "magi_sparse.sm103_token",
            pkg_dir / "__init__.py",
            submodule_search_locations=[str(pkg_dir)],
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules["magi_sparse.sm103_token"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["magi_sparse.sm103_token"]


class TestSM103TokenSparseEngineCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = _import_sm103_token_submodules()

    def test_presets_and_config_override(self):
        tok = self.tok
        for name in ("token_fast", "token_sm103", "token_balanced", "token_hifi", "token_ultrafast", "token_gather"):
            cfg = tok.load_config(name)
            table = cfg.build_table()
            self.assertGreater(len(table), 0, name)
            self.assertTrue(all(0.03 <= v <= 0.95 for v in table.values()), name)

        fast = tok.load_config("token_fast")
        bal = tok.load_config("token_balanced")
        self.assertEqual((fast.backend, fast.fa4_bn, fast.tail_mode, fast.tail_blk), ("fa4_tok", 64, "raw", 512))
        self.assertEqual((bal.backend, bal.fa4_bn, bal.tail_mode, bal.tail_blk), ("fa4_tok", 64, "raw", 512))
        self.assertEqual(len(fast.build_table()), 236)
        self.assertEqual(len(bal.build_table()), 235)
        self.assertNotIn((2, 0), fast.build_table())
        self.assertIn((3, 0), fast.build_table())
        self.assertNotIn((3, 0), bal.build_table())

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"name": "custom_test", "fa4_bn": 64, "sparse_steps": [2], "sparse_layers": [1, 2], "density": 0.1}, tf)
            cfg_path = tf.name
        try:
            with patch.dict(os.environ, {"MAGI2_SPARSE_CONFIG": cfg_path}):
                custom = tok.load_config("token_fast")
                self.assertEqual(custom.name, "custom_test")
                self.assertEqual(set(custom.build_table().keys()), {(2, 1), (2, 2)})
        finally:
            os.unlink(cfg_path)

    def test_bounded_global_kkt_pack_cpu_fallback(self):
        tok = self.tok
        torch.manual_seed(7)
        Hq, Hkv, nq256, V_blocks, Lk = 16, 2, 3, 10, 1536
        gqa = Hq // Hkv
        blk_bias = torch.randn(Hkv, V_blocks, dtype=torch.float32) * 0.2
        for bn in (128, 64, 32):
            r_bn = 128 // bn
            V_bn = V_blocks * r_bn
            nk_all = (Lk + bn - 1) // bn
            n_suf = nk_all - V_bn
            sc = torch.randn(Hq, nq256, V_bn, dtype=torch.bfloat16)
            cnt, idx, eb = tok.kkt_pack_fa4_blocks_sm103(
                sc.clone(),
                0.35,
                Lk=Lk,
                bn=bn,
                kkt_mode="bounded_global",
                blk_bias=blk_bias,
                gqa=gqa,
                emit_eb=True,
                alpha=1.0,
            )
            self.assertEqual(tuple(cnt.shape), (1, Hq, nq256))
            self.assertEqual(tuple(eb.shape), (Hq, nq256, V_blocks))
            for h in range(Hq):
                for qb in range(nq256):
                    c = int(cnt[0, h, qb].item())
                    row = idx[0, h, qb, :c]
                    if c > 1:
                        self.assertTrue(bool((row[1:] > row[:-1]).all()))
                    # All suffix blocks [V_bn, nk_all) must be pinned 100% dense
                    self.assertEqual(int((row >= V_bn).sum().item()), n_suf)
                    kept_v = torch.zeros(V_bn, dtype=torch.bool)
                    kept_v[row[row < V_bn].long()] = True
                    rem = (~kept_v).view(V_blocks, r_bn).sum(-1).float() * float(bn)
                    eb_exp = torch.where(rem > 0, rem.clamp_min(1.0).log(), torch.full_like(rem, float("-inf")))
                    eb_got = eb[h, qb]
                    self.assertTrue(bool((torch.isfinite(eb_got) == torch.isfinite(eb_exp)).all()))
                    fin = torch.isfinite(eb_exp)
                    if fin.any():
                        self.assertLess((eb_got[fin] - eb_exp[fin]).abs().max().item(), 1e-4)

    def test_bivar_tn_and_gather_reference_cpu(self):
        tok = self.tok
        torch.manual_seed(11)
        Hq, Hkv, nq, ne, D = 8, 1, 2, 4, 32
        eb = torch.full((Hq, nq, ne), float(torch.tensor(64.0).log()), dtype=torch.float32)
        eb[0, 0, 1] = float("-inf")
        qex2 = torch.rand(Hq, nq, D) + 0.1
        qpex2 = qex2 * 0.7
        kvar = torch.rand(Hkv, ne, D) * 0.2 + 0.05
        bsz = torch.full((ne,), 128, dtype=torch.int32)
        tok.bivar_tn_bias_sm103_(eb, qex2, kvar, bsz, D ** -0.5, q_proto_ex2=qpex2)
        self.assertTrue(torch.isinf(eb[0, 0, 1]) and eb[0, 0, 1] < 0)
        fin = torch.isfinite(eb)
        self.assertTrue(bool(fin.any()))

        Lq_pad, Lk = 128, 256
        qp = torch.randn(Lq_pad, Hq, D, dtype=torch.bfloat16) * 0.3
        kp = torch.randn(Lk, Hkv, D, dtype=torch.bfloat16) * 0.3
        vp = torch.randn(Lk, Hkv, D, dtype=torch.bfloat16) * 0.3
        idx = torch.arange(32, dtype=torch.int32).view(1, 1, 32).expand(Hq, 1, 32).contiguous()
        cnt = torch.full((Hq, 1), 32, dtype=torch.int32)
        sinks = torch.zeros(Hq, dtype=torch.float32)
        gate = torch.zeros(100, Hq, dtype=torch.bfloat16)
        perm = torch.cat([torch.arange(100, dtype=torch.int32), torch.full((28,), -1, dtype=torch.int32)]).expand(Hq, Lq_pad).contiguous()
        out, lse = tok.reference_gather_kv_extra_magi2(
            qp, kp, vp, idx, cnt, D ** -0.5, sinks=sinks, gate=gate, out_perm=perm, out_len=100,
        )
        self.assertEqual(tuple(out.shape), (100, Hq, D))
        self.assertEqual(tuple(lse.shape), (Hq, Lq_pad))
        self.assertTrue(bool(torch.isfinite(out).all()))

    def test_overlay_dispatch_and_double_wrap_guard(self):
        tok = self.tok

        class FakeKV:
            world = 8
            rank = 0
            _reuse = False
            _current = 2
            _seen = 1

            def attend(self, *args):
                return "dense"

        kv = FakeKV()
        model = NS(block=NS(layers=[NS(kv=kv)]))
        seq = NS(V=342000, valid=343680, total=343680)
        cfg = tok.SM103TokenConfig(
            name="tiny",
            sparse_steps=(2,),
            sparse_layers=(1,),
            density=0.10,
            sp_rank_balance=True,
        )
        rec = {}
        seen_d = []

        def fake_attend(self_eng, q, data, g, sinks, perm, vq, V_global, valid_q, step, layer, d_call):
            seen_d.append((step, layer, vq, round(d_call, 4)))
            return "sparse"

        with patch.object(tok.SM103TokenEngine, "attend", fake_attend):
            with tok.sm103_token_overlay(model, seq, cfg, rec, front=0):
                # Double-wrapping must fail cleanly
                with self.assertRaises(RuntimeError):
                    with tok.sm103_token_overlay(model, seq, cfg, {}, front=0):
                        pass
                q_fake = torch.empty(42960, 1)
                ctx = NS(valid=seq.valid, perm=None)
                # (2, 1) is in table -> sparse
                self.assertEqual(kv.attend(q_fake, None, None, ctx, None), "sparse")
                # (2, 0) not in table -> dense
                kv._seen = 0
                self.assertEqual(kv.attend(q_fake, None, None, ctx, None), "dense")
        self.assertEqual(rec["sparse_calls"], 1)
        self.assertEqual(len(seen_d), 1)
        self.assertEqual(seen_d[0][:3], (2, 1, 42960))
        self.assertNotIn("attend", vars(kv))

    def test_comfyui_sparse_mode_sync(self):
        from comfyui import runner

        for mode in ("token_fast", "token_sm103", "token_balanced", "token_hifi", "token_ultrafast", "token_gather"):
            self.assertIn(mode, runner.SPARSE_MODES)
            self.assertEqual(runner.normalize_sparse_mode("b300", mode, has_image_or_refs=False), mode)
            self.assertEqual(runner.normalize_sparse_mode("b300", mode, has_image_or_refs=True), "off")


if __name__ == "__main__":
    unittest.main(verbosity=2)
