import math
import unittest

import torch
from torch.nn import functional as F

from interview.foundations.attention_lab import (
    attention, cached_chunk, rotate, stable_masked_softmax, visible_mask,
)


class AttentionContracts(unittest.TestCase):
    """稳定softmax、GQA、RoPE及cache边界的CPU数值契约；每例独立重建数据。"""
    def setUp(self):
        """固定种子17和单线程，避免随机反例及小矩阵舍入随运行变化。"""
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def tensors(self, heads=4, kv_heads=2, length=5):
        """返回三Tensor列表：Q=[2,heads,length,8]，K/V=[2,kv_heads,length,8]。

        均CPU float64、requires_grad=True；参数分别控制Q头数、KV头数和序列长。
        """
        return [torch.randn(2, h, length, 8, dtype=torch.float64, requires_grad=True)
                for h in (heads, kv_heads, kv_heads)]

    def test_stability_and_empty_row_gradient(self):
        # 2×2大分数验证稳定概率、空行0梯度，并确认直接exp确实产生NaN。
        scores = torch.tensor([[10000., 10001.], [3., 4.]], dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([[True, True], [False, False]])
        probs = stable_masked_softmax(scores, mask)
        torch.testing.assert_close(probs[0], torch.tensor([1/(1+math.e), math.e/(1+math.e)], dtype=torch.float64))
        self.assertEqual(probs[1].sum().item(), 0)
        (probs * torch.tensor([1., 2.])).sum().backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        torch.testing.assert_close(scores.grad[1], torch.zeros(2, dtype=torch.float64), atol=0, rtol=0)
        naive = scores.detach().exp() / scores.detach().exp().sum(-1, keepdim=True)
        self.assertTrue(torch.isnan(naive[0]).all())  # 证明反例会失败，不只测试修复后的路径。

    def test_constant_shift_does_not_change_probabilities(self):
        # 对[2,3]部分遮挡分数加10000，概率仍逐项相同。
        s = torch.randn(2, 3, dtype=torch.float64)
        mask = torch.tensor([[True, False, True], [True, True, True]])
        torch.testing.assert_close(stable_masked_softmax(s, mask), stable_masked_softmax(s+10000, mask))

    def test_sdpa_outputs_and_qkv_gradients_for_mha_gqa_mqa(self):
        # KV头4/2/1分别比较SDPA输出与三组导数，另检查空query和不可见key零梯度。
        for kv_heads in (4, 2, 1):
            with self.subTest(kv_heads=kv_heads):
                q, k, v = self.tensors(kv_heads=kv_heads)
                # 混合正常、部分屏蔽和全屏蔽行；最终 key 对所有 query 都不可见。
                mask = visible_mask(5, 5).expand(2, 1, 5, 5).clone()
                mask[0, :, 0, :] = False
                mask[..., -1] = False
                actual = attention(q, k, v, mask)
                ref = attention(q, k, v, mask, "sdpa")
                torch.testing.assert_close(actual, ref, atol=1e-10, rtol=1e-9)
                upstream = torch.randn_like(actual)
                grads = torch.autograd.grad((actual * upstream).sum(), (q, k, v), retain_graph=True)
                refs = torch.autograd.grad((ref * upstream).sum(), (q, k, v))
                for g, r in zip(grads, refs):
                    torch.testing.assert_close(g, r, atol=1e-10, rtol=1e-9)
                torch.testing.assert_close(grads[0][0, :, 0], torch.zeros_like(grads[0][0, :, 0]), atol=0, rtol=0)
                for g in grads[1:]:
                    torch.testing.assert_close(g[..., -1, :], torch.zeros_like(g[..., -1, :]), atol=0, rtol=0)

    def test_low_precision_large_logits_are_finite(self):
        # FP16的Q/K填200会让原精度点积溢出；手算路径先升FP32后须有限且回FP16。
        q = torch.full((1, 2, 3, 8), 200., dtype=torch.float16)
        k = torch.full((1, 1, 3, 8), 200., dtype=torch.float16)
        v = torch.randn(1, 1, 3, 8, dtype=torch.float16)
        result = attention(q, k, v, visible_mask(3, 3))
        self.assertEqual(result.dtype, torch.float16)
        self.assertTrue(torch.isfinite(result).all())

    def test_absolute_offset_mask_and_negative_control(self):
        # 缓存3后两个query须读4/5键、均值1.5/2；SDPA左上因果对齐是负对照。
        self.assertEqual(visible_mask(2, 5, 3).int().tolist(), [[1,1,1,1,0], [1,1,1,1,1]])
        wrong = torch.ones(2, 5, dtype=torch.bool).tril()
        self.assertEqual(wrong.sum(-1).tolist(), [1, 2])
        q = torch.zeros(1, 1, 2, 2, dtype=torch.float64)
        k = torch.zeros(1, 1, 5, 2, dtype=torch.float64)
        v = torch.arange(5, dtype=torch.float64).view(1,1,5,1).expand(-1,-1,-1,2)
        correct = attention(q, k, v, visible_mask(2, 5, 3))
        upper_left = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.testing.assert_close(correct[0,0,:,0], torch.tensor([1.5, 2.], dtype=torch.float64))
        self.assertGreater((correct-upper_left).abs().max().item(), 1)

    def test_future_kv_changes_do_not_affect_past(self):
        # 同时扰动最后K/V，前四位置输出须逐位完全不变，查未来信息泄漏。
        q, k, v = self.tensors()
        before = attention(q, k, v, visible_mask(5, 5))
        kc, vc = k.detach().clone(), v.detach().clone()
        kc[..., -1, :] += 30; vc[..., -1, :] -= 50
        after = attention(q, kc, vc, visible_mask(5, 5))
        torch.testing.assert_close(before[..., :-1, :], after[..., :-1, :], atol=0, rtol=0)

    def test_rope_matches_complex_reference_and_relative_identity(self):
        # 用非等长B/H/T轴[2,4,5,8]验证复数RoPE、逐头保长和整体位置平移。
        x = torch.randn(2, 4, 5, 8, dtype=torch.float64)
        positions = torch.arange(13, 18)
        xc = torch.view_as_complex(x.reshape(2, 4, 5, 4, 2))
        angle = positions[:, None] * (10000. ** (-torch.arange(0, 8, 2, dtype=torch.float64) / 8))
        ref = torch.view_as_real(xc * torch.polar(torch.ones_like(angle), angle)).flatten(-2)
        torch.testing.assert_close(rotate(x, positions), ref, atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(rotate(x, positions).norm(dim=-1), x.norm(dim=-1))
        y = torch.randn_like(x)
        dot = (rotate(x, positions) * rotate(y, positions+4)).sum(-1)
        shifted = (rotate(x, positions+100) * rotate(y, positions+104)).sum(-1)
        torch.testing.assert_close(dot, shifted, atol=1e-11, rtol=1e-10)

    def test_multiple_chunk_patterns_and_compact_cache(self):
        # 四种5token分块方式、两后端均等于整段；旧cache不原地变化且保留Hkv=2。
        q, k, v = self.tensors()
        full, _ = cached_chunk(q, k, v)
        for backend in ("manual", "sdpa"):
            for pattern in ([5], [1, 1, 1, 1, 1], [3, 2], [1, 3, 1]):
                start, cache, pieces = 0, None, []
                for length in pattern:
                    old = None if cache is None else cache[0].clone()
                    end = start + length
                    out, new_cache = cached_chunk(q[...,start:end,:], k[...,start:end,:],
                                                  v[...,start:end,:], cache, backend)
                    if old is not None:
                        torch.testing.assert_close(cache[0], old, atol=0, rtol=0)
                    cache = new_cache; pieces.append(out); start = end
                torch.testing.assert_close(torch.cat(pieces, -2), full, atol=1e-10, rtol=1e-9)
                self.assertEqual(tuple(cache[0].shape), (2, 2, 5, 8))

    def test_rope_reset_on_cached_suffix_is_detected(self):
        # 故意让后两位置从0重新旋转，验证与正确3+2缓存输出产生可检测差异。
        q, k, v = self.tensors()
        full, _ = cached_chunk(q, k, v)
        _, cache = cached_chunk(q[...,:3,:], k[...,:3,:], v[...,:3,:])
        wrong_q = rotate(q[...,3:,:], torch.arange(2))
        wrong_k = torch.cat((cache[0], rotate(k[...,3:,:], torch.arange(2))), -2)
        wrong = attention(wrong_q, wrong_k, torch.cat((cache[1], v[...,3:,:]), -2), visible_mask(2,5,3))
        self.assertGreater((wrong-full[...,3:,:]).abs().max().item(), 1e-3)

    def test_original_tinylm_keeps_chunk_contract(self):
        # 复验真实TinyLM的手写/SDPA两路径，缓存3后续2的logits等于整段后缀。
        # 直接调用工程模型路径，验证教材算子以外的真实缓存实现。
        from llm_lab.model import ModelConfig, TinyLM
        tokens = torch.tensor([[3,5,7,9,11]])
        for backend in ("manual", "sdpa"):
            model = TinyLM(ModelConfig(dim=16, heads=4, kv_heads=2, layers=1,
                                      hidden_dim=24, attention=backend)).double().eval()
            full, _ = model(tokens)
            _, cache = model(tokens[:,:3], use_cache=True)
            out, _ = model(tokens[:,3:], cache=cache, use_cache=True)
            torch.testing.assert_close(out, full[:,3:], atol=1e-10, rtol=1e-9)

    def test_invalid_contracts(self):
        # 拒绝不整除头数、非bool mask、NaN、奇头宽及零查询长度。
        q, k, v = self.tensors(heads=3)
        with self.assertRaises(ValueError): attention(q, k, v, visible_mask(5,5))
        with self.assertRaises(ValueError): stable_masked_softmax(torch.zeros(2), torch.ones(2))
        with self.assertRaises(ValueError): stable_masked_softmax(torch.tensor([float('nan')]), torch.tensor([True]))
        with self.assertRaises(ValueError): rotate(torch.zeros(1,1,2,3), torch.arange(2))
        with self.assertRaises(ValueError): visible_mask(0, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
