from dataclasses import replace
import unittest

import torch

from interview.foundations.attention_lab import visible_mask
from interview.foundations.packing_lab import (
    IGNORE, PackedLM, accumulated_gradients, loss_sum, pack_documents,
)


class PackingContracts(unittest.TestCase):
    """独立文档装箱契约：注意力、监督目标和梯度权重必须同时正确。"""
    def setUp(self):
        """固定种子23、线程1；每例新建两文档及双精度PackedLM，避免共享.grad。"""
        torch.manual_seed(23)
        torch.set_num_threads(1)
        self.docs = [[5, 6, 2], [7, 2]]
        self.model = PackedLM().double()

    def test_exact_example_labels_masks_positions(self):
        # 长度8箱中逐项核对token、已移位label、文档内position及每行可见键数。
        p = pack_documents(self.docs)
        self.assertEqual(p.tokens.tolist(), [[5,6,2,7,2,0,0,0]])
        self.assertEqual(p.labels.tolist(), [[6,2,IGNORE,2,IGNORE,IGNORE,IGNORE,IGNORE]])
        self.assertEqual(p.positions.tolist(), [[0,1,2,0,1,0,0,0]])
        self.assertEqual(p.allowed[0,0].sum(-1).tolist(), [1,2,3,1,2,0,0,0])
        self.assertFalse(p.allowed[0,0,3,2])

    def test_exact_fit_multirow_and_singleton_document(self):
        # 长度3覆盖刚好装满、多箱及单EOS文档；单EOS无目标但也不能读前篇。
        p = pack_documents([[5,2], [2], [6,7,2]], block_size=3)
        self.assertEqual(p.tokens.tolist(), [[5,2,2], [6,7,2]])
        self.assertEqual((p.labels != IGNORE).sum().item(), 3)
        # 第二个文档虽然只有 EOS，也不能读取前一文档。
        self.assertEqual(p.allowed[0,0,2].int().tolist(), [0,0,1])
        total, _ = loss_sum(self.model(p), p.labels)
        reference = sum(loss_sum(self.model(solo), solo.labels)[0]
                        for solo in (pack_documents([d],3) for d in [[5,2],[2],[6,7,2]]))
        torch.testing.assert_close(total,reference,atol=1e-10,rtol=1e-9)

    def test_packed_logits_loss_and_gradients_match_independent_documents(self):
        # 同模型逐篇与合箱的有效logits、NLL和所有参数梯度须一致。
        packed = pack_documents(self.docs)
        separate = [pack_documents([d]) for d in self.docs]
        logits = self.model(packed)
        for start, doc, solo in zip([0,3], self.docs, separate):
            torch.testing.assert_close(logits[:,start:start+len(doc)], self.model(solo)[:,:len(doc)], atol=1e-10, rtol=1e-9)
        total, count = loss_sum(logits, packed.labels)
        ref = sum(loss_sum(self.model(s), s.labels)[0] for s in separate)
        torch.testing.assert_close(total, ref, atol=1e-10, rtol=1e-9)
        params = tuple(self.model.parameters())
        g1 = torch.autograd.grad(total/count, params)
        g2 = torch.autograd.grad(ref/count, params)
        for a,b in zip(g1,g2): torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-9)

    def test_packed_manual_and_sdpa_gradients_match(self):
        # 只切换注意力后端，验证打包目标的总损失与参数导数均匹配。
        p = pack_documents(self.docs)
        total, _ = loss_sum(self.model(p), p.labels)
        a = torch.autograd.grad(total, tuple(self.model.parameters()))
        self.model.backend = "sdpa"
        reference, _ = loss_sum(self.model(p), p.labels)
        b = torch.autograd.grad(reference, tuple(self.model.parameters()))
        torch.testing.assert_close(total, reference, atol=1e-10, rtol=1e-9)
        for x,y in zip(a,b): torch.testing.assert_close(x,y,atol=1e-10,rtol=1e-9)

    def test_earlier_document_perturbation_cannot_leak_into_later(self):
        # 替换等长前篇不能改变后篇；普通下三角mask作为确实会泄漏的负对照。
        a, b = pack_documents(self.docs), pack_documents([[10,11,2], [7,2]])
        torch.testing.assert_close(self.model(a)[:,3:5], self.model(b)[:,3:5], atol=0, rtol=0)
        # 只有 label mask 不够：普通 causal 允许第二篇读取第一篇。
        wrong_mask = visible_mask(8,8)[None,None]
        wrong_a, wrong_b = replace(a, allowed=wrong_mask), replace(b, allowed=wrong_mask)
        self.assertGreater((self.model(wrong_a)[:,3:5]-self.model(wrong_b)[:,3:5]).abs().max().item(), 1e-4)

    def test_eos_does_not_automatically_mask_cross_boundary_target(self):
        # roll整行会把EOS_A的目标设为B首词7；显式边界标签必须为IGNORE。
        p = pack_documents(self.docs)
        wrong_labels = p.tokens.roll(-1, dims=1)
        wrong_labels[p.segments < 0] = IGNORE
        self.assertEqual(wrong_labels[0,2].item(), 7)  # 错误地训练 EOS_A -> first_B
        self.assertEqual(p.labels[0,2].item(), IGNORE)
        self.assertEqual((wrong_labels != IGNORE).sum().item(), 5)
        self.assertEqual((p.labels != IGNORE).sum().item(), 3)

    def test_pure_rope_allows_constant_global_offset_per_document(self):
        # 隔离下每文档整体平移位置保持logits，全部位置归0则破坏相对位置。
        p = pack_documents(self.docs)
        global_pos = torch.arange(8)[None]
        # 隔离正确且只用原生 RoPE 时，第二文档所有位置加3不改变相对位置。
        torch.testing.assert_close(self.model(p)[:,:5], self.model(replace(p,positions=global_pos))[:,:5], atol=1e-10, rtol=1e-9)
        zero_pos = torch.zeros_like(p.positions)
        self.assertGreater((self.model(p)-self.model(replace(p,positions=zero_pos)))[:,:5].abs().max().item(), 1e-4)

    def test_unequal_valid_targets_require_window_denominator(self):
        # 1/3有效目标微批用统一分母4应等于合箱梯度，均值再平均则有偏。
        micros = [pack_documents([[5,2]]), pack_documents([[7,8,9,2]])]
        correct = accumulated_gradients(self.model, micros).clone()
        reference_batch = pack_documents([[5,2], [7,8,9,2]])
        direct = accumulated_gradients(self.model, [reference_batch]).clone()
        torch.testing.assert_close(correct,direct,atol=1e-10,rtol=1e-9)
        biased = accumulated_gradients(self.model,micros,wrong_mean=True)
        self.assertGreater((biased-direct).norm().item(), 1e-3)

    def test_all_ignore_has_zero_loss_zero_gradient_and_skips_update(self):
        # 全IGNORE返回连图0与None累积结果；真AdamW展示零梯度照样会衰减。
        p = pack_documents([[2]])
        logits = self.model(p)
        total,count = loss_sum(logits,p.labels)
        self.assertEqual(count,0); self.assertEqual(total.item(),0)
        total.backward()
        for param in self.model.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertEqual(param.grad.abs().sum().item(),0)
        self.assertIsNone(accumulated_gradients(self.model,[p]))
        # 真实 AdamW 反例：零梯度仍会衰减；正确调用方不调用 step。
        weight = torch.nn.Parameter(torch.tensor([1.],dtype=torch.float64))
        optimizer = torch.optim.AdamW([weight],lr=0.1,weight_decay=0.1)
        weight.grad = torch.zeros_like(weight)
        optimizer.step()
        torch.testing.assert_close(weight,torch.tensor([0.99],dtype=torch.float64))

    def test_empty_microbatch_still_uses_global_denominator(self):
        # 窗口加入一个0目标微批不应稀释另一个有效微批的梯度。
        a = accumulated_gradients(self.model,[pack_documents([[2]]),pack_documents([[7,2]])]).clone()
        b = accumulated_gradients(self.model,[pack_documents([[7,2]])])
        torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-9)

    def test_loss_mask_removes_logits_gradient(self):
        # [1,3,4]logits中中间目标IGNORE，反传后该位置四个词分数梯度全0。
        logits = torch.randn(1,3,4,dtype=torch.float64,requires_grad=True)
        total,count = loss_sum(logits,torch.tensor([[1,IGNORE,2]]))
        (total/count).backward()
        self.assertEqual(logits.grad[0,1].abs().sum().item(),0)

    def test_clipping_per_microbatch_is_not_clipping_accumulated_gradient(self):
        # 用2和-1标量反例区别裁后求和/求和后裁剪，并核对非有限梯度报错。
        # 一维就足以反例：clip(2)+clip(-1)=0，但 clip(2-1)=1。
        clip = lambda g: g / max(1.,abs(g))
        self.assertEqual(clip(2.)+clip(-1.),0.)
        self.assertEqual(clip(2.-1.),1.)
        param = torch.nn.Parameter(torch.tensor([0.],dtype=torch.float64))
        param.grad = torch.tensor([3.],dtype=torch.float64)
        before = torch.nn.utils.clip_grad_norm_([param],1.,error_if_nonfinite=True)
        self.assertEqual(before.item(),3.)
        self.assertLessEqual(param.grad.norm().item(),1.)
        param.grad.fill_(float('inf'))
        with self.assertRaises(RuntimeError):
            torch.nn.utils.clip_grad_norm_([param],1.,error_if_nonfinite=True)

    def test_reject_invalid_and_oversized_documents(self):
        # 空语料/空篇、过长、无EOS、0/bool token及越界目标均须明确报错。
        for docs,size in (([],8),([[]],8),([[5,2]],1),([[5]],8),([[0,2]],8),([[True,2]],8)):
            with self.subTest(docs=docs,size=size), self.assertRaises(ValueError):
                pack_documents(docs,size)
        with self.assertRaises(ValueError):
            loss_sum(torch.zeros(1,1,4),torch.tensor([[5]]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
