"""CPU double 数值对拍；不依赖 pytest。"""
import math
import unittest

import torch
from torch.autograd import gradcheck

from examples import reward_audit, run
from losses import completion_scores, dpo_loss, group_advantages, grpo_loss, sft_loss


class LossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_sft_shift_variable_padding_and_grad(self):
        x = torch.zeros(2, 5, 4, dtype=torch.double, requires_grad=True)
        y = torch.tensor([[-100, -100, 2, 3, -100], [-100, 1, -100, -100, -100]])
        sums, counts = completion_scores(x, y)
        torch.testing.assert_close(sums, torch.tensor([-2*math.log(4), -math.log(4)], dtype=torch.double))
        self.assertEqual(counts.tolist(), [2, 1])
        loss = sft_loss(x, y)
        self.assertAlmostEqual(loss.item(), math.log(4))
        loss.backward()
        self.assertAlmostEqual(x.grad[0, 1, 2].item(), -0.25)
        self.assertEqual(x.grad[0, 0].abs().sum().item(), 0)
        self.assertEqual(x.grad[:, -1].abs().sum().item(), 0)
        self.assertTrue(gradcheck(lambda z: sft_loss(z, y), (x.detach().requires_grad_(),)))
        padded = torch.cat([x.detach(), torch.full((2, 3, 4), 77., dtype=torch.double)], 1)
        padded_y = torch.cat([y, torch.full((2, 3), -100)], 1)
        torch.testing.assert_close(sft_loss(padded, padded_y), loss)

    def test_empty_sft_and_bad_labels(self):
        x = torch.zeros(1, 3, 4)
        y = torch.full((1, 3), -100)
        self.assertEqual(completion_scores(x, y)[1].item(), 0)
        with self.assertRaises(ValueError): sft_loss(x, y)
        y[0, 1] = 4
        with self.assertRaises(ValueError): completion_scores(x, y)

    def test_dpo_formula_gradient_reference_and_common_shift(self):
        c, r, rc, rr = [torch.tensor([v], dtype=torch.double, requires_grad=True)
                         for v in (-2., -3., -2.5, -2.5)]
        loss, m = dpo_loss(c, r, rc, rr, beta=.2)
        self.assertAlmostEqual(loss.item(), math.log1p(math.exp(-.2)))
        loss.backward()
        self.assertAlmostEqual(c.grad.item(), -.2/(1+math.exp(.2)))
        self.assertAlmostEqual(r.grad.item(), -c.grad.item())
        self.assertIsNone(rc.grad)
        self.assertIsNone(rr.grad)
        torch.testing.assert_close(dpo_loss(c-10, r-10, rc, rr, .2)[0], loss)
        self.assertTrue(gradcheck(lambda a,b: dpo_loss(a,b,rc,rr,.2)[0], (c,r)))
        with self.assertRaises(ValueError): dpo_loss(c,r,rc,rr,0)

    def test_dpo_sequence_sum_not_mean(self):
        # chosen 两个 token，rejected 一个；均值换目标会把原本劣势的 chosen 变优势。
        c, r = torch.tensor([-2.]), torch.tensor([-1.5])
        zero = torch.zeros(1)
        self.assertLess(dpo_loss(c,r,zero,zero)[1].item(), 0)
        self.assertGreater(dpo_loss(c/2,r,zero,zero)[1].item(), 0)

    def test_group_ties_g1_and_locality(self):
        r = torch.tensor([[1.,0.],[9.,9.]], requires_grad=True)
        a = group_advantages(r)
        torch.testing.assert_close(a, torch.tensor([[1.,-1.],[0.,0.]]), atol=3e-6, rtol=0)
        self.assertFalse(a.requires_grad)
        self.assertEqual(group_advantages(torch.ones(2,1)).abs().sum().item(), 0)
        torch.testing.assert_close(group_advantages(r+100), a)
        torch.testing.assert_close(group_advantages(r, scale=False), torch.tensor([[.5,-.5],[0.,0.]]))

    def test_clipping_sign_and_detached_old_ref_adv(self):
        # 正优势高比率、负优势低比率才进入平台，另两个方向仍有梯度。
        old = torch.full((1,4,1), -2., dtype=torch.double, requires_grad=True)
        ref = old.detach().clone().requires_grad_()
        new = (old.detach()+torch.tensor([1.5,.5,.5,1.5], dtype=torch.double).log().reshape(1,4,1)).requires_grad_()
        a = torch.tensor([[1.,-1.,1.,-1.]], dtype=torch.double, requires_grad=True)
        loss, s = grpo_loss(new, old, ref, a, torch.ones_like(new,dtype=torch.bool), beta=0)
        loss.backward()
        torch.testing.assert_close(new.grad.flatten(), torch.tensor([0.,0.,-.125,.375], dtype=torch.double))
        self.assertEqual(s['clip_fraction'].item(), 1)
        self.assertIsNone(old.grad); self.assertIsNone(ref.grad); self.assertIsNone(a.grad)

    def test_reductions_and_padding(self):
        old = torch.full((1,2,3), -2., dtype=torch.double)
        new = old.clone().requires_grad_()
        a = torch.tensor([[1.,-1.]], dtype=torch.double)
        mask = torch.tensor([[[True,True,True],[True,False,False]]])
        seq, _ = grpo_loss(new,old,old,a,mask,beta=0)
        tok, _ = grpo_loss(new,old,old,a,mask,beta=0,reduction='token')
        self.assertEqual(seq.item(),0)
        self.assertEqual(tok.item(),-.5)
        dirty = new.detach().clone(); dirty[~mask]=1e6; dirty.requires_grad_()
        torch.testing.assert_close(grpo_loss(dirty,old,old,a,mask)[0],seq)
        self.assertTrue(gradcheck(lambda z: grpo_loss(z,old,old,a,mask)[0], (new,)))

    def test_kl_and_invalid_cases(self):
        old = torch.full((1,2,1), -2., dtype=torch.double)
        new = (old+.1).requires_grad_()
        a = torch.zeros(1,2,dtype=torch.double)
        mask = torch.ones_like(old,dtype=torch.bool)
        loss, s = grpo_loss(new,old,old,a,mask,beta=1)
        self.assertAlmostEqual(loss.item(), math.exp(-.1)+.1-1)
        self.assertGreater(loss.item(),0)
        loss.backward(); self.assertGreater(new.grad.abs().sum().item(),0)
        with self.assertRaises(ValueError): grpo_loss(new,old,old,a,~mask)
        with self.assertRaises(ValueError): grpo_loss(new,old,old,a,mask,reduction='unknown')
        with self.assertRaises(ValueError): grpo_loss(new+1000,old,old,a,mask)
        with self.assertRaises(ValueError): group_advantages(torch.tensor([[float('nan')]]))

    def test_diagnostic_evidence(self):
        result = run()
        self.assertEqual(result['grpo']['pg_gradient_max'], 0)
        self.assertGreater(result['grpo']['regularized_gradient_max'], 0)
        audit = reward_audit()
        self.assertGreater(audit['after']['proxy_reward'],audit['before']['proxy_reward'])
        self.assertLess(audit['after']['ood_accuracy'],audit['before']['ood_accuracy'])

    def test_diagnosis_single_variable_recovery(self):
        old = torch.full((1,2,1), -2., dtype=torch.double)
        new = old.clone().requires_grad_()  # 只把 ratio 从平台恢复为 1
        a = group_advantages(torch.tensor([[1.,0.]], dtype=torch.double))
        mask = torch.ones_like(old, dtype=torch.bool)
        pg, _ = grpo_loss(new,old,old,a,mask,beta=0)
        gradient = torch.autograd.grad(pg,new)[0]
        self.assertGreater(gradient.abs().max().item(), .49)
        # 同奖励把 PG 消掉；单独打开 KL，偏离 reference 时梯度恢复。
        tied = group_advantages(torch.ones(1,2,dtype=torch.double))
        shifted = (old+.1).requires_grad_()
        zero, _ = grpo_loss(shifted,old,old,tied,mask,beta=0)
        self.assertEqual(torch.autograd.grad(zero,shifted)[0].abs().sum().item(),0)
        regularized, _ = grpo_loss(shifted,old,old,tied,mask,beta=.04)
        self.assertGreater(torch.autograd.grad(regularized,shifted)[0].abs().sum().item(),0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
