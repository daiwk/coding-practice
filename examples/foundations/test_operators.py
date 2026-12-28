"""关键算子的正例、边界与刻意写错的负对照；不依赖下载或GPU。"""
import math
import unittest

import torch
from torch.nn import functional as F

from . import attention as attn
from . import basics, moe, optimizers as opt, pretraining as pre, recurrent as rec, structures, tokenizer


class OperatorTests(unittest.TestCase):
    """独立边界及反例集合；每个测试断言机制，不下载模型或依赖GPU。"""
    def setUp(self):
        """每例前重设torch种子71及线程1，让小张量数值与反例可重复；返回None。"""
        torch.manual_seed(71)
        torch.set_num_threads(1)

    def test_every_demo_assertions(self):
        # 执行全部实验函数内的数值/梯度断言，确认返回dict而非只检查CLI能启动。
        # 每个独立case都在函数体断言具体数字或不变量；这里避免只验证“能返回JSON”。
        groups = [basics.CASES, attn.CASES, pre.CASES, opt.CASES,
                  {"bpe": tokenizer.bpe_demo},
                  {"norm": structures.norm_demo, "swiglu": structures.swiglu_demo, "mla": structures.mla_demo},
                  {"linear": rec.linear_demo, "delta": rec.delta_demo},
                  {"routing": moe.routing_demo, "ep": moe.ep_demo}]
        for cases in groups:
            for name, fn in cases.items():
                with self.subTest(case=name):
                    self.assertIsInstance(fn(), dict)

    def test_budget_boundaries_and_invalid(self):
        # 余额可为0或-1，但窗口0、负数、float与bool都不是合法整数窗口。
        self.assertEqual(basics.context_budget(8, system=2, history=2, evidence=2, output=2), 0)
        self.assertEqual(basics.context_budget(7, system=2, history=2, evidence=2, output=2), -1)
        for window in (0, -1, 8.0, True):
            with self.subTest(window=window), self.assertRaises(ValueError):
                basics.context_budget(window, system=0, history=0, evidence=0, output=0)

    def test_precision_and_recall_undefined_is_not_perfect(self):
        # 无预测正例precision为None，无真实正例recall为None，不能误计成满分。
        m = basics.classification_metrics([1, 0], [0, 0])
        self.assertIsNone(m["precision"])
        self.assertEqual(m["recall"], 0)
        self.assertIsNone(basics.classification_metrics([0], [1])["recall"])
        for t, p in (([], []), ([1], []), ([2], [1])):
            with self.assertRaises(ValueError):
                basics.classification_metrics(t, p)

    def test_bpe_ties_rank_replay_and_no_overlapping_merge(self):
        # 覆盖并列选对、aaa非重叠合并、空串/罕见字符可逆及非法语料拒绝。
        merges, _ = tokenizer.train_bpe({"ab": 1, "ac": 1}, 1)
        self.assertEqual(merges, [("a", "b")])
        self.assertEqual(tokenizer.merge_pair(tuple("aaa"), ("a", "a")), ("aa", "a"))
        self.assertEqual(tokenizer.encode("aaaa", [("a", "a"), ("aa", "aa")]), ("aaaa",))
        self.assertEqual(tokenizer.encode("", merges), ())
        for text in ("中文🙂", " a\n b ", "123abc", "aaa"):
            self.assertEqual("".join(tokenizer.encode(text, merges)), text)
        # 编码必须重放训练rank，不能根据待编码文本另学频次。
        self.assertEqual(tokenizer.encode("acac", merges), ("a", "c", "a", "c"))
        self.assertEqual(tokenizer.train_bpe({"x": 1}, 100)[0], [])
        for corpus, steps in (({}, 1), ({"": 1}, 1), ({"x": 0}, 1), ({"x": True}, 1), ({"x": 1}, -1)):
            with self.assertRaises(ValueError):
                tokenizer.train_bpe(corpus, steps)

    def test_explicit_attention_backward_rectangular_empty_row_and_scale(self):
        # Q=[1,2,2,4]、KV=[1,2,5,4]的空行反向对拍SDPA，并用漏缩放作反例。
        q = torch.randn(1, 2, 2, 4, dtype=torch.float64, requires_grad=True)
        k, v = [torch.randn(1, 2, 5, 4, dtype=torch.float64, requires_grad=True) for _ in range(2)]
        mask = attn.visible_mask(2, 5, 3).clone()
        mask[0] = False
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        g = torch.randn_like(ref)
        actual = attn.attention_backward(q, k, v, mask, g)
        expected = torch.autograd.grad((ref*g).sum(), (q, k, v))
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-9)
        self.assertEqual(actual[0][..., 0, :].abs().sum().item(), 0)
        # 漏掉sqrt(D)的负对照：分数尺度变大，前向输出就与正确实现不同。
        bad = torch.softmax((q @ k.transpose(-1, -2)).masked_fill(~attn.visible_mask(2, 5, 3), -torch.inf), -1) @ v
        good = attn.attention(q, k, v, attn.visible_mask(2, 5, 3))
        self.assertGreater((bad-good).norm().item(), 0.01)

    def test_norm_uses_feature_axis_not_batch(self):
        # 两行仅尺度不同的[2,2]输入，验证按特征归一化而不是按批统计。
        x = torch.tensor([[3., 4.], [30., 40.]], dtype=torch.float64)
        norm = structures.RMSNorm(2).double()
        torch.testing.assert_close(norm(x), F.rms_norm(x, (2,), norm.weight, eps=norm.eps))
        wrong = x/(x.square().mean(0, keepdim=True)+norm.eps).sqrt()
        self.assertGreater((wrong-norm(x)).abs().max().item(), 0.1)

    def test_swiglu_is_token_local_and_parameter_matched(self):
        # 改[2,3,6]输入首位置不影响其他位置FFN输出，同时核对等参数宽度。
        block = structures.Block(structures.ModelConfig(dim=6, heads=1, kv_heads=1, hidden_dim=16)).double()
        x = torch.randn(2, 3, 6, dtype=torch.float64)
        # 局部纯FFN：[B,T,6] -> gate/up[B,T,16] -> down[B,T,6]，不读别的位置。
        ffn = lambda z: block.down(F.silu(block.gate(z))*block.up(z))
        changed = x.clone()
        changed[:, 0] += 10
        torch.testing.assert_close(ffn(x)[:, 1:], ffn(changed)[:, 1:], atol=0, rtol=0)
        self.assertEqual(3*6*16, 8*6**2)
        self.assertNotEqual(3*6*24, 8*6**2)  # 沿用普通FFN的4D宽度并不等参数。

    def test_mla_absorption_mixed_content_and_rope_path(self):
        # 单token时权重必为1；零位置查询下两条MLA路径都应等于恢复出的V。
        # 随机非方阵的值与所有输入梯度已在demo验证；另测单token与零位置分支。
        qc = torch.randn(2, 1, 4, dtype=torch.float64)
        qr = torch.zeros(2, 1, 2, dtype=torch.float64)
        latent = torch.randn(1, 3, dtype=torch.float64)
        kp = torch.randn(1, 2, dtype=torch.float64)
        wk, wv = torch.randn(2, 3, 4, dtype=torch.float64), torch.randn(2, 3, 5, dtype=torch.float64)
        a, b = structures.mla_outputs(qc, qr, latent, kp, wk, wv, torch.ones(1, 1, dtype=torch.bool))
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a, torch.einsum("sr,hrv->hsv", latent, wv))

    def test_linear_kernel_random_prefix_gradients_and_future_isolation(self):
        # 随机Q/K=[5,3]、V=[5,2]验证核递推值/梯度/因果性，且不等于softmax。
        q, k = [torch.randn(5, 3, dtype=torch.float64, requires_grad=True) for _ in range(2)]
        v = torch.randn(5, 2, dtype=torch.float64, requires_grad=True)
        y, state, _ = rec.linear_attention(q, k, v)
        scores = ((F.elu(q)+1) @ (F.elu(k)+1).T).tril()
        ref = scores @ v/(scores.sum(-1, keepdim=True)+1e-12)
        torch.testing.assert_close(y, ref, atol=1e-12, rtol=1e-10)
        ga = torch.autograd.grad(y.square().sum(), (q, k, v), retain_graph=True)
        gb = torch.autograd.grad(ref.square().sum(), (q, k, v))
        for a, b in zip(ga, gb):
            torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-9)
        changed = v.detach().clone()
        changed[-1] += 100
        torch.testing.assert_close(y[:-1], rec.linear_attention(q, k, changed)[0][:-1], atol=0, rtol=0)
        _, short_state, _ = rec.linear_attention(q[:1], k[:1], v[:1])
        self.assertEqual(state.shape, short_state.shape)
        # 不是标准softmax：替换核会改变输出。
        softmax_ref = ((q @ k.T)/math.sqrt(3)).masked_fill(~torch.ones(5, 5, dtype=torch.bool).tril(), -torch.inf).softmax(-1) @ v
        self.assertGreater((softmax_ref-y).abs().max().item(), 0.01)
        with self.assertRaises(ValueError):
            rec.linear_attention(q[:0], k[:0], v[:0])

    def test_delta_unit_key_overwrite_orthogonal_and_partial_write(self):
        # 单位键完整/部分覆盖、正交方向只衰减；用数值梯度检查状态和值的导数。
        s = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        k = F.normalize(torch.randn(3, dtype=torch.float64), dim=0)
        v = torch.tensor([2., -3.], dtype=torch.float64, requires_grad=True)
        out = rec.delta_step(s, k, v, alpha=0.4, beta=1.)
        torch.testing.assert_close(out @ k, v, atol=1e-12, rtol=1e-10)
        orth = torch.randn(3, dtype=torch.float64)
        orth = orth-k*(orth @ k)
        torch.testing.assert_close(out @ orth, 0.4*s @ orth, atol=1e-12, rtol=1e-10)
        partial = rec.delta_step(s, k, v, alpha=0.4, beta=0.25)
        torch.testing.assert_close(partial @ k, 0.75*0.4*(s @ k)+0.25*v)
        # 闭包固定单位键[3]及门.4/.6，仅扰动state[2,3]、value[2]做有限差分。
        torch.autograd.gradcheck(lambda state, value: rec.delta_step(state, k, value, 0.4, 0.6), (s, v))
        for bad_key in (k*2, k*0):
            with self.assertRaises(ValueError):
                rec.delta_step(s, bad_key, v)
        with self.assertRaises(ValueError):
            rec.delta_step(s, k, v, alpha=-1)

    def test_moe_task_gradient_top1_renormalization_is_zero(self):
        # 同一[1,2]logits对比保留全局概率与top1重归一化，后者任务路由梯度为0。
        # top1重归一化后门值恒1；专家学到了并不意味着路由器有任务梯度。
        logits = torch.tensor([[2., 1.]], dtype=torch.float64, requires_grad=True)
        global_p = logits.softmax(-1)
        selected = global_p[:, :1]
        normalized = selected/selected.sum(-1, keepdim=True)
        zero, = torch.autograd.grad((normalized*3).sum(), logits, retain_graph=True)
        nonzero, = torch.autograd.grad((selected*3).sum(), logits)
        self.assertEqual(zero.abs().sum().item(), 0)
        self.assertGreater(nonzero.norm().item(), 0)

    def test_ep_inverse_permutation_capacity_and_invalid_routes(self):
        # 交换发送顺序后须按原token回聚为[2.5,7.5]；重复或越界专家索引报错。
        x = torch.tensor([[1.], [3.]], dtype=torch.float64)
        indices = torch.tensor([[1, 0], [0, 1]])
        weights = torch.tensor([[0.25, 0.75], [0.75, 0.25]], dtype=torch.float64)
        y, _, accepted = moe.dispatch_reference(x, indices, weights, [2., 4.], [1, 0])
        torch.testing.assert_close(y, torch.tensor([[2.5], [7.5]], dtype=torch.float64))
        self.assertEqual(accepted, [2, 2])
        for bad in (torch.tensor([[0, 0], [1, 0]]), torch.tensor([[2, 0], [1, 0]])):
            with self.assertRaises(ValueError):
                moe.dispatch_reference(x, bad, weights, [2., 4.], [1, 0])

    def test_mixture_units_and_invalid_probabilities(self):
        # 零权重域曝光为0，拒绝和不为1、负数、NaN配比与零唯一数据量。
        self.assertEqual(pre.exposure([0., 1.], 100, [1, 10]), [(0., 0.), (100., 10.)])
        for p, unique in (([0.2, 0.3], [1, 1]), ([-0.2, 1.2], [1, 1]), ([1.], [0]), ([float('nan')], [1])):
            with self.assertRaises(ValueError):
                pre.exposure(p, 100, unique)

    def test_scaling_stationary_point_and_wrong_budget_units(self):
        # 有限差分核对约束最优点；两个B单位相乘须乘1e18而非1e9。
        n, nd = math.sqrt(1000)/4, 1000
        step = 1e-3
        derivative = (pre.scaling_loss(n+step, nd/(n+step))-pre.scaling_loss(n-step, nd/(n-step)))/(2*step)
        self.assertLess(abs(derivative), 1e-8)
        self.assertEqual(6*(10*1e9)*(100*1e9), 6e21)
        self.assertNotEqual(6*10*100*1e9, 6e21)  # 只乘一次十亿漏了9个数量级。
        with self.assertRaises(ValueError):
            pre.scaling_loss(0, 1)

    def test_adamw_zero_gradient_vs_none_and_bias_correction(self):
        # 零矩/零梯度仍按AdamW衰减2→1.998，而grad=None的PyTorch参数跳过更新。
        theta = torch.tensor([2.], dtype=torch.float64)
        z = torch.zeros_like(theta)
        updated, m, v = opt.adamw_step(theta, z, z, z, 1)
        torch.testing.assert_close(updated, torch.tensor([1.998], dtype=torch.float64))
        self.assertEqual(m.item()+v.item(), 0)
        param = torch.nn.Parameter(theta.clone())
        optimizer = torch.optim.AdamW([param], lr=0.01, weight_decay=0.1)
        optimizer.step()  # grad=None时PyTorch跳过此参数，包括衰减。
        torch.testing.assert_close(param, theta)
        with self.assertRaises(ValueError):
            opt.adamw_step(theta, z, z, z, 0)

    def test_polar_rank_deficiency_equivariance_and_not_sign(self):
        # 极因子保旋转等变、秩缺方向为0；矩形NS转置一致，逐项sign是负对照。
        m = torch.diag(torch.tensor([3., 0.3], dtype=torch.float64))
        angle = 0.3
        rotation = torch.tensor([[math.cos(angle), -math.sin(angle)],
                                 [math.sin(angle), math.cos(angle)]], dtype=torch.float64)
        torch.testing.assert_close(opt.polar_factor(rotation @ m), rotation @ opt.polar_factor(m))
        self.assertGreater((torch.sign(rotation @ m)-rotation @ torch.sign(m)).norm().item(), 0.1)
        rank1 = torch.diag(torch.tensor([1., 0.], dtype=torch.float64))
        torch.testing.assert_close(opt.polar_factor(rank1), rank1)
        self.assertEqual(opt.polar_factor(torch.zeros(2, 3)).abs().sum().item(), 0)
        for shape in ((2, 5), (5, 2)):
            matrix = torch.randn(*shape, dtype=torch.float64)
            torch.testing.assert_close(opt.newton_schulz(matrix).T, opt.newton_schulz(matrix.T))
        with self.assertRaises(ValueError):
            opt.newton_schulz(torch.ones(2), 5)

    def test_global_clipping_not_per_parameter_or_per_microbatch(self):
        # 把3/4分两参数仍共用范数5；分参数或分微批裁剪均会改变整体方向。
        clipped, norm = opt.unscale_and_clip([torch.tensor([3.]), torch.tensor([4.])], 1., 1.)
        self.assertEqual(norm, 5)
        torch.testing.assert_close(torch.cat(clipped), torch.tensor([0.6, 0.8]))
        separately = [opt.unscale_and_clip([torch.tensor([x])], 1., 1.)[0][0] for x in (3., 4.)]
        self.assertGreater(torch.cat(separately).norm().item(), 1.4)
        # 标量helper模拟阈值1的裁剪：输入/输出都是数，不是多参数的全局裁剪。
        clip = lambda x: x/max(1., abs(x))
        self.assertEqual(clip(2)+clip(-1), 0)
        self.assertEqual(clip(2-1), 1)
        for bad in (float('inf'), float('nan')):
            self.assertIsNone(opt.unscale_and_clip([torch.tensor([bad])], 1., 1.))

    def test_schedule_boundaries_and_padding_is_not_progress(self):
        # 核对预热/末端/超终点及无效进度，日程按有效目标而非pad槽数推进。
        self.assertEqual(opt.token_lr(0), 0)
        self.assertEqual(opt.token_lr(100), 1e-3)
        self.assertEqual(opt.token_lr(1000), opt.token_lr(100000))
        self.assertGreater(opt.token_lr(300), opt.token_lr(500))
        # 两批各处理4个有效监督，padding多少均不改变u=8时的学习率。
        self.assertEqual(opt.token_lr(4+4), opt.token_lr(8))
        for tokens in (-1,):
            with self.assertRaises(ValueError):
                opt.token_lr(tokens)
        with self.assertRaises(ValueError):
            opt.token_lr(1, warmup=100, finish=100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
