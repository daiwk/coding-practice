"""无需 pytest 的可重复算法检查：python -m llm_lab.checks。"""
import math
from pathlib import Path
import tempfile
import unittest

import torch

from .common import seed_all
from .diagnostics import pass_at_k
from .model import ModelConfig, TinyLM, add_lora, causal_mask, load_model
from .posttrain import completion_batch, dpo_loss, group_advantages, clipped_policy_loss
from .retrieval import Index, evidence


class AlgorithmChecks(unittest.TestCase):
    def setUp(self):
        seed_all()

    def test_cached_mask_offsets(self):
        mask = causal_mask(2, 5, "cpu", offset=3)
        self.assertEqual(mask.sum(1).tolist(), [4, 5])
        self.assertFalse(mask[0, 4])

    def test_prompt_and_padding_never_supervised(self):
        tokens, labels = completion_batch(["long prompt:", "x:"], ["7", "12"], "cpu")
        self.assertTrue((labels[0, :12] == -100).all())
        self.assertEqual(labels[0, 12:].tolist(), [55, 10])
        self.assertTrue((labels[1, 5:] == -100).all())
        self.assertEqual(labels[1, 2:5].tolist(), [49, 50, 10])
        self.assertEqual(tokens.shape, labels.shape)

    def test_dpo_initial_loss_and_gradient_direction(self):
        chosen = torch.tensor([0.0], requires_grad=True)
        rejected = torch.tensor([0.0], requires_grad=True)
        reference = torch.tensor([0.0])
        loss, _ = dpo_loss(chosen, rejected, reference, reference, beta=0.1)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        self.assertLess(chosen.grad.item(), 0)
        self.assertGreater(rejected.grad.item(), 0)

    def test_grpo_zero_variance_and_centering(self):
        rewards = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        advantages, std = group_advantages(rewards)
        self.assertTrue(torch.isfinite(advantages).all())
        self.assertEqual(advantages[:2].abs().sum().item(), 0)
        torch.testing.assert_close(advantages.mean(1), torch.zeros(3), atol=1e-6, rtol=0)
        self.assertEqual(std[:2].sum().item(), 0)

    def test_ppo_clipping_uses_pessimistic_objective(self):
        new = torch.tensor([math.log(2), math.log(0.5)])
        loss, fraction = clipped_policy_loss(new, torch.zeros(2), torch.tensor([1.0, -1.0]))
        # +优势高ratio裁到1.2；-优势低ratio裁到0.8。
        self.assertAlmostEqual(loss.item(), -0.2, places=6)
        self.assertEqual(fraction.item(), 1.0)

    def test_lora_frozen_base_and_checkpoint_roundtrip(self):
        model = TinyLM(ModelConfig(dim=32, heads=2, kv_heads=1, hidden_dim=64, layers=1))
        base = model.blocks[0].attn.q_proj.weight.detach().clone()
        add_lora(model, rank=4, alpha=8)
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
        tokens = torch.randint(0, 256, (2, 5))
        model(tokens)[0].square().mean().backward()
        optimizer.step()
        torch.testing.assert_close(model.blocks[0].attn.q_proj.base.weight, base, atol=0, rtol=0)
        self.assertGreater(model.blocks[0].attn.q_proj.b.abs().sum().item(), 0)
        with tempfile.TemporaryDirectory(prefix="llm-practice-") as directory:
            path = Path(directory) / "model.pt"
            torch.save({"config": vars(model.config), "model": model.state_dict(),
                        "lora_rank": 4, "lora_targets": ["q_proj", "v_proj"]}, path)
            restored = load_model(path)
            torch.testing.assert_close(model(tokens)[0], restored(tokens)[0], atol=0, rtol=0)

    def test_unequal_token_counts_require_global_denominator(self):
        # 两个副本的 loss_sum 为w和9w，token数分别为1和3。
        # DDP平均梯度时，各副本反传 world*sum/global_count 才匹配全集均值。
        w = torch.tensor(2.0, requires_grad=True)
        rank0, rank1 = 2 * w / 4, 2 * (9 * w) / 4
        distributed_gradient = torch.autograd.grad((rank0 + rank1) / 2, w)[0]
        reference_gradient = torch.autograd.grad((w + 9 * w) / 4, w)[0]
        torch.testing.assert_close(distributed_gradient, reference_gradient)
        biased = torch.autograd.grad((w / 1 + 9 * w / 3) / 2, w)[0]
        self.assertNotEqual(biased.item(), reference_gradient.item())

    def test_pass_at_k_and_unknown_evidence(self):
        self.assertAlmostEqual(pass_at_k(8, 2, 4), 1 - 15 / 70)
        index = Index([{"id": "a", "text": "attention uses a causal mask"}])
        answer = evidence(index, "zzzzzz", 1)
        self.assertEqual(answer["evidence"], [])
        self.assertIn("未找到证据", answer["answer"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
