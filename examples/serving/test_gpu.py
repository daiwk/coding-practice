"""CPU离线覆盖同一张量路径；CUDA测试无卡明确skip，不冒充GPU实跑。"""
import unittest
from unittest.mock import patch
import torch

from .gpu import quantized_demo, scheduled_demo, tensor_int4
from examples.foundations.attention import rope_demo, long_rope_demo
from llm_lab.distributed import cleanup, initialize


class TensorBackendTests(unittest.TestCase):
    """共享CPU/CUDA路径的数值与生命周期契约。"""
    def check_device(self, device):
        """设备字符串 -> None，四类结果及中间shape由实现内断言。"""
        for fn in (rope_demo, long_rope_demo):
            self.assertTrue(fn(device)["output_device"].startswith(device))
        result = scheduled_demo(device)
        self.assertTrue(result["tokens_identical"])
        self.assertEqual(result["live_request_caches"], 0)
        for case in ("weights", "kv"):
            self.assertTrue(quantized_demo(case, device)["device"].startswith(device))

    def test_cpu(self):
        self.check_device("cpu")

    def test_rope_default_cpu_and_result_contract(self):
        """省略device仍是CPU；原教学数值/返回类型和四项设备证据均保留。"""
        for fn in (rope_demo, long_rope_demo):
            result = fn()
            self.assertEqual(result, fn("cpu"))
            for key in ("device", "position_device", "reference_device", "output_device"):
                self.assertEqual(result[key], "cpu")
            self.assertTrue(all(not isinstance(value, torch.Tensor) for value in result.values()))
        result = rope_demo()
        self.assertEqual(result["input"], [1., 0., 2., 0.])
        self.assertEqual(len(result["rotated_at_3"]), 4)
        self.assertAlmostEqual(result["norm_squared"], 5.)
        self.assertAlmostEqual(result["relative_dot"], 4.952972446391183)
        result = long_rope_demo()
        self.assertEqual(result["PI_adjacent_phase_rad"], [.25, .0025])
        self.assertGreater(abs(result["stale_cache_dot"]-result["rebuilt_cache_dot"]), .1)

    @unittest.skipUnless(torch.cuda.is_available(), "需要CUDA；CPU CI不计作GPU验证")
    def test_cuda(self):
        self.check_device("cuda")

    def test_zero_and_odd_pack(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for data in ([[0., 0., 0.]], [[-7., 0., 7.]]):
                x = torch.tensor(data, dtype=torch.float64, device=device)
                packed, _, restored = tensor_int4(x)
                self.assertEqual(packed.numel(), 2)
                self.assertEqual(int(packed[-1]) >> 4, 0)
                torch.testing.assert_close(restored, x)

    def test_no_silent_cuda_fallback(self):
        with patch("torch.cuda.is_available", return_value=False):
            for fn in (scheduled_demo, quantized_demo):
                with self.assertRaisesRegex(RuntimeError, "CUDA"):
                    fn(device="cuda")

    def test_cleanup_idempotent_and_no_barrier(self):
        with patch("llm_lab.distributed.dist.is_initialized", side_effect=[True, False]), \
             patch("llm_lab.distributed.dist.destroy_process_group") as destroy, \
             patch("llm_lab.distributed.dist.barrier") as barrier:
            cleanup()
            cleanup()
            destroy.assert_called_once_with()
            barrier.assert_not_called()

    def test_nccl_uses_lazy_initialization(self):
        env = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2",
               "MASTER_ADDR": "localhost", "MASTER_PORT": "29500"}
        with patch.dict("os.environ", env), \
             patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.device_count", return_value=2), \
             patch("torch.cuda.set_device"), \
             patch("torch.distributed.is_nccl_available", return_value=True), \
             patch("torch.distributed.init_process_group") as init:
            initialize("fsdp", "cuda", "nccl")
            init.assert_called_once_with("nccl")


if __name__ == "__main__":
    unittest.main()
