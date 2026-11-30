import unittest

from scripts.ae.serving import serving_roofline as roofline
from scripts.ae.serving.serving_roofline import (
    interactivity_from_tpot_us,
    time_per_output_token_us,
    token_generation_speed_per_gpu,
)


class HardwareProfileTest(unittest.TestCase):
    def tearDown(self) -> None:
        roofline.configure_hardware_profile("h200")

    def test_gb200_profile_updates_compute_and_memory(self) -> None:
        profile = roofline.configure_hardware_profile("gb200")
        self.assertEqual(profile.peak_dense_bf16_tflops, 2_500.0)
        self.assertEqual(roofline.GPU_HBM_GB, 186.0)
        self.assertEqual(roofline.GPU_HBM_BYTES_PER_S, 8_000.0 * 1e9)
        self.assertEqual(roofline.HOST_DRAM_CAPACITY_GB, 240.0)
        self.assertEqual(roofline.HOST_DRAM_BW_GBPS, 256.0)

    def test_h200_remains_the_default_profile(self) -> None:
        profile = roofline.configure_hardware_profile("h200")
        self.assertEqual(profile.peak_dense_bf16_tflops, 989.0)
        self.assertEqual(roofline.GPU_HBM_GB, 141.0)


class TokenGenerationSpeedTest(unittest.TestCase):
    def test_normalizes_system_tokens_by_gpu_count(self) -> None:
        self.assertEqual(
            token_generation_speed_per_gpu(
                replicas=2,
                batch=4,
                output_tokens=128,
                decode_time_us=1_000_000,
                num_gpus=8,
            ),
            128.0,
        )

    def test_invalid_time_or_gpu_count_returns_zero(self) -> None:
        self.assertEqual(token_generation_speed_per_gpu(1, 1, 1, 0, 8), 0.0)
        self.assertEqual(token_generation_speed_per_gpu(1, 1, 1, 1, 0), 0.0)


class InteractivityTest(unittest.TestCase):
    def test_uses_reciprocal_time_per_output_token(self) -> None:
        tpot_us = time_per_output_token_us(
            decode_time_us=1_280_000,
            output_tokens=128,
        )
        self.assertEqual(tpot_us, 10_000.0)
        self.assertEqual(interactivity_from_tpot_us(tpot_us), 100.0)

    def test_invalid_tpot_inputs_return_noninteractive_values(self) -> None:
        self.assertEqual(time_per_output_token_us(0, 128), float("inf"))
        self.assertEqual(time_per_output_token_us(1, 0), float("inf"))
        self.assertEqual(interactivity_from_tpot_us(float("inf")), 0.0)
        self.assertEqual(interactivity_from_tpot_us(0), 0.0)


if __name__ == "__main__":
    unittest.main()
