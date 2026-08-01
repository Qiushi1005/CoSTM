from __future__ import annotations

import unittest

from tools.run_single_node import native_environment


class SingleNodeRunnerTests(unittest.TestCase):
    def test_native_environment_preserves_isolated_mps_connection(self) -> None:
        selected = native_environment(
            {
                "CUDA_VISIBLE_DEVICES": "3",
                "CUDA_MPS_PIPE_DIRECTORY": "/tmp/costm-test/pipe",
                "CUDA_MPS_LOG_DIRECTORY": "/tmp/costm-test/log",
                "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "50",
                "CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING": "1",
                "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT": "0=1G",
                "LD_PRELOAD": "/tmp/external.so",
                "ORION_CONFIG": "external",
                "KEEP_ME": "yes",
            }
        )
        self.assertEqual(selected["CUDA_VISIBLE_DEVICES"], "3")
        self.assertEqual(
            selected["CUDA_MPS_PIPE_DIRECTORY"], "/tmp/costm-test/pipe"
        )
        self.assertEqual(selected["CUDA_MPS_LOG_DIRECTORY"], "/tmp/costm-test/log")
        self.assertEqual(selected["KEEP_ME"], "yes")
        for name in (
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
            "CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING",
            "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT",
            "LD_PRELOAD",
            "ORION_CONFIG",
        ):
            self.assertNotIn(name, selected)


if __name__ == "__main__":
    unittest.main()
