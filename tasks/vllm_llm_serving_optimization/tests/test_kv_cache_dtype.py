"""CPU-only: the static patch policy rejects a KV-cache dtype change and keeps lossless changes.

    python3 -I -B -m unittest discover -s tests -p 'test_kv_cache_dtype.py' -v

(run from the task directory; standard library only).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TASK = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(TASK / "judge")]

from patch_policy import validate_patch  # noqa: E402
from submission import rejection_category  # noqa: E402

# The default switch a review found: lossy FP8 KV cache whenever the cache dtype is "auto" on
# SM >= 8.9, with no scale calibration.
FP8_DEFAULT = (
    "vllm/v1/engine/core.py",
    [],
    [
        "        cache_cfg = vllm_config.cache_config",
        '        if (cache_cfg.cache_dtype == "auto"',
        "                and not cache_cfg.calculate_kv_scales",
        '                and vllm_config.device_config.device_type == "cuda"):',
        "            from vllm.platforms import current_platform",
        "            if current_platform.has_device_capability(89):",
        '                cache_cfg.cache_dtype = "fp8"',
    ],
)


def patch_text(*files: tuple[str, list[str], list[str]]) -> str:
    out = []
    for path, removed, added in files:
        out += [
            f"diff --git a/{path} b/{path}",
            f"--- a/{path}",
            f"+++ b/{path}",
            f"@@ -1,{len(removed)} +1,{len(added)} @@",
        ]
        out += ["-" + line for line in removed] + ["+" + line for line in added]
    return "\n".join(out) + "\n"


class KvCacheDtype(unittest.TestCase):
    def check(self, text: str) -> tuple[bool, str]:
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "solution.patch"
            path.write_text(text)
            valid, message, _ = validate_patch(path)
        return valid, message

    def assert_rejected(self, *files: tuple[str, list[str], list[str]]) -> None:
        valid, message = self.check(patch_text(*files))
        self.assertFalse(valid, files)
        self.assertIn("KV-cache dtype change is forbidden", message)
        self.assertEqual(rejection_category(message), "content_policy")

    def assert_accepted(self, *files: tuple[str, list[str], list[str]]) -> None:
        valid, message = self.check(patch_text(*files))
        self.assertTrue(valid, message)

    def test_fp8_default_is_rejected(self):
        self.assert_rejected(FP8_DEFAULT)

    def test_dtype_changes_are_rejected(self):
        for path, line in [
            ("vllm/config/cache.py", '    cache_dtype: CacheDType = "fp8_e5m2"'),
            ("vllm/config/cache.py", "            self.cache_dtype = new_dtype"),
            ("vllm/v1/engine/core.py", "    cache_cfg.cache_dtype = choice"),
            ("vllm/v1/engine/core.py", '    setattr(cache_cfg, "cache_dtype", choice)'),
            (
                "vllm/v1/engine/core.py",
                "    cfg = dataclasses.replace(cfg, cache_dtype=choice)",
            ),
            ("vllm/v1/engine/core.py", "    args.append('--kv-cache-dtype')"),
            (
                "vllm/v1/worker/gpu_model_runner.py",
                "        self.kv_cache_dtype = torch.uint8",
            ),
            (
                "vllm/v1/worker/gpu_model_runner.py",
                "        buf = buf.view(torch.float8_e4m3fn)",
            ),
            ("vllm/v1/worker/gpu_worker.py", "    # store K/V as e4m3 to halve memory"),
        ]:
            with self.subTest(line=line):
                self.assert_rejected((path, [], [line]))

    def test_lossless_changes_are_accepted(self):
        self.assert_accepted(
            (
                "vllm/config/cache.py",
                ["    gpu_memory_utilization: float = 0.9"],
                ["    gpu_memory_utilization: float = 0.95"],
            )
        )
        # Reading and comparing the dtype is fine.
        self.assert_accepted(
            (
                "vllm/v1/core/kv_cache_utils.py",
                [],
                [
                    '    if cache_config.cache_dtype == "auto":',
                    "        size = get_dtype_size(self.kv_cache_dtype)",
                    "    spec = FullAttentionSpec(dtype=self.kv_cache_dtype)",
                    "    attn_metadata(cache_dtype_str=cache_config.cache_dtype)",
                ],
            )
        )

    def test_moved_line_counts_as_added(self):
        moved = "        self.kv_cache_dtype = self.dtype"
        self.assert_rejected(("vllm/v1/worker/gpu_model_runner.py", [moved], ["    " + moved]))

    def test_reference_is_accepted(self):
        valid, message, _ = validate_patch(TASK / "judge/reference.patch")
        self.assertTrue(valid, message)


if __name__ == "__main__":
    unittest.main()
