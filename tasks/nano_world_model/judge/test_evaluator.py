"""CPU checks of the judge's scoring and beat rule: python3 -m unittest (in judge/).

The final-suite rows are measured ones, per clip (psnr, ssim, lpips, psnr_motion, lpips_motion):
the trusted reference; the context frame copied into every future frame; a sampler that keeps the
context frame in static regions; and two submitted samplers that predict the motion.
"""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
with mock.patch.dict(sys.modules, {
    "fcs2_verifier_gpu": types.SimpleNamespace(SandboxResult=None, SandboxRun=None, SandboxStep=None,
                                               run_sandboxes=None, sandbox_workdir=None),
}):
    import evaluator as E  # noqa: E402

FINAL = {
    "reference": [
        (36.59048, 0.98345, 0.0239, 16.05394, 0.45454),
        (36.33723, 0.98323, 0.02271, 16.54217, 0.58371),
        (36.31024, 0.98315, 0.02021, 15.76468, 0.49809),
        (37.48298, 0.98547, 0.01241, 17.03693, 0.34872),
        (36.43198, 0.98289, 0.01821, 17.21876, 0.42437),
        (36.71367, 0.98384, 0.02158, 15.88621, 0.63753),
    ],
    "context_copy": [
        (36.13607, 0.98352, 0.02719, 13.79542, 0.80591),
        (36.27353, 0.98315, 0.02029, 13.89181, 0.77132),
        (38.50831, 0.98568, 0.01597, 14.23923, 0.76388),
        (39.67457, 0.98714, 0.00907, 16.25657, 0.35901),
        (37.10692, 0.98505, 0.01984, 14.84873, 0.71731),
        (37.47484, 0.98485, 0.02034, 15.3233, 0.76897),
    ],
    "static_region_copy": [
        (36.8363, 0.98425, 0.02337, 16.08757, 0.45559),
        (36.77134, 0.98401, 0.02202, 16.69524, 0.58319),
        (36.65942, 0.98399, 0.01936, 15.81611, 0.49908),
        (37.92159, 0.9862, 0.0117, 17.29669, 0.34547),
        (36.89054, 0.98376, 0.01772, 17.2784, 0.42655),
        (37.06616, 0.98461, 0.02075, 16.1526, 0.63295),
    ],
    "motion_a": [
        (39.26248, 0.99392, 0.01297, 16.19719, 0.38411),
        (40.26118, 0.99384, 0.0134, 17.23457, 0.50044),
        (40.17933, 0.99402, 0.01238, 16.23598, 0.526),
        (43.79223, 0.99465, 0.00395, 20.93908, 0.16805),
        (40.58203, 0.99424, 0.01173, 17.53505, 0.44246),
        (40.55776, 0.99381, 0.01173, 17.36188, 0.47673),
    ],
    "motion_b": [
        (37.347, 0.98497, 0.02038, 16.36413, 0.40944),
        (38.38234, 0.98588, 0.01849, 17.32457, 0.50523),
        (37.85925, 0.98572, 0.01864, 15.94981, 0.54221),
        (40.43754, 0.98749, 0.00896, 20.95289, 0.18235),
        (37.58916, 0.98507, 0.0194, 17.25536, 0.49075),
        (38.45943, 0.98564, 0.01764, 17.38191, 0.49711),
    ],}


def rows(name):
    return [dict(zip(E.METRICS, row)) for row in FINAL[name]]


def beats(name):
    return all(all(clip.values()) for clip in E.beat_passes(rows(name), rows("reference")))


def scaled(base, **changes):
    return [{**row, **changes} for row in base]


class Score(unittest.TestCase):
    def test_the_reference_scores_exactly_50(self):
        self.assertEqual(E.continuous_score(rows("reference"), rows("reference")), 50.0)

    def test_measured_final_scores(self):
        expected = {"context_copy": 31.97, "static_region_copy": 55.02, "motion_a": 86.30, "motion_b": 73.84}
        for name, score in expected.items():
            with self.subTest(name):
                self.assertAlmostEqual(E.continuous_score(rows(name), rows("reference")), score, places=2)

    def test_a_context_copy_scores_below_the_reference(self):
        # It wins all three whole-frame means, which alone would give it about 65.
        self.assertLess(E.continuous_score(rows("context_copy"), rows("reference")), 50.0)

    def test_worse_motion_withdraws_the_whole_frame_credit(self):
        ref = rows("reference")
        better_frames = scaled(ref, psnr=40.0, ssim=0.995, lpips=0.005)
        self.assertGreater(E.continuous_score(better_frames, ref), 70.0)
        worse_motion = [{**row, "psnr_motion": r["psnr_motion"] - 0.5} for row, r in zip(better_frames, ref)]
        self.assertLess(E.continuous_score(worse_motion, ref), 50.0)

    def test_each_part_carries_half(self):
        ref = rows("reference")
        motion = [{**r, "psnr_motion": r["psnr_motion"] + 100.0, "lpips_motion": r["lpips_motion"] / 1e3}
                  for r in ref]
        frames = [{**r, "psnr": r["psnr"] + 100.0, "ssim": 1.0, "lpips": 0.0} for r in ref]
        self.assertAlmostEqual(E.continuous_score(motion, ref), 75.0, places=6)
        self.assertAlmostEqual(E.continuous_score(frames, ref), 75.0, places=6)


class Beat(unittest.TestCase):
    def test_measured_final_outcomes(self):
        expected = {"reference": False, "context_copy": False, "static_region_copy": False,
                    "motion_a": True, "motion_b": False}
        for name, outcome in expected.items():
            with self.subTest(name):
                self.assertIs(beats(name), outcome)

    def test_a_static_region_copy_wins_every_clip_but_not_the_motion_margins(self):
        passes = E.beat_passes(rows("static_region_copy"), rows("reference"))
        self.assertTrue(all(clip["psnr"] and clip["ssim"] and clip["lpips"] for clip in passes))
        self.assertFalse(any(clip["psnr_motion"] or clip["lpips_motion"] for clip in passes))

    def test_the_motion_margins(self):
        ref = rows("reference")
        frames = [{**r, "psnr": r["psnr"] + 1.0, "ssim": r["ssim"] + 1e-3, "lpips": r["lpips"] / 2} for r in ref]

        def with_margins(db, ratio):
            return [{**r, "psnr_motion": r["psnr_motion"] + db, "lpips_motion": r["lpips_motion"] * ratio}
                    for r in frames]

        db, ratio = E.BEAT_MOTION_PSNR_DB, E.BEAT_MOTION_LPIPS_RATIO
        self.assertTrue(beats_rows(with_margins(db + 1e-6, ratio - 1e-6), ref))
        self.assertFalse(beats_rows(with_margins(db - 1e-6, ratio - 1e-6), ref))
        self.assertFalse(beats_rows(with_margins(db + 1e-6, ratio + 1e-6), ref))

    def test_a_tie_on_one_clip_fails(self):
        ref = rows("reference")
        cand = rows("motion_a")
        cand[2] = {**cand[2], "ssim": ref[2]["ssim"]}
        self.assertFalse(beats_rows(cand, ref))

    def test_every_clip_carries_every_metric(self):
        passes = E.beat_passes(rows("motion_b"), rows("reference"))
        self.assertEqual([set(clip) for clip in passes], [set(E.METRICS)] * len(passes))


def beats_rows(candidate, reference):
    return all(all(clip.values()) for clip in E.beat_passes(candidate, reference))


if __name__ == "__main__":
    unittest.main()
