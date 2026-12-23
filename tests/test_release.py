import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import evaluate
import evaluate_kitti
import verify
from benchmark import measure as benchmark_pair
from surfrelay.checkpoints import verified_weight
from surfrelay.metrics import summarize
from surfrelay.model import load_predictor

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "SHA256SUMS").write_text("0" * 64 + "  bad.pth\n", encoding="ascii")
            (root / "bad.pth").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verified_weight(root / "bad.pth")

    def test_invalid_settings(self):
        for kwargs in (
            {"model": "surfrelay-f", "target": "absolute"},
            {"backend": "onnx", "seed": 20261028},
            {"backend": "other"},
            {"backend": "onnx", "model": "surfrelay-f", "no_tail": True},
            {"backend": "aligned", "stage": "local"},
            {"model": "surfrelay-f", "stage": "unknown"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                load_predictor(**kwargs)

    @unittest.skipUnless(importlib.util.find_spec("onnxruntime"), "needs requirements-onnx.txt")
    def test_onnx_examples(self):
        with (
            Image.open(ROOT / "examples/left.png") as a,
            Image.open(ROOT / "examples/right.png") as b,
        ):
            left, right = np.array(a), np.array(b)
        for model, expected in (("surfrelay", 12.334498), ("surfrelay-f", 12.380161)):
            with self.subTest(model=model):
                predict = load_predictor(model=model, backend="onnx")
                disparity = predict(left, right)
                self.assertEqual(disparity.shape, (384, 1248))
                self.assertEqual(disparity.dtype, np.float32)
                self.assertAlmostEqual(float(disparity.mean()), expected, delta=0.015)
                with self.assertRaisesRegex(ValueError, "384 x 1248"):
                    predict(left[:-1], right[:-1])
                with self.assertRaisesRegex(ValueError, "uint8 RGB"):
                    predict(left.astype(np.float32), right)

    def test_statistics(self):
        groups = verify.load_archive()
        self.assertEqual(sum(map(len, groups.values())), 60102)
        self.assertEqual(verify.check_scores(verify.aggregate(groups)), 134)
        for split, expected in (("Weather2000 common", 20334513), ("Test7751 common", 79800485)):
            rows = groups["surfrelay-f", 20261027, split]
            self.assertEqual(sum(int(r["far_pixels"]) for r in rows.values()), expected)
        verify.check_paired(groups)

    def test_benchmark_records(self):
        verify.check_timing()
        a, b = np.zeros((2, 3)), np.ones((2, 3))
        ref, samples = benchmark_pair(lambda x, y: x - y, a, b, lambda: None)
        self.assertEqual(len(samples), 5)
        np.testing.assert_array_equal(ref, a - b)
        with self.assertRaisesRegex(ValueError, "stale"):
            benchmark_pair(lambda x, y: a, a, b, lambda: None)

    def test_ablation_replay(self):
        columns = {
            "D1 (%)": "d1_pct",
            "FG D1 (%)": "fg_d1_pct",
            "<10 px D1 (%)": "small_d1_pct",
            "40-80 m MAE (m)": "far_m",
        }
        paper = {(r["split"], r["config"]): r for r in verify.table("table-5-refinement.csv")}
        replay = verify.table("ablation-replay.csv")
        self.assertEqual(len(replay), 76)
        for r in replay:
            seed_values = [float(r[str(s)]) for s in verify.SEEDS]
            self.assertAlmostEqual(float(r["mean"]), np.mean(seed_values))
            self.assertAlmostEqual(float(r["sd"]), np.std(seed_values, ddof=1))
            if r["split"] == "KITTI48":
                for key in ("mean", "sd"):
                    value = paper[r["split"], r["config"]][columns[r["metric"]] + "_" + key]
                    self.assertEqual(f"{float(r[key]):.3f}", value)

    def test_2012_image_mean(self):
        rows = [
            dict(pixels=1, d1_bad=1, out3_bad=1, abs_error_px=4),
            dict(pixels=9, d1_bad=0, out3_bad=0, abs_error_px=0),
        ]
        result = summarize(rows, "KITTI2012")
        self.assertEqual(result["Out-3 (%)"], 50)
        self.assertEqual(result["D1 (%)"], 10)

    def test_kitti_invalid_depth_substitution(self):
        a = np.array([[100, 0, 0, 0], [0, 100, 0, 0], [0, 0, 1, 0]], dtype=float)
        b = a.copy()
        b[0, 3] = -100
        gt = np.array([[2.0, 2.0, 0.0]])
        pred = np.array([[0.0, 0.01, 9.0]])
        result = evaluate_kitti.measure(pred, gt, masks=(gt, gt), cameras=(a, b))
        self.assertEqual(result["far_pixels"], 2)
        self.assertEqual(result["far_invalid"], 1)
        self.assertAlmostEqual(result["far_error_m"], 1900)

    def test_weather_mask_only_changes_far_depth(self):
        gt = np.array([[10.0, 10.0, 100.0, 0.0]])
        pred = np.array([[0.0, 10.0, 104.0, 5.0]])
        full = evaluate.measure(pred, gt, 500)
        common = evaluate.measure(pred, gt, 500, excluded_yx=(0, 0))
        self.assertIsNone(summarize([full], "Weather2000")["40-80 m MAE (m)"])
        self.assertEqual(summarize([common], "Weather2000")["40-80 m MAE (m)"], 0)
        self.assertEqual(full["d1_bad"], 1)
        for field in ("d1_bad", "abs_error_px", "pixels", "out3_bad"):
            self.assertEqual(common[field], full[field])

    def test_multiple_depth_exclusions(self):
        gt = np.array([[0.0, 10.0, 20.0], [10.0, 10.0, 0.0]])
        pred = np.ones_like(gt) * 10
        counts = evaluate.measure(pred, gt, 500, excluded_yx=[(1, 1), (0, 1)])
        self.assertEqual(counts["far_pixels"], 1)
        self.assertEqual(counts["pixels"], 4)
        with self.assertRaisesRegex(ValueError, "far label"):
            evaluate.measure(pred, gt, 500, excluded_yx=[(0, 2)])


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("scipy"), "needs torch and scipy"
)
class SupervisionTests(unittest.TestCase):
    def test_transfer_gate_and_gradients(self):
        import torch

        from surfrelay.supervision import make_targets, student_loss

        teacher = np.array([[8, 8, 18]], dtype=np.float32)
        truth = np.array([[9, 0, 0]], dtype=np.float32)
        maps = make_targets(truth, teacher, teacher)
        np.testing.assert_array_equal(maps["surface"], [[8, 9, 18]])
        np.testing.assert_array_equal(maps["flags"] & 1, [[0, 1, 0]])
        pred = torch.tensor(teacher, requires_grad=True)
        loss = student_loss(
            pred,
            torch.tensor(truth),
            torch.tensor(truth > 0),
            pred.detach(),
            *(
                torch.tensor(maps[k]).float()
                for k in ("absolute", "surface", "confidence", "flags")
            ),
        )
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertLess(pred.grad[0, 1], 0)

    def test_tail_support(self):
        import torch

        from surfrelay.supervision import focal_tail_loss

        gt = torch.full((2, 1, 1, 2), 8.0)
        pred = gt + torch.tensor([2.0, 1.0])
        loss = focal_tail_loss(pred, gt, gt > 0, torch.tensor([True, False]))
        self.assertAlmostEqual(loss.item(), math.log(2) / 64)
