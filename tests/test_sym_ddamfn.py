"""Unit tests for SymDDAMFN + EAC v3 architecture, losses, data utilities, and inference."""

from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image
import torch

from fer.app import main as cli_main
from fer.config import CLASS_NAMES, EMOTION_LABELS
from fer.data import (
    TenCropToTensor,
    build_ten_crop_transform,
    compute_ece,
    compute_metrics_from_logits,
    compute_pixel_md5_and_dhash,
    deduplicate_samples,
    split_official_fer2013_indices,
)
from fer.losses import (
    ModelEMA,
    SymDDAMFNEACLoss,
    apply_synchronized_mix,
    batch_random_erasing,
    current_eac_weight,
)
from fer.predictor import EmotionRecognizer
from fer.sym_ddamfn import (
    BilateralSymmetryDecomposition,
    SYM_DDAMFN_PRESETS,
    build_sym_ddamfn,
    load_sym_ddamfn_checkpoint,
)


class SymDDAMFNArchitectureTests(unittest.TestCase):
    EXPECTED_PARAMS = {
        "effb0_ddamfn_base": 3_629_701,
        "effb0_ddamfn_eac": 3_629_701,
        "effb0_ddamfn_bsd": 3_696_309,
        "effb0_sym_ddamfn_eac": 3_696_309,
        "mfn_ddamfn_base": 1_574_017,
        "mfn_ddamfn_eac": 1_574_017,
        "mfn_ddamfn_bsd": 1_725_697,
        "mfn_sym_ddamfn_eac": 1_725_697,
    }

    def test_all_presets_shapes_and_exact_param_counts(self):
        for preset, expected_params in self.EXPECTED_PARAMS.items():
            with self.subTest(preset=preset):
                model = build_sym_ddamfn(preset, pretrained=False).eval()
                total_params = sum(p.numel() for p in model.parameters())
                self.assertEqual(total_params, expected_params)

                size = SYM_DDAMFN_PRESETS[preset]["image_size"]
                expected_grid = 10 if preset.startswith("effb0_") else 7
                x = torch.randn(2, 3, size, size)
                with torch.inference_mode():
                    out = model(x)
                self.assertEqual(tuple(out["logits"].shape), (2, len(CLASS_NAMES)))
                self.assertEqual(
                    tuple(out["cam"].shape), (2, len(CLASS_NAMES), expected_grid, expected_grid)
                )
                self.assertEqual(
                    tuple(out["head_maps"].shape), (2, 2, expected_grid, expected_grid)
                )
                self.assertTrue(torch.isfinite(out["att_loss"]))
                self.assertGreaterEqual(float(out["att_loss"].item()), 0.0)
                self.assertGreater(float(out["head_maps"].min().item()), 0.0)
                self.assertLess(float(out["head_maps"].max().item()), 1.0)

    def test_exact_cam_identity_in_eval_mode(self):
        torch.manual_seed(0)
        model = build_sym_ddamfn("effb0_sym_ddamfn_eac", pretrained=False).eval()
        x = torch.randn(2, 3, 160, 160)
        with torch.inference_mode():
            out = model(x)
        reconstructed = out["cam"].mean(dim=(2, 3)) + model.classifier.bias
        torch.testing.assert_close(reconstructed, out["logits"], atol=1e-5, rtol=1e-5)

    def test_bsd_zero_init_identity_and_flip_equivariance(self):
        torch.manual_seed(1)
        bsd = BilateralSymmetryDecomposition(channels=32, reduction=4).eval()
        x = torch.randn(2, 32, 10, 10)
        with torch.inference_mode():
            # Zero-initialized gamma guarantees exact identity at epoch 0.
            torch.testing.assert_close(bsd(x), x, atol=1e-6, rtol=1e-6)

            # Non-zero gamma preserves exact horizontal flip equivariance.
            bsd.gamma_sym.fill_(0.25)
            bsd.gamma_asym.fill_(0.15)
            y = bsd(x)
            y_from_flipped = bsd(torch.flip(x, dims=[3]))
            torch.testing.assert_close(
                y_from_flipped, torch.flip(y, dims=[3]), atol=1e-5, rtol=1e-5
            )

    def test_llrd_param_groups_cover_all_params_once_with_no_decay_rules(self):
        model = build_sym_ddamfn("effb0_sym_ddamfn_eac", pretrained=False)
        groups = model.stage_param_groups(
            backbone_lr=2.5e-4, head_lr=1.0e-3, llrd=0.85, weight_decay=1e-2
        )
        grouped_ids = [id(p) for g in groups for p in g["params"]]
        model_ids = [id(p) for p in model.parameters() if p.requires_grad]
        self.assertEqual(len(grouped_ids), len(set(grouped_ids)))
        self.assertEqual(set(grouped_ids), set(model_ids))

        # Gamma scalars and classifier bias must be in weight_decay == 0.0 groups.
        no_decay_ids = {
            id(p) for g in groups if g["weight_decay"] == 0.0 for p in g["params"]
        }
        self.assertIn(id(model.bsd_mid.gamma_sym), no_decay_ids)
        self.assertIn(id(model.bsd_deep.gamma_asym), no_decay_ids)
        self.assertIn(id(model.classifier.bias), no_decay_ids)


class SymDDAMFNEACLossTests(unittest.TestCase):
    def test_two_view_eac_backward_flows_to_all_heads_and_bsd(self):
        torch.manual_seed(2)
        model = build_sym_ddamfn("mfn_sym_ddamfn_eac", pretrained=False).train()
        criterion = SymDDAMFNEACLoss(class_counts=[10, 5, 10, 20, 15, 12, 8], logit_adj_tau=0.25)

        images = torch.randn(4, 3, 112, 112)
        targets = torch.tensor([0, 1, 3, 6], dtype=torch.long)
        x_orig = batch_random_erasing(images, p=0.5)
        x_flip = batch_random_erasing(torch.flip(images, dims=[3]), p=0.5)

        both = model(torch.cat([x_orig, x_flip], dim=0))
        out_orig = {"logits": both["logits"][:4], "cam": both["cam"][:4], "att_loss": both["att_loss"]}
        out_flip = {"logits": both["logits"][4:], "cam": both["cam"][4:], "att_loss": both["att_loss"]}

        total, cls_l, att_l, eac_l = criterion(
            out_orig, targets, targets, 1.0, out_flip=out_flip, eac_weight=0.15
        )
        self.assertTrue(torch.isfinite(total))
        self.assertGreater(float(eac_l.item()), 0.0)
        total.backward()

        self.assertIsNotNone(model.bsd_mid.gamma_sym.grad)
        self.assertIsNotNone(model.bsd_deep.gamma_asym.grad)
        self.assertIsNotNone(model.ddan.head_logits.grad)
        self.assertIsNotNone(model.classifier.weight.grad)

    def test_synchronized_mix_ema_and_eac_warmup(self):
        torch.manual_seed(3)
        images = torch.randn(4, 3, 32, 32)
        targets = torch.tensor([0, 1, 2, 3])
        mixed, y_a, y_b, lam = apply_synchronized_mix(
            images, targets, mix_probability=1.0, mixup_alpha=0.3, cutmix_share=0.0
        )
        self.assertEqual(mixed.shape, images.shape)
        self.assertGreaterEqual(lam, 0.0)
        self.assertLessEqual(lam, 1.0)
        torch.testing.assert_close(y_a, targets)
        self.assertEqual(y_b.shape, targets.shape)

        cut, _, _, lam_cut = apply_synchronized_mix(
            images, targets, mix_probability=1.0, cutmix_alpha=1.0, cutmix_share=1.0
        )
        self.assertEqual(cut.shape, images.shape)
        self.assertGreaterEqual(lam_cut, 0.0)
        self.assertLessEqual(lam_cut, 1.0)

        self.assertAlmostEqual(current_eac_weight(1, eac_weight=0.15, warmup_epochs=3), 0.05)
        self.assertAlmostEqual(current_eac_weight(5, eac_weight=0.15, warmup_epochs=3), 0.15)
        self.assertAlmostEqual(current_eac_weight(2, use_eac=False, eac_weight=0.15), 0.0)

        linear = torch.nn.Linear(4, 2)
        ema = ModelEMA(linear, decay=0.99)
        with torch.no_grad():
            linear.weight.add_(1.0)
        ema.update(linear)
        self.assertEqual(ema.updates, 1)
        self.assertFalse(torch.allclose(ema.ema.weight, linear.weight))


class DataUtilitiesTests(unittest.TestCase):
    def test_deduplicate_samples_removes_same_and_conflicting_duplicates(self):
        rng = np.random.default_rng(42)
        img_a = rng.integers(0, 256, size=(48, 48), dtype=np.uint8)
        img_b = rng.integers(0, 256, size=(48, 48), dtype=np.uint8)
        img_c = rng.integers(0, 256, size=(48, 48), dtype=np.uint8)

        md5_a, dhash_a = compute_pixel_md5_and_dhash(img_a)
        self.assertEqual(len(md5_a), 32)
        self.assertEqual(len(dhash_a), 16)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = []
            specs = [
                ("a1.png", img_a, 0),
                ("a2.png", img_a, 0),  # same-label exact duplicate -> remove 1
                ("b1.png", img_b, 1),
                ("b2.png", img_b, 2),  # conflicting-label exact duplicate -> remove both
                ("c1.png", img_c, 3),  # unique -> keep
            ]
            for name, arr, label in specs:
                path = root / name
                Image.fromarray(arr, mode="L").save(path)
                paths.append((path, label))

            kept, groups, report = deduplicate_samples(paths, enabled=True)
            self.assertEqual(kept, [0, 4])
            self.assertEqual(len(groups), 2)
            self.assertEqual(report["removed_same_label_exact_duplicates"], 1)
            self.assertEqual(report["removed_conflicting_label_exact_duplicates"], 2)
            self.assertEqual(report["kept_samples"], 2)

    def test_official_split_parser_ten_crop_and_metrics(self):
        samples = [
            ("test/angry/PublicTest_1.jpg", 0),
            ("test/angry/PrivateTest_1.jpg", 0),
            ("test/happy/PublicTest_2.jpg", 3),
            ("test/happy/PrivateTest_2.jpg", 3),
        ]
        pub, priv = split_official_fer2013_indices(samples)
        self.assertEqual(pub, [0, 2])
        self.assertEqual(priv, [1, 3])

        with self.assertRaises(ValueError):
            split_official_fer2013_indices([("test/angry/im1.jpg", 0)])

        # TenCropToTensor must be picklable for multi-worker DataLoaders.
        restored = pickle.loads(pickle.dumps(TenCropToTensor()))
        tf = build_ten_crop_transform(image_size=160, scale=1.125)
        pil_img = Image.fromarray(np.full((48, 48), 120, dtype=np.uint8), mode="L")
        crops_tensor = tf(pil_img)
        self.assertEqual(tuple(crops_tensor.shape), (10, 3, 160, 160))
        self.assertIsInstance(restored, TenCropToTensor)

        # Perfect predictions -> accuracy=1.0, macro_f1=1.0, finite low ECE.
        logits = torch.eye(7) * 10.0
        targets = torch.arange(7)
        metrics = compute_metrics_from_logits(logits, targets)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)
        self.assertLess(compute_ece(logits.softmax(dim=1), targets), 0.01)


class SymDDAMFNInferenceIntegrationTests(unittest.TestCase):
    def _save_sym_checkpoint(self, path: Path, preset: str = "mfn_sym_ddamfn_eac") -> None:
        model = build_sym_ddamfn(preset, pretrained=False).eval()
        payload = {
            "epoch": 1,
            "model_config": dict(SYM_DDAMFN_PRESETS[preset]),
            "classes": list(CLASS_NAMES),
            "class_counts": [10] * len(CLASS_NAMES),
            "val_metrics": {"accuracy": 0.70, "macro_f1": 0.68},
            "model_state_dict": model.state_dict(),
        }
        torch.save(payload, path)

    def test_single_ensemble_and_cli_with_sym_ddamfn_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ckpt1 = root / "seed_42.pth"
            ckpt2 = root / "seed_1024.pth"
            ckpt_eff = root / "effb0.pth"
            self._save_sym_checkpoint(ckpt1, "mfn_sym_ddamfn_eac")
            self._save_sym_checkpoint(ckpt2, "mfn_sym_ddamfn_eac")
            self._save_sym_checkpoint(ckpt_eff, "effb0_sym_ddamfn_eac")

            loaded, payload = load_sym_ddamfn_checkpoint(ckpt1, device="cpu")
            self.assertFalse(loaded.training)
            self.assertEqual(payload["epoch"], 1)

            crop = np.full((64, 64, 3), 128, dtype=np.uint8)
            single = EmotionRecognizer(ckpt1, device="cpu")
            self.assertEqual(single.architecture, "sym_ddamfn")
            self.assertEqual(single.image_size, 112)
            pred_single = single.predict(crop)
            self.assertIn(pred_single.label, EMOTION_LABELS)
            self.assertGreaterEqual(pred_single.confidence, 1.0 / 7.0)

            ensemble = EmotionRecognizer([ckpt1, ckpt2], device="cpu", tta_flip=True)
            self.assertEqual(len(ensemble.models), 2)
            self.assertTrue(ensemble.tta_flip)
            pred_ens = ensemble.predict(crop)
            self.assertIn(pred_ens.label, EMOTION_LABELS)

            # Mixing 112x112 and 160x160 checkpoints in one ensemble must fail clearly.
            with self.assertRaisesRegex(ValueError, "identical input sizes"):
                EmotionRecognizer([ckpt1, ckpt_eff], device="cpu")

            # CLI image mode with multi-checkpoint ensemble and --tta-flip.
            img_path = root / "face.png"
            out_path = root / "annotated.png"
            cv2.imencode(".png", np.full((96, 96, 3), 100, dtype=np.uint8))[1].tofile(img_path)
            detector = Mock()
            detector.detectMultiScale.return_value = [(10, 10, 60, 60)]
            with patch("fer.app.load_face_detector", return_value=detector):
                exit_code = cli_main(
                    [
                        "--weights",
                        str(ckpt1),
                        str(ckpt2),
                        "--tta-flip",
                        "--device",
                        "cpu",
                        "--image",
                        str(img_path),
                        "--output",
                        str(out_path),
                    ]
                )
            self.assertEqual(exit_code, 0)
            self.assertTrue(out_path.is_file())


if __name__ == "__main__":
    unittest.main()
