"""
test_specialist_router.py
=========================
Unit and integration tests for the 3-model class-specialist routing pipeline:
- Swin Transformer (6-class generalist)
- DINOv2 ViT (`ants` specialist)
- DenseNet169 (extracted standalone from Keras stacked ensemble; `chiggers` specialist)
- Low-confidence soft average fallback (`max(P_swin) < 0.50`)
- Integration with mandatory Tamil VLM discriminator gate
"""

import os
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from specialist_router import (
    CLASSES,
    DEFAULT_KERAS_PATH,
    SWIN_CONF_THRESHOLD,
    DenseNet169Specialist,
    predict_with_specialist_router,
    route_specialist_probabilities,
)
from vlm_reasoner import select_clarification_questions, submit_voice_answer_to_vlm


def _one_hot_like(class_name: str, peak: float) -> np.ndarray:
    idx = CLASSES.index(class_name)
    rem = (1.0 - peak) / float(len(CLASSES) - 1)
    vec = np.full(len(CLASSES), rem, dtype=np.float32)
    vec[idx] = peak
    return vec


class TestSpecialistRoutingLogic(unittest.TestCase):
    def test_dino_ants_specialist_routing(self):
        p_swin = _one_hot_like("bed_bugs", 0.65)
        p_dino = _one_hot_like("ants", 0.84)
        p_dense = _one_hot_like("fleas", 0.55)

        res = route_specialist_probabilities(p_swin, p_dino, p_dense)
        self.assertEqual(res["routing_branch"], "DINO-ants")
        self.assertEqual(res["routed_top1_class"], "ants")
        self.assertAlmostEqual(float(np.sum(res["active_probs"])), 1.0, places=5)
        self.assertAlmostEqual(res["prior_probabilities"]["ants"], 0.84, places=4)

    def test_densenet_chiggers_specialist_routing(self):
        p_swin = _one_hot_like("bed_bugs", 0.72)
        p_dino = _one_hot_like("fleas", 0.60)
        p_dense = _one_hot_like("chiggers", 0.78)

        res = route_specialist_probabilities(p_swin, p_dino, p_dense)
        self.assertEqual(res["routing_branch"], "DenseNet-chiggers")
        self.assertEqual(res["routed_top1_class"], "chiggers")
        self.assertAlmostEqual(res["prior_probabilities"]["chiggers"], 0.78, places=4)

    def test_swin_primary_generalist_routing(self):
        for cls_name in ["bed_bugs", "fleas", "mosquitos", "no_bites", "spiders", "ticks"]:
            p_swin = _one_hot_like(cls_name, 0.75)
            p_dino = _one_hot_like("spiders" if cls_name != "spiders" else "ticks", 0.60)
            p_dense = _one_hot_like("fleas" if cls_name != "fleas" else "ticks", 0.55)

            res = route_specialist_probabilities(p_swin, p_dino, p_dense)
            self.assertEqual(res["routing_branch"], "Swin-primary")
            self.assertEqual(res["routed_top1_class"], cls_name)
            self.assertAlmostEqual(res["prior_probabilities"][cls_name], 0.75, places=4)

    def test_swin_low_confidence_triggers_soft_average_fallback(self):
        # Swin below 0.50 threshold on a non-ant/non-chigger class
        p_swin = np.array([0.05, 0.42, 0.05, 0.30, 0.05, 0.05, 0.04, 0.04], dtype=np.float32)
        p_dino = _one_hot_like("ticks", 0.80)
        p_dense = _one_hot_like("ticks", 0.70)

        res = route_specialist_probabilities(
            p_swin, p_dino, p_dense, swin_conf_threshold=SWIN_CONF_THRESHOLD
        )
        self.assertEqual(res["routing_branch"], "Low-Conf-SoftAvg")
        self.assertEqual(res["routed_top1_class"], "ticks")
        self.assertAlmostEqual(res["prior_probabilities"]["ticks"], 0.75, places=4)

    def test_specialist_tiebreak_picks_stronger_signal(self):
        p_swin = _one_hot_like("bed_bugs", 0.70)
        p_dino = _one_hot_like("ants", 0.62)
        p_dense = _one_hot_like("chiggers", 0.88)

        res = route_specialist_probabilities(p_swin, p_dino, p_dense)
        self.assertEqual(res["routing_branch"], "DenseNet-chiggers")
        self.assertEqual(res["routed_top1_class"], "chiggers")

    def test_router_output_connects_cleanly_to_vlm_gate(self):
        dummy_img = Image.new("RGB", (224, 224), color=(150, 90, 80))

        class _StubSwin:
            def predict_proba(self, _img):
                return np.array([0.02, 0.40, 0.08, 0.32, 0.06, 0.04, 0.04, 0.04], dtype=np.float32)

        class _StubDense:
            def predict_proba(self, _img):
                return np.array([0.02, 0.10, 0.14, 0.60, 0.05, 0.03, 0.03, 0.03], dtype=np.float32)

        def _stub_dino(_img):
            p = np.array([0.02, 0.16, 0.10, 0.62, 0.04, 0.02, 0.02, 0.02], dtype=np.float32)
            return {
                "top_predictions": [{"class": "fleas", "confidence": 62.0}],
                "all_probabilities": {CLASSES[i]: float(p[i] * 100.0) for i in range(len(CLASSES))},
                "raw_probabilities": p,
            }

        routed = predict_with_specialist_router(
            image=dummy_img,
            swin_classifier=_StubSwin(),
            densenet_classifier=_StubDense(),
            dino_predict_fn=_stub_dino,
        )
        self.assertEqual(routed["routing_branch"], "Low-Conf-SoftAvg")
        self.assertEqual(routed["routed_top1_class"], "fleas")

        payload = {
            "top_predictions": routed["top_predictions"],
            "all_probabilities": routed["all_probabilities_pct"],
            "prior_probabilities": routed["prior_probabilities"],
            "routing_branch": routed["routing_branch"],
        }
        with patch.dict(os.environ, {"HF_TOKEN": "", "VLM_MODE": "api"}):
            gate = select_clarification_questions(dummy_img, payload, max_questions=1)
        self.assertTrue(gate["vlm_triggered"])
        self.assertTrue(gate["needs_clarification"])
        self.assertEqual(len(gate["questions"]), 1)

        with patch.dict(os.environ, {"HF_TOKEN": "", "VLM_MODE": "api"}):
            post = submit_voice_answer_to_vlm(
                image=dummy_img,
                current_probs=routed["active_probs"],
                question_obj=gate["questions"][0],
                raw_transcript="Yes",
                initial_dino_probs=routed["active_probs"],
            )
        self.assertEqual(post["updated_probs"].shape, (8,))
        self.assertAlmostEqual(float(np.sum(post["updated_probs"])), 1.0, places=5)


class TestDenseNetExtractionFromKeras(unittest.TestCase):
    def test_extract_densenet169_drops_other_backbones(self):
        if not os.path.exists(DEFAULT_KERAS_PATH):
            self.skipTest("Keras ensemble checkpoint not found")
        specialist = DenseNet169Specialist(keras_model_path=DEFAULT_KERAS_PATH)
        layer_names = [layer.name for layer in specialist.model.layers]
        self.assertNotIn("MobileNetV2", layer_names)
        self.assertNotIn("VGG16", layer_names)
        self.assertNotIn("InceptionV3", layer_names)

        dummy_img = Image.new("RGB", (224, 224), color=(140, 100, 90))
        probs = specialist.predict_proba(dummy_img)
        self.assertEqual(probs.shape, (8,))
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
