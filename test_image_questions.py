"""
test_image_questions.py
=======================
Test Suite verifying removal of static question banks and operation of dynamic
VLM Bayesian posterior updates + uncertainty evaluation.
"""

import io
import json
import unittest
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from src.triage.image_question_engine import (
    VisualTriageQuestionEngine,
    CLASSES,
    NUM_CLASSES,
)
import src.triage.image_question_engine as iqe_module
from api import app


class TestDynamicEngineNoStaticBank(unittest.TestCase):
    """Verifies that static hardcoded QUESTION_BANK has been removed."""

    def setUp(self):
        self.engine = VisualTriageQuestionEngine(
            confidence_threshold=0.75,
            margin_threshold=0.25,
            entropy_threshold=0.55,
        )

    def test_static_question_bank_removed(self):
        self.assertFalse(hasattr(iqe_module, "QUESTION_BANK"))

    def test_high_confidence_no_trigger(self):
        probs = np.array([0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.86, 0.02], dtype=np.float32)
        unc = self.engine.evaluate_uncertainty(probs)
        self.assertFalse(unc["needs_clarification"])

    def test_narrow_margin_triggers_uncertainty(self):
        probs = np.array([0.04, 0.35, 0.04, 0.33, 0.14, 0.02, 0.04, 0.04], dtype=np.float32)
        unc = self.engine.evaluate_uncertainty(probs)
        self.assertTrue(unc["needs_clarification"])

    def test_dynamic_question_posterior_update(self):
        p_init = np.zeros(NUM_CLASSES, dtype=np.float32)
        p_init[CLASSES.index("spiders")] = 0.45
        p_init[CLASSES.index("ticks")] = 0.45
        p_init[CLASSES.index("mosquitos")] = 0.10

        dyn_q = {
            "id": "vlm_necrotic_spot",
            "class_likelihood_multipliers": {
                "Yes": {c: (4.0 if c == "spiders" else 0.5) for c in CLASSES},
                "No": {c: (0.4 if c == "spiders" else 1.2) for c in CLASSES},
                "Not sure": {c: 1.0 for c in CLASSES},
            },
        }
        p_yes = self.engine.update_posterior(p_init, "vlm_necrotic_spot", "Yes", question_obj=dyn_q)
        self.assertAlmostEqual(float(np.sum(p_yes)), 1.0, places=5)
        self.assertGreater(p_yes[CLASSES.index("spiders")], p_init[CLASSES.index("spiders")])

        p_unsure = self.engine.update_posterior(p_init, "vlm_necrotic_spot", "Not sure", question_obj=dyn_q)
        np.testing.assert_allclose(p_unsure, p_init, atol=1e-5)


class TestFastAPIInteractiveEndpoint(unittest.TestCase):
    """Validates FastAPI POST /predict/interactive endpoint."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def _create_dummy_image_bytes(self) -> io.BytesIO:
        img = Image.new("RGB", (224, 224), color=(180, 60, 60))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)
        return buf

    def test_interactive_prediction_returns_valid_payload(self):
        buf = self._create_dummy_image_bytes()
        res = self.client.post(
            "/predict/interactive",
            files={"file": ("test.jpg", buf, "image/jpeg")},
            data={"mode": "tri_branch", "max_questions": "2"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("predicted_class", data)
        self.assertIn("needs_clarification", data)
        self.assertIn("questions", data)
        self.assertIn("uncertainty_metrics", data)


if __name__ == "__main__":
    unittest.main()
