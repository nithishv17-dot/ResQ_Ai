"""
test_voice_tamil_vlm_pipeline.py
================================
End-to-end tests for:
1. tamil_tts.py (IPA normalization 'ɭ'->'l', 'ʉ'->'u' and 24 kHz WAV synthesis)
2. vlm_reasoner.py (dynamic-only VLM questioning, direct Yes/No & descriptive voice
   submission, Tamil final diagnosis announcement with zero Google Maps mentions)
3. nearby_care.py (strict radius filtering & zero Google Maps references)
"""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
from PIL import Image

from src.triage.image_question_engine import CLASSES
from tamil_tts import tamil_to_ipa, synthesize_tamil_speech
from nearby_care import haversine_km, filter_nearby_facilities, build_nearby_hospital_widget_html
from vlm_reasoner import (
    select_clarification_questions,
    submit_voice_answer_to_vlm,
    build_tamil_diagnosis_announcement,
)


class TestTamilTTS(unittest.TestCase):
    def test_tamil_to_ipa_normalization(self):
        ipa = tamil_to_ipa("வணக்கம் தமிழ்நாடு")
        self.assertIsInstance(ipa, str)
        self.assertGreater(len(ipa), 0)
        self.assertNotIn("ɭ", ipa)
        self.assertNotIn("ʉ", ipa)

    def test_synthesize_tamil_speech_writes_24khz_wav(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = os.path.join(tmpdir, "out_ta.wav")
            returned = synthesize_tamil_speech(
                "பரிசோதனை முடிவு தயார். அவசர நிலை இல்லை.",
                output_path=out_wav,
                voice="voices/ta_female.pt",
            )
            self.assertEqual(returned, out_wav)
            self.assertTrue(os.path.exists(out_wav))
            audio_data, sample_rate = sf.read(out_wav)
            self.assertEqual(sample_rate, 24000)
            self.assertGreater(len(audio_data), 0)


class TestVLMExclusiveDynamicQA(unittest.TestCase):
    def setUp(self):
        self.dummy_image = Image.new("RGB", (224, 224), color=(140, 80, 70))

    def test_high_confidence_95_still_halts_with_zero_leaked_labels(self):
        """Even at 95% confidence, clarification must halt and reveal zero class labels/scores."""
        high_conf = {
            "top_predictions": [
                {"class": "spiders", "confidence": 95.0},
                {"class": "ticks", "confidence": 2.0},
            ],
            "all_probabilities": {
                "ants": 0.5, "bed_bugs": 0.5, "chiggers": 0.5, "fleas": 0.5,
                "mosquitos": 0.5, "no_bites": 0.5, "spiders": 95.0, "ticks": 2.0,
            },
        }
        with patch.dict(os.environ, {"HF_TOKEN": "", "VLM_MODE": "api"}):
            res = select_clarification_questions(self.dummy_image, high_conf, max_questions=1)
        self.assertTrue(res["vlm_triggered"])
        self.assertTrue(res["needs_clarification"])
        self.assertEqual(len(res["questions"]), 1)
        q = res["questions"][0]
        combined_text = f"{res['explanation']} {q['category']} {q['clinical_rationale']} {q['question_text']} {q['question_text_ta']}".lower()
        for cls_name in CLASSES + ["bed bugs", "bed bug", "spider", "tick", "chigger", "flea", "mosquito", "95"]:
            self.assertNotIn(cls_name, combined_text, f"Leaked '{cls_name}' prior to clarification!")

    def test_ambiguous_uses_pair_discriminator_fallback_when_vlm_unavailable(self):
        ambig = {
            "top_predictions": [
                {"class": "bed_bugs", "confidence": 70.0},
                {"class": "chiggers", "confidence": 13.0},
                {"class": "fleas", "confidence": 7.0},
            ],
            "all_probabilities": {
                "ants": 2.0, "bed_bugs": 70.0, "chiggers": 13.0, "fleas": 7.0,
                "mosquitos": 3.0, "no_bites": 2.0, "spiders": 2.0, "ticks": 1.0,
            },
        }
        with patch.dict(os.environ, {"HF_TOKEN": "", "VLM_MODE": "api"}):
            res = select_clarification_questions(self.dummy_image, ambig)
        self.assertTrue(res["vlm_triggered"])
        self.assertTrue(res["needs_clarification"])
        self.assertGreaterEqual(len(res["questions"]), 1)
        self.assertEqual(res["source"], "pair_discriminator_fallback")
        self.assertTrue(len(res["questions"][0]["question_text_ta"]) > 5)

    def test_mocked_vlm_dynamic_question_and_voice_submission(self):
        ambig = {
            "top_predictions": [
                {"class": "bed_bugs", "confidence": 38.0},
                {"class": "fleas", "confidence": 34.0},
                {"class": "chiggers", "confidence": 18.0},
            ],
            "all_probabilities": {
                "ants": 2.0, "bed_bugs": 38.0, "chiggers": 18.0, "fleas": 34.0,
                "mosquitos": 4.0, "no_bites": 1.0, "spiders": 2.0, "ticks": 1.0,
            },
        }
        mock_vlm_q_json = json.dumps({
            "questions": [{
                "id": "vlm_linear_morning",
                "question_text": "Did these bumps appear in a line after sleeping?",
                "question_text_ta": "தூங்கி எழுந்த பிறகு இந்த தடிப்புகள் வரிசையாக தோன்றினவா?",
                "category": "Distribution",
                "clinical_rationale": "Separates bed_bugs from fleas.",
                "options": ["Yes", "No", "Not sure"],
                "class_likelihood_multipliers": {
                    "Yes": {c: (3.2 if c == "bed_bugs" else 0.7) for c in CLASSES},
                    "No": {c: (0.4 if c == "bed_bugs" else 1.2) for c in CLASSES},
                    "Not sure": {c: 1.0 for c in CLASSES},
                },
            }]
        })

        with patch("vlm_reasoner._invoke_vlm", return_value=(mock_vlm_q_json, "vlm_api")):
            res = select_clarification_questions(self.dummy_image, ambig, max_questions=2)

        self.assertTrue(res["needs_clarification"])
        self.assertEqual(res["source"], "vlm_dynamic")
        q = res["questions"][0]
        self.assertIn("question_text_ta", q)

        # Test descriptive + Yes answer submission back to VLM
        mock_ans_json = json.dumps({
            "core_answer": "Yes, linear bumps after waking up",
            "mapped_option": "Yes",
            "interpretation": "Strongly aligns with bed_bugs feeding track",
            "class_likelihood_multipliers": {c: (3.5 if c == "bed_bugs" else 0.6) for c in CLASSES},
        })
        init_probs = np.array([ambig["all_probabilities"][c] / 100.0 for c in CLASSES], dtype=np.float32)
        with patch("vlm_reasoner._invoke_vlm", return_value=(mock_ans_json, "vlm_api")):
            sub = submit_voice_answer_to_vlm(
                self.dummy_image,
                init_probs,
                q,
                "Yes I woke up this morning with three bites in a straight line",
            )
        self.assertEqual(sub["mapped_option"], "Yes")
        self.assertGreater(sub["updated_probs"][CLASSES.index("bed_bugs")], init_probs[CLASSES.index("bed_bugs")])

    def test_split_priors_trigger_at_70_vs_13_and_flip_to_chiggers_above_80(self):
        """
        Verifies Bed Bugs 70% vs Chiggers 13% triggers discriminator Q&A
        (Top-1 < 80% and Top-2 >= 10%) and confirming Chiggers trait flips
        posterior Chiggers probability from 13% to > 80%.
        """
        split_priors = {
            "top_predictions": [
                {"class": "bed_bugs", "confidence": 70.0},
                {"class": "chiggers", "confidence": 13.0},
                {"class": "fleas", "confidence": 7.0},
            ],
            "all_probabilities": {
                "ants": 2.0, "bed_bugs": 70.0, "chiggers": 13.0, "fleas": 7.0,
                "mosquitos": 3.0, "no_bites": 2.0, "spiders": 2.0, "ticks": 1.0,
            },
        }
        mock_vlm_q_json = json.dumps({
            "questions": [{
                "id": "vlm_bedbugs_vs_chiggers",
                "question_text": "Did intense itching occur around your ankles or waistband after tall grass outdoor exposure?",
                "question_text_ta": "புல்வெளிக்கு சென்ற பிறகு கணுக்கால் அல்லது இடுப்புப் பகுதியில் கடுமையான அரிப்பு ஏற்பட்டதா?",
                "category": "Environmental & Lesion Pattern",
                "clinical_rationale": "Isolates outdoor chigger exposure vs indoor nocturnal bed bugs.",
                "options": ["Yes", "No", "Not sure"],
                "class_likelihood_multipliers": {
                    "Yes": {c: (18.0 if c == "chiggers" else (0.15 if c == "bed_bugs" else 0.4)) for c in CLASSES},
                    "No": {c: (3.0 if c == "bed_bugs" else 0.5) for c in CLASSES},
                    "Not sure": {c: 1.0 for c in CLASSES},
                },
            }]
        })

        with patch("vlm_reasoner._invoke_vlm", return_value=(mock_vlm_q_json, "vlm_api")):
            res = select_clarification_questions(self.dummy_image, split_priors, max_questions=1)

        self.assertTrue(res["vlm_triggered"])
        self.assertTrue(res["needs_clarification"])
        q = res["questions"][0]

        mock_flip_json = json.dumps({
            "core_answer": "Confirmed intense ankle itching after tall grass exposure",
            "mapped_option": "Yes",
            "interpretation": "Pathognomonic for chiggers despite bed_bugs prior",
            "class_likelihood_multipliers": {
                c: (18.0 if c == "chiggers" else (0.12 if c == "bed_bugs" else 0.2))
                for c in CLASSES
            },
        })
        init_probs = np.array([split_priors["all_probabilities"][c] / 100.0 for c in CLASSES], dtype=np.float32)
        with patch("vlm_reasoner._invoke_vlm", return_value=(mock_flip_json, "vlm_api")):
            sub = submit_voice_answer_to_vlm(
                self.dummy_image,
                init_probs,
                q,
                "Yes I walked through tall grass and now my waistband and ankles itch like crazy",
                initial_dino_probs=init_probs,
            )
        chigger_after = float(sub["updated_probs"][CLASSES.index("chiggers")])
        self.assertEqual(CLASSES[int(np.argmax(sub["updated_probs"]))], "chiggers")
        self.assertGreater(chigger_after, 0.80, f"Expected Chiggers > 80%, got {chigger_after:.2%}")

    def test_tamil_announcement_mentions_issue_urgency_and_no_google_maps(self):
        ta_urgent = build_tamil_diagnosis_announcement("spiders", 88.0, "Urgent")
        ta_benign = build_tamil_diagnosis_announcement("no_bites", 91.0, "Low")
        self.assertIn("அவசர", ta_urgent)
        self.assertIn("பொத்தானை", ta_urgent)
        self.assertIn("மருத்துவப் பிரச்சனை எதுவும்", ta_benign)
        self.assertNotIn("google maps", ta_urgent.lower())
        self.assertNotIn("google maps", ta_benign.lower())


class TestNearbyCareStrictRadius(unittest.TestCase):
    def test_strict_radius_filtering_excludes_distant_hospitals(self):
        user_lat, user_lon = 13.0827, 80.2707  # Chennai center
        candidates = [
            {"name": "Far Hospital", "lat": 13.3000, "lon": 80.2707, "amenity": "hospital"},  # ~24 km away
            {"name": "Mid Clinic", "lat": 13.1050, "lon": 80.2707, "amenity": "clinic"},      # ~2.5 km away
            {"name": "Closest Hospital", "lat": 13.0900, "lon": 80.2707, "amenity": "hospital"},  # ~0.8 km away
        ]
        filtered = filter_nearby_facilities(user_lat, user_lon, candidates, radius_km=5.0)
        names = [f["name"] for f in filtered]
        self.assertEqual(names, ["Closest Hospital", "Mid Clinic"])
        self.assertNotIn("Far Hospital", names)

    def test_nearby_widget_html_no_google_maps(self):
        html = build_nearby_hospital_widget_html(radius_km=5)
        self.assertNotIn("google maps", html.lower())
        self.assertIn("haversineKm", html)


if __name__ == "__main__":
    unittest.main()
