"""
test_phase2_voice_triage.py
===========================
Test Suite for Tamil TTS (Kokoro-82M-Tamil) & Whisper STT Voice Pipeline.

Validates:
    1. Speech-to-Text (STT): faster-whisper CPU int8 transcription & circuit breakers.
    2. Tamil Text-to-Speech (TTS): 24,000 Hz WAV synthesis via Kokoro-82M-Tamil & circuit breakers.
    3. Multimodal Gatekeeper Non-Interference with app.py clinical helpers.
"""

import os
import unittest
import numpy as np

from phase2_voice_triage import (
    generate_tamil_audio_bytes,
    transcribe_patient_audio,
    is_whisper_available,
    is_tts_available,
)
from app import get_clinical_weights, resolve_multimodal_conflict, CLASSES


class TestTamilTTSVoiceBridge(unittest.TestCase):
    """Verifies Kokoro Tamil TTS synthesis bridge."""

    def test_tts_dependencies_available(self):
        self.assertTrue(is_tts_available())
        self.assertTrue(is_whisper_available())

    def test_generate_tamil_audio_bytes_valid(self):
        audio = generate_tamil_audio_bytes("வணக்கம்! இது பரிசோதனை.")
        self.assertIsNotNone(audio)
        self.assertGreater(len(audio), 2000)

    def test_tts_circuit_breaker_on_empty(self):
        self.assertIsNone(generate_tamil_audio_bytes(""))
        self.assertIsNone(generate_tamil_audio_bytes("   "))


class TestSpeechToText(unittest.TestCase):
    """Verifies STT transcription using faster-whisper CPU int8."""

    def test_transcribe_patient_audio_with_sample(self):
        cache_path = os.path.join(os.path.dirname(__file__), "voice_cache", "q1.mp3")
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                sample_bytes = f.read()
            text = transcribe_patient_audio(sample_bytes)
            self.assertIsInstance(text, str)
            self.assertGreater(len(text), 0)

    def test_stt_circuit_breaker_on_corrupt_or_empty(self):
        self.assertEqual(transcribe_patient_audio(None), "")
        self.assertEqual(transcribe_patient_audio(b""), "")
        self.assertEqual(transcribe_patient_audio(b"corrupted raw random bytes 12345"), "")


class TestBayesianFusionNonInterference(unittest.TestCase):
    """Verifies core clinical weight normalization and conflict gatekeeper."""

    def test_conflict_gatekeeper_threshold_intact(self):
        cnn_probs = np.zeros(len(CLASSES), dtype=np.float32)
        cnn_probs[CLASSES.index("spiders")] = 0.90
        cnn_probs[CLASSES.index("mosquitos")] = 0.10

        prior_probs = np.zeros(len(CLASSES), dtype=np.float32)
        prior_probs[CLASSES.index("ticks")] = 0.90
        prior_probs[CLASSES.index("bed_bugs")] = 0.10

        is_conflict, final_probs, msg = resolve_multimodal_conflict(
            cnn_probs, prior_probs, confidence_threshold=0.50, similarity_threshold=0.35
        )
        self.assertTrue(is_conflict)
        self.assertIn("Conflict Detected", msg)
        np.testing.assert_array_almost_equal(final_probs, cnn_probs)

    def test_clinical_weights_normalize(self):
        has_text, prior_vec = get_clinical_weights(
            location="Ankles / Feet / Lower Legs",
            timing="Delayed reaction over 1–3 days (Gradual itching)",
            symptoms=["Intense itching with small red papules"],
        )
        self.assertTrue(has_text)
        self.assertEqual(len(prior_vec), len(CLASSES))
        self.assertAlmostEqual(float(np.sum(prior_vec)), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
