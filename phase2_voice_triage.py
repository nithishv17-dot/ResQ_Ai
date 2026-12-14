"""
phase2_voice_triage.py
======================
Voice Pipeline Support for ResQ_Ai:
- Speech-to-Text (STT) via faster-whisper (supports both Tamil and English replies,
  both short Yes/No answers and full descriptive spoken sentences).
- Tamil Text-to-Speech (TTS) bridge via `tamil_tts.py` (Kokoro-82M-Tamil).
"""

import logging
import os
import re
import tempfile
from typing import Optional

from tamil_tts import synthesize_tamil_speech_bytes

logger = logging.getLogger("phase2_voice_triage")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

try:
    from config_utils import get_secret
    DEFAULT_WHISPER_MODEL = get_secret("WHISPER_MODEL_SIZE", "base") or "base"
except Exception:
    DEFAULT_WHISPER_MODEL = os.environ.get("WHISPER_MODEL_SIZE", "base")

_WHISPER_MODEL = None


def is_whisper_available() -> bool:
    """Checks whether faster-whisper is installed and importable."""
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def is_tts_available() -> bool:
    """Checks whether Kokoro Tamil TTS dependencies are importable."""
    try:
        import kokoro  # noqa: F401
        import phonemizer  # noqa: F401
        return True
    except ImportError:
        return False


def generate_tamil_audio_bytes(text: str, voice: str = "voices/ta_female.pt") -> Optional[bytes]:
    """Synthesizes Tamil audio bytes (24 kHz WAV) via Kokoro-82M-Tamil."""
    if not text or not text.strip():
        return None
    return synthesize_tamil_speech_bytes(text=text.strip(), voice=voice)


def render_tamil_audio_player(
    audio_bytes: Optional[bytes] = None,
    filename: Optional[str] = None,
    download_key: Optional[str] = None,
    autoplay: bool = True,
    trigger_mic_on_end: bool = False,
    *,
    wav_bytes: Optional[bytes] = None,
    file_name: Optional[str] = None,
    key: Optional[str] = None,
    **kwargs,
) -> None:
    """Renders a Streamlit `st.audio` WAV player beside a `st.download_button`."""
    data_bytes = audio_bytes if audio_bytes is not None else wav_bytes
    if not data_bytes:
        return

    resolved_filename = file_name or filename or "resq_audio_ta.wav"
    resolved_key = key or download_key or f"dl_ta_{resolved_filename}"

    import streamlit as st
    import streamlit.components.v1 as components

    col_audio, col_dl = st.columns([4, 1], vertical_alignment="center")
    with col_audio:
        st.audio(data_bytes, format="audio/wav", autoplay=autoplay)
    with col_dl:
        st.download_button(
            label="⬇️ Download WAV",
            data=data_bytes,
            file_name=resolved_filename,
            mime="audio/wav",
            key=resolved_key,
            use_container_width=True,
        )

    if trigger_mic_on_end:
        components.html(
            """
            <script>
              (function() {
                try {
                  const parentDoc = window.parent.document;
                  const audios = parentDoc.querySelectorAll('audio');
                  const targetAudio = audios.length ? audios[audios.length - 1] : null;
                  if (targetAudio && !targetAudio.dataset.resqMicBound) {
                    targetAudio.dataset.resqMicBound = '1';
                    targetAudio.addEventListener('ended', function() {
                      const micContainer = parentDoc.querySelector('[data-testid="stAudioInput"]');
                      if (micContainer) {
                        const btn = micContainer.querySelector('button');
                        if (btn) btn.click();
                      }
                    });
                  }
                } catch (e) {
                  console.warn('Auto-mic hook skipped:', e);
                }
              })();
            </script>
            """,
            height=0,
        )


def _get_whisper_model(model_size: str = DEFAULT_WHISPER_MODEL):
    """Initializes or returns cached faster-whisper WhisperModel singleton."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        from faster_whisper import WhisperModel

        logger.info(f"Loading faster-whisper model '{model_size}' on CPU int8...")
        _WHISPER_MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _WHISPER_MODEL


def transcribe_patient_audio(
    audio_bytes: Optional[bytes],
    model_size: str = DEFAULT_WHISPER_MODEL,
    language: Optional[str] = None,
) -> str:
    """Transcribes patient spoken audio using faster-whisper CPU int8."""
    if not audio_bytes or len(audio_bytes) < 100:
        return ""

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name

        model = _get_whisper_model(model_size=model_size)
        transcribe_kwargs = {
            "beam_size": 1,
            "condition_on_previous_text": False,
            "vad_filter": True,
        }
        if language:
            transcribe_kwargs["language"] = language

        segments, _ = model.transcribe(temp_path, **transcribe_kwargs)
        raw_text = " ".join(seg.text for seg in segments).strip()
        return re.sub(r"\s+", " ", raw_text).strip()
    except Exception as e:
        logger.warning(f"Whisper transcription circuit breaker triggered: {e}")
        return ""
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass