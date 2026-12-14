"""
tamil_tts.py
============
Tamil Text-to-Speech (TTS) module powered by ragunath-ravi/Kokoro-82M-Tamil
and phonemizer EspeakBackend (espeak-ng).

Downloads and caches `config.json`, `kokoro_tamil_kmodel.pth`, and
`voices/ta_female.pt` automatically at runtime without requiring a Hugging Face
API key, and outputs 24,000 Hz WAV audio.
"""

from __future__ import annotations

import io
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
import kokoro.pipeline as _kokoro_pipeline
from kokoro import KModel, KPipeline
from phonemizer.backend import EspeakBackend

logger = logging.getLogger("ResQ_TamilTTS")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

REPO_ID = "ragunath-ravi/Kokoro-82M-Tamil"
SAMPLE_RATE = 24000
DEFAULT_VOICE = "voices/ta_female.pt"
MAX_IPA_CHARS = 400

_TTS_CACHE: Dict[str, object] = {}


def _configure_espeak_if_needed() -> None:
    """
    Uses system espeak-ng when available (e.g., Debian/Ubuntu packages.txt),
    or falls back to bundled espeakng-loader on Windows/environments without a
    global espeak-ng binary.
    """
    if _TTS_CACHE.get("espeak_configured"):
        return

    if not shutil.which("espeak-ng") and not shutil.which("espeak"):
        try:
            import espeakng_loader
            from phonemizer.backend.espeak.wrapper import EspeakWrapper

            EspeakWrapper.set_library(espeakng_loader.get_library_path())
            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        except Exception as e:
            logger.warning(f"espeakng_loader fallback skipped or failed: {e}")

    _TTS_CACHE["espeak_configured"] = True


def _get_espeak_backend() -> EspeakBackend:
    """Returns a cached Tamil EspeakBackend instance."""
    if "backend" not in _TTS_CACHE:
        _configure_espeak_if_needed()
        try:
            backend = EspeakBackend(
                language="ta",
                preserve_punctuation=True,
                with_stress=True,
            )
        except Exception:
            # Force bundled espeakng_loader library if default lookup failed
            import espeakng_loader
            from phonemizer.backend.espeak.wrapper import EspeakWrapper

            EspeakWrapper.set_library(espeakng_loader.get_library_path())
            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
            backend = EspeakBackend(
                language="ta",
                preserve_punctuation=True,
                with_stress=True,
            )
        _TTS_CACHE["backend"] = backend
    return _TTS_CACHE["backend"]  # type: ignore[return-value]


def _resolve_voice_filename(voice: str) -> str:
    clean = (voice or DEFAULT_VOICE).strip().replace("\\", "/")
    if not clean.endswith(".pt"):
        clean = f"voices/{clean}.pt"
    return clean


def _download_model_assets(voice: str = DEFAULT_VOICE) -> Tuple[str, str, str]:
    """
    Downloads and caches config.json, kokoro_tamil_kmodel.pth, and voice weights
    from ragunath-ravi/Kokoro-82M-Tamil without requiring an HF API key.
    """
    config_path = _TTS_CACHE.get("config_path")
    model_path = _TTS_CACHE.get("model_path")

    if not config_path:
        config_path = hf_hub_download(repo_id=REPO_ID, filename="config.json", token=False)
        _TTS_CACHE["config_path"] = config_path
    if not model_path:
        model_path = hf_hub_download(
            repo_id=REPO_ID,
            filename="kokoro_tamil_kmodel.pth",
            token=False,
        )
        _TTS_CACHE["model_path"] = model_path

    voice_file = _resolve_voice_filename(voice)
    if os.path.exists(voice):
        voice_path = voice
    else:
        voice_cache: Dict[str, str] = _TTS_CACHE.setdefault("voices", {})  # type: ignore[assignment]
        if voice_file not in voice_cache:
            voice_cache[voice_file] = hf_hub_download(
                repo_id=REPO_ID,
                filename=voice_file,
                token=False,
            )
        voice_path = voice_cache[voice_file]

    return str(config_path), str(model_path), str(voice_path)


def _load_remapped_kokoro_weights(kmodel: KModel, model_path: str) -> None:
    """
    Remaps DataParallel ('module.') and torch.nn.utils.parametrizations.weight_norm
    ('.parametrizations.weight.original0/1' -> '.weight_g/.weight_v') keys present in
    kokoro_tamil_kmodel.pth so kokoro's legacy weight_norm layers load cleanly.
    """
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    for comp_name, raw_sd in ckpt.items():
        if not hasattr(kmodel, comp_name):
            continue
        remapped = {}
        for k, val in raw_sd.items():
            clean_k = k[7:] if k.startswith("module.") else k
            clean_k = clean_k.replace(".parametrizations.weight.original0", ".weight_g")
            clean_k = clean_k.replace(".parametrizations.weight.original1", ".weight_v")
            remapped[clean_k] = val
        getattr(kmodel, comp_name).load_state_dict(remapped, strict=False)


def get_kokoro_pipeline(voice: str = DEFAULT_VOICE) -> Tuple[KModel, KPipeline, torch.Tensor]:
    """Initializes and caches KModel, KPipeline(lang_code='ta'), and loaded voice Tensor."""
    config_path, model_path, voice_path = _download_model_assets(voice=voice)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if "pipeline" not in _TTS_CACHE or "kmodel" not in _TTS_CACHE:
        _configure_espeak_if_needed()
        # Register 'ta' cleanly on kokoro.pipeline.LANG_CODES so KPipeline(lang_code="ta") initializes on stock kokoro
        _kokoro_pipeline.LANG_CODES.setdefault("ta", "ta")

        kmodel = KModel(repo_id=REPO_ID, config=config_path, model=model_path)
        _load_remapped_kokoro_weights(kmodel, model_path)
        kmodel = kmodel.to(device).eval()

        pipe = KPipeline(lang_code="ta", model=kmodel, repo_id=REPO_ID, device=device)
        _TTS_CACHE["kmodel"] = kmodel
        _TTS_CACHE["pipeline"] = pipe

    voice_tensors: Dict[str, torch.Tensor] = _TTS_CACHE.setdefault("voice_tensors", {})  # type: ignore[assignment]
    if voice_path not in voice_tensors:
        voice_tensors[voice_path] = torch.load(voice_path, map_location=device, weights_only=True)

    return _TTS_CACHE["kmodel"], _TTS_CACHE["pipeline"], voice_tensors[voice_path]  # type: ignore[return-value]


def tamil_to_ipa(text: str) -> str:
    """
    Converts Tamil text into normalized IPA phonemes using EspeakBackend,
    replacing unsupported characters ('\\u026d' -> 'l', '\\u0289' -> 'u').
    """
    clean_text = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean_text:
        return ""

    backend = _get_espeak_backend()
    phonemized = backend.phonemize([clean_text], strip=True)
    ipa = phonemized[0] if phonemized else ""
    return ipa.replace("\u026d", "l").replace("\u0289", "u").strip()


def _split_into_safe_chunks(text: str, max_ipa_chars: int = MAX_IPA_CHARS) -> List[str]:
    """Splits text into chunks whose IPA length stays safely under Kokoro's 510 limit."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return []

    sentences = [s.strip() for s in re.split(r"(?<=[.!?।\n,;])\s+", clean) if s.strip()]
    if not sentences:
        sentences = [clean]

    chunks: List[str] = []
    current = ""
    for sent in sentences:
        candidate = f"{current} {sent}".strip() if current else sent
        if len(tamil_to_ipa(candidate)) <= max_ipa_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)
            current = ""

        # If a single clause is still too long, split on word boundaries
        if len(tamil_to_ipa(sent)) <= max_ipa_chars:
            current = sent
        else:
            words = sent.split()
            word_buf = ""
            for w in words:
                cand_w = f"{word_buf} {w}".strip() if word_buf else w
                if len(tamil_to_ipa(cand_w)) <= max_ipa_chars:
                    word_buf = cand_w
                else:
                    if word_buf:
                        chunks.append(word_buf)
                    word_buf = w
            if word_buf:
                current = word_buf

    if current:
        chunks.append(current)
    return chunks


def _synthesize_pcm16(text: str, voice: str = DEFAULT_VOICE) -> np.ndarray:
    """Runs Kokoro-82M-Tamil via pipe.generate_from_tokens(tokens=ipa, voice=voice_tensor) and returns mono int16 PCM."""
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Cannot synthesize empty Tamil text.")

    kmodel, pipe, voice_tensor = get_kokoro_pipeline(voice=voice)
    chunks = _split_into_safe_chunks(clean_text)

    audio_tensors: List[torch.Tensor] = []
    pause = torch.zeros(int(SAMPLE_RATE * 0.08), dtype=torch.float32)

    for chunk in chunks:
        ipa = tamil_to_ipa(chunk)
        if not ipa:
            continue
        token_ids = [idx for idx in (kmodel.vocab.get(ch) for ch in ipa) if idx is not None]
        logger.info("Kokoro IPA='%s' -> token_ids(%d)=%s", ipa, len(token_ids), token_ids)
        if not token_ids:
            raise ValueError(f"No valid Kokoro vocab token IDs mapped from IPA '{ipa}'.")

        chunk_audios = [
            audio.detach().cpu().reshape(-1).to(torch.float32)
            for _, _, audio in pipe.generate_from_tokens(
                tokens=ipa,
                voice=voice_tensor,
                speed=1.0,
            )
            if audio is not None and audio.numel() > 0
        ]
        if chunk_audios:
            audio_tensors.extend(chunk_audios)
            audio_tensors.append(pause)

    if not audio_tensors:
        raise RuntimeError("Kokoro-82M-Tamil returned no audio samples for input text.")

    if len(audio_tensors) > 1 and audio_tensors[-1] is pause:
        audio_tensors.pop()

    wav = torch.cat(audio_tensors, dim=0).cpu().numpy().astype(np.float32)
    wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1.0:
        wav = wav / peak
    return (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)


def synthesize_tamil_speech(
    text: str,
    output_path: str = "output_ta.wav",
    voice: str = DEFAULT_VOICE,
) -> str:
    """
    Synthesizes spoken Tamil audio at 24,000 Hz mono 16-bit PCM using
    Kokoro-82M-Tamil and writes a WAV file to `output_path`.
    """
    pcm16 = _synthesize_pcm16(text=text, voice=voice)
    out_file = Path(output_path)
    if out_file.parent and str(out_file.parent) != ".":
        out_file.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_file), pcm16, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return str(out_file)


def synthesize_tamil_speech_bytes(
    text: str,
    voice: str = DEFAULT_VOICE,
) -> Optional[bytes]:
    """Helper returning 24,000 Hz 16-bit PCM WAV bytes in memory (circuit-breaker safe)."""
    try:
        pcm16 = _synthesize_pcm16(text=text, voice=voice)
        buf = io.BytesIO()
        sf.write(buf, pcm16, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        buf.seek(0)
        return buf.getvalue()
    except Exception as e:
        logger.warning(f"Tamil TTS synthesis circuit breaker triggered: {e}")
        return None
