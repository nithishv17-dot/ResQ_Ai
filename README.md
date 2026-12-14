# ResQ_Ai — Explainable Multimodal Bug Bite Classifier (Phase III)

[![Python 3.10 | 3.11](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch Swin-B v5](https://img.shields.io/badge/PyTorch-Swin--Base%20v5-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Kokoro-82M-Tamil](https://img.shields.io/badge/TTS-Kokoro--82M--Tamil-10B981)](https://huggingface.co/ragunath-ravi/Kokoro-82M-Tamil)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

**ResQ_Ai (Phase III)** is a production-ready, explainable multimodal arthropod bite triage platform classifying **`ants`**, **`bed_bugs`**, **`chiggers`**, **`fleas`**, **`mosquitoes`**, **`no_bite`**, **`spiders`**, and **`ticks`**. It unites fine-tuned **Swin-Base v5** visual classification (with multi-model specialist routing), a **mandatory zero-leak top-2 VLM clinical discriminator**, **full two-way Tamil/English voice interaction**, **Explainable AI (XAI) lesion localization**, and **strict nearby-radius hospital guidance**.

---

## 3-Phase Development Roadmap

| Dimension | Phase I (`main`) | Phase II (`PHASE-II`) | Phase III (`PHASE-III` — Current) |
| :--- | :--- | :--- | :--- |
| **Vision Model** | Keras CNN multi-model baseline (`MobileNetV2`, `VGG16`, `InceptionV3`, `DenseNet169` stacked) | Individual PyTorch ViTs (`DINOv2`, `Swin-B`) + CNN & handcrafted descriptors | Fine-tuned **`Swin-Base v5`** (`swin_v5_skintone_best.pth`, 3-view TTA) + class-specialist routing (`DINOv2`, `DenseNet169`) |
| **Accuracy** | Keras stacked ensemble baseline (~80.49% test acc) | Swin-B & DINOv2 Phase 2 baselines (~83.50%–86.08% test acc) | **~89.66% test accuracy & 0.8950 macro F1** with 3-view TTA on deduplicated, skin-tone balanced data (`0.9070` val macro F1) |
| **Questioning Flow** | Fixed 3-question static symptom form | Multi-step dynamic uncertainty/mutual-information follow-ups | **Single targeted top-2 VLM discriminator question** + Bayesian posterior probability flipper (zero early class leaks) |
| **Voice Support** | Text / UI dropdowns only | Voice symptom input (`faster-whisper` STT + prompt audio) | **Full two-way voice loop**: `faster-whisper` STT reply capture + **`Kokoro-82M-Tamil`** 24 kHz TTS guidance |
| **Explainability** | Probability breakdown bars | Handcrafted lesion biomarkers (erythema, texture, morphology) | **XAI visual heatmaps** + VLM visual/differential rationale + pre/post-VLM posterior trace |

---

## Phase Progression Summary

- **Phase I Summary ([`main`](https://github.com/nithishv17-dot/ResQ_Ai)):** Established the 8-class Keras transfer-learning stacked ensemble (`MobileNetV2`, `VGG16`, `InceptionV3`, `DenseNet169`) paired with a fixed 3-question static symptom questionnaire, rule-based Bayesian priors, and visual-vs-text conflict rejection.
- **Phase II Summary ([`PHASE-II`](https://github.com/nithishv17-dot/ResQ_Ai/tree/PHASE-II)):** Introduced PyTorch Vision Transformers (`DINOv2` & `Swin Transformer`), multi-step uncertainty/entropy-driven dynamic follow-up questioning (`VisualTriageQuestionEngine`), initial `faster-whisper` voice input support, and a FastAPI REST backend.

---

## Phase III Production Architecture

### 1. Fine-Tuned `Swin-Base v5` & Deduplicated Training Pipeline
- **Primary Model (`swin_v5_skintone_best.pth`):** Fine-tuned `swin_base_patch4_window7_224` checkpoint trained on a **SHA-256 deduplicated**, class-balanced, skin-tone augmented 8-class dataset (`errosImgLable.py`), achieving **~89.66% test accuracy** and **0.8950 macro F1** with **3-view Test-Time Augmentation (TTA)**.
- **Specialist Routing (`specialist_router.py`, `inference.py`, `swin_classifier.py`):** Supports direct `Swin-Base v5` inference as well as 3-model specialist routing across `Swin-Base v5` (generalist), `DINOv2 ViT` (`ants` specialist), and `DenseNet169` (`chiggers` specialist) with confidence-gated soft-average fallback.

### 2. Targeted Top-2 VLM Discriminator Gate (`vlm_reasoner.py`)
- Generates a **single unique, high-precision clinical discriminator question** in Tamil/English aimed specifically at separating the **top-2 competing bite classes** (with offline deterministic pair discriminators in `clinical_discriminator_data.py` if VLM API credentials are absent).
- **Mandatory Zero-Leak Gate:** Never exposes preliminary class labels or confidence scores before the user completes verification; applies Bayesian posterior re-scoring (`submit_voice_answer_to_vlm`) upon answer submission.

### 3. Full Two-Way Tamil/English Voice Pipeline (`tamil_tts.py`, `phase2_voice_triage.py`, `nearby_care.py`)
- **Spoken Questions & Guidance (TTS):** Synthesizes 24,000 Hz PCM WAV Tamil speech using **`ragunath-ravi/Kokoro-82M-Tamil`** with `espeak-ng` Tamil-to-IPA phonemization (`tamil_to_ipa`) and inline audio download controls.
- **Hands-Free Capture (STT):** Automatically enables microphone capture after question playback and transcribes Tamil/English replies (Yes/No or free-form clinical descriptions) via CPU `faster-whisper`, turning the mic off immediately after capture.
- **Nearby Medical Care:** Interactive strict-radius hospital locator (`nearby_care.py`) guiding users to nearby facilities within their selected radius (`2 km` / `5 km` / `10 km`).

### 4. Explainable AI (XAI) & Clinical Rationale
- Produces **XAI visual heatmaps** highlighting lesion regions driving predictions alongside handcrafted morphological/erythema descriptors (`src/features/image_descriptors.py`), VLM visual findings & red-flag triage rationale, and a Pre/Post-VLM posterior inspection trace.

---

## Folder Structure (`PHASE-III`)

```text
ResQ_Ai/ (PHASE-III)
├── app.py                              # Main Streamlit app (3-model/Swin v5 router, Tamil VLM Q&A, XAI, nearby care)
├── api.py                              # FastAPI REST backend (/predict, /predict/interactive, /health)
├── swin_classifier.py                  # PyTorch Swin-Base v5 loader & inference interface
├── inference.py                        # PyTorch DINOv2 + TTA specialist loader
├── specialist_router.py                # 3-model specialist router & Keras DenseNet169 extractor
├── vlm_reasoner.py                     # Dynamic top-2 VLM question generator & Bayesian posterior flipper
├── clinical_discriminator_data.py      # Offline clinical pair discriminator bank (EN/TA)
├── tamil_tts.py                        # Kokoro-82M-Tamil 24 kHz TTS engine (espeak-ng IPA pipeline)
├── phase2_voice_triage.py              # faster-whisper STT + Streamlit audio player/download controls
├── nearby_care.py                      # Strict-radius nearby hospital geolocation widget
├── config_utils.py                     # Unified Streamlit secrets & .env configuration reader
├── errosImgLable.py                    # SHA-256 dataset deduplication & canonical 8-class splitter
├── evaluate_models.py                  # 8-class benchmark & error extraction script
├── evaluate_test_set.py                # Multi-branch test-set evaluator
├── predict.py                          # CLI inference runner
├── db_manager.py                       # Optional MongoDB Atlas audit logger
├── download_model.py                   # Automated Keras ensemble stream downloader
├── src/
│   ├── features/image_descriptors.py   # XAI visual biomarkers (color, GLCM, LBP, SIFT, morphology)
│   ├── models/descriptor_model.py      # Calibrated PCA-LogReg descriptor classifier
│   ├── models/meta_learner.py          # Tri-branch stacking & weighted fusion orchestrator
│   └── triage/image_question_engine.py # Uncertainty metrics & Bayesian update utilities
├── models/                             # swin_v5_skintone_best.pth, dinov2_bug_bite_phase2_soc_best.pth, etc.
├── model test/                         # Exported benchmark CSVs, confusion matrices & error logs
├── test_*.py                           # Unit & end-to-end voice/VLM/router/AppTest suites
├── packages.txt                        # System apt dependency (espeak-ng) for cloud hosting
├── requirements.txt                    # Python dependencies
├── .streamlit/secrets.toml.example     # Streamlit Cloud secrets template
└── .env.example                        # Local environment template (HF_TOKEN, MODEL paths, MONGO_URI)
```

---

## Quick-Start Setup Commands

### 1. Clone & Checkout `PHASE-III`
```bash
git clone https://github.com/nithishv17-dot/ResQ_Ai.git
cd ResQ_Ai
git checkout PHASE-III
```

### 2. Install System Dependency (`espeak-ng` for Tamil TTS)
- **Ubuntu / Debian / Streamlit Cloud (`packages.txt`):**
  ```bash
  sudo apt-get update && sudo apt-get install -y espeak-ng
  ```
- **Windows:** Install `espeak-ng` MSI from the official release and ensure `eSpeak NG` is on `PATH`.

### 3. Create Environment, Configure Secrets & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
copy .streamlit\secrets.toml.example .streamlit\secrets.toml
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Add your `HF_TOKEN` (optional for VLM API dynamic questions; offline fallback works without it) inside `.env` or `.streamlit/secrets.toml`.

### 4. Run Application & Verify Tests
```bash
# Run the Streamlit production app
streamlit run app.py

# Or start the FastAPI service
uvicorn api:app --host 0.0.0.0 --port 8000

# Run Phase III verification suite
python -m unittest test_swin_integration.py test_specialist_router.py test_voice_tamil_vlm_pipeline.py -v
```

---

## Medical Disclaimer

> [!WARNING]
> ResQ_Ai is an **AI research and decision-support triage tool**, not a licensed medical diagnosis system or replacement for professional clinical care. Dermatological presentations vary widely across skin tones, lighting, and stages of inflammation, and bites can trigger secondary infections or systemic reactions. Always consult a licensed healthcare provider—and seek immediate emergency care if you notice expanding redness/ulceration, severe swelling, fever, dizziness, or difficulty breathing.
