# ResQ_Ai — Bug Bite Classifier (Phase II)

[![Python 3.10 | 3.11](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ViT%20%2F%20Swin-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.20+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

**ResQ_Ai (Phase II)** upgrades the 8-class arthropod bite screening system (`ants`, `bed_bugs`, `chiggers`, `fleas`, `mosquitoes`, `no_bite`, `spiders`, `ticks`) with PyTorch Vision Transformers, dynamic context-aware follow-up questioning, hands-free voice symptom intake, and a FastAPI REST backend.

---

## Phase I vs. Phase II Progression

| Capability | Phase I (`main`) | Phase II (`PHASE-II`) |
| :--- | :--- | :--- |
| **Vision Model** | Keras CNN multi-model baseline (`MobileNetV2`, `VGG16`, `InceptionV3`, `DenseNet169` stacked ensemble) | Individual PyTorch Vision Transformer backbones (**`DINOv2`** & **`Swin Transformer`**) integrated with CNN & handcrafted visual descriptors |
| **Questioning Flow** | Fixed 3-question static symptom form (Location, Timing, Signs) | **Dynamic context-aware follow-up questions** driven by prediction uncertainty & mutual information gain (`VisualTriageQuestionEngine`) |
| **Input Mode** | Image upload + manual form selection | Image upload + **voice input support** (`faster-whisper` Speech-to-Text + prompt audio) & text fallback |
| **Serving Interfaces** | Streamlit UI + CLI | Streamlit UI (`app.py`) + **FastAPI REST backend** (`api.py`: `/predict`, `/predict/interactive`) |

---

## Phase Recap & Core Upgrades

### Phase I Baseline Recap
- Built an 8-class lesion classifier evaluating **Keras CNN transfer learning** backbones (`MobileNetV2`, `VGG16`, `InceptionV3`, `DenseNet169`) with channel-mean normalization (`R=170.88`, `G=134.77`, `B=118.84`) and a **fixed 3-question static symptom intake** combined via Bayesian priors and conflict rejection.

### Phase II Upgrades
- **Vision Transformers in PyTorch (`swin_classifier.py`, `src/models/meta_learner.py`):** Introduces PyTorch Vision Transformer models (**`DINOv2`** / **`Swin Transformer`**, `swin_base_patch4_window7_224`) alongside multi-branch probability fusion and handcrafted biological descriptors (`src/features/image_descriptors.py`, `src/models/descriptor_model.py`).
- **Dynamic Context-Aware Questioning (`src/triage/image_question_engine.py`):** Replaces static triage forms with `VisualTriageQuestionEngine`, ranking targeted follow-up questions using prediction entropy, top-2 margin uncertainty, and mutual information gain to perform Bayesian posterior updates.
- **Voice Input Support (`phase2_voice_triage.py`):** Enables hands-free symptom dictation and in-browser microphone capture transcribed via offline CPU `faster-whisper` (`int8`), paired with spoken audio prompts (`gTTS`) and non-blocking text fallbacks.
- **FastAPI Backend (`api.py`):** Exposes `/health`, `/classes`, `/predict`, and `/predict/interactive` endpoints with visual descriptor biomarkers.

---

## Folder Structure (`PHASE-II`)

```text
ResQ_Ai/ (PHASE-II)
├── app.py                              # Interactive Streamlit app (ViT + CNN fusion, voice UI, dynamic triage)
├── api.py                              # FastAPI REST backend (/predict, /predict/interactive, /health)
├── swin_classifier.py                  # PyTorch Swin-Base Transformer loader & fusion adapter
├── phase2_voice_triage.py              # Voice symptom capture (faster-whisper STT + gTTS prompts)
├── classical_features.py               # Out-of-fold classical visual descriptor training/pipeline
├── predict.py                          # CLI multi-branch inference script
├── evaluate_test_set.py                # Test-split evaluation benchmark
├── download_model.py                   # Automated GitHub Release model downloader
├── db_manager.py                       # Optional MongoDB Atlas audit & progression logger
├── src/
│   ├── features/image_descriptors.py   # Color, GLCM, LBP, SIFT, BoVW & lesion morphology extractors
│   ├── models/descriptor_model.py      # Calibrated PCA-LogisticRegression descriptor classifier
│   ├── models/meta_learner.py          # Multi-branch probability fusion & meta-learner
│   └── triage/image_question_engine.py # Dynamic uncertainty & mutual-information question engine
├── models/                             # Local model checkpoints directory
├── voice_cache/                        # Cached spoken triage prompts
├── test_*.py                           # Unit & FastAPI integration tests
├── requirements.txt                    # Python dependencies (PyTorch, timm, TensorFlow, FastAPI, Whisper)
└── .env.example                        # Environment configuration template
```

---

## Quick-Start Setup & Run

### 1. Clone & Checkout `PHASE-II`
```bash
git clone https://github.com/nithishv17-dot/ResQ_Ai.git
cd ResQ_Ai
git checkout PHASE-II
```

### 2. Create Virtual Environment & Install Dependencies
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

### 3. Run Streamlit UI or FastAPI Server & Tests
```bash
# Launch interactive Streamlit triage interface
streamlit run app.py

# Or start the FastAPI REST server
uvicorn api:app --host 0.0.0.0 --port 8000

# Run Phase II unit and integration tests
python -m unittest test_swin_integration.py test_image_questions.py test_phase2_voice_triage.py -v
```

---

## Medical Disclaimer

> [!WARNING]
> ResQ_Ai is an **educational and clinical decision-support prototype**, not a licensed medical diagnostic device. Visual predictions and dynamic symptom questions are intended solely for preliminary screening awareness. Consult a qualified physician or dermatologist for diagnosis and treatment—especially if a lesion spreads rapidly, blisters, turns necrotic, or is accompanied by fever or breathing difficulty.
