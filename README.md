# ResQ_Ai — Bug Bite Classifier (Phase I)

[![Python 3.10 | 3.11](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.20+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MongoDB Atlas](https://img.shields.io/badge/MongoDB-Atlas-47A248?logo=mongodb&logoColor=white)](https://www.mongodb.com/atlas)

**ResQ_Ai (Phase I)** is an 8-class arthropod bite and skin-reaction screening prototype designed to classify lesion images across **`ants`**, **`bed_bugs`**, **`chiggers`**, **`fleas`**, **`mosquitoes`**, **`no_bite`**, **`spiders`**, and **`ticks`**, paired with a fixed symptom questionnaire for basic first-aid triage.

---

## Core Architecture

### 1. Keras Multi-Model Vision Backbone
- **Transfer Learning Baseline:** Evaluates four pretrained convolutional architectures (**`MobileNetV2`**, **`VGG16`**, **`InceptionV3`**, and **`DenseNet169`**) combined in a TensorFlow/Keras stacked ensemble (`models/bug_bite_8class_stacked_model.keras`).
- **Image Preprocessing:** Resizes uploaded lesion imagery to `224×224` RGB and applies dataset channel-mean normalization (`R=170.88`, `G=134.77`, `B=118.84`) before scaling by `1/255.0`.
- **Automated Model Download:** `download_model.py` streams and caches the `.keras` model checkpoint from GitHub Releases into `models/` when missing locally.

### 2. Fixed 3-Question Static Symptom Intake
- Combines image predictions with a **fixed 3-question static questionnaire** capturing:
  1. **Anatomical Location** (e.g., ankles, waistband, exposed areas while sleeping, scalp/ears)
  2. **Symptom Onset Timing** (immediate sharp sting vs. morning discovery vs. delayed 1–3 day onset)
  3. **Clinical Signs** (linear clusters, intense itching papules, bullseye rash, pustules, or central necrosis)
- Applies rule-based clinical weighting with automated visual-vs-text conflict rejection (`Top CNN Confidence >= 50%` and mismatch or low cosine similarity `< 0.35`) to generate risk levels and basic first-aid guidance.

---

## Tech Stack

- **Language:** Python 3.10 / 3.11
- **Deep Learning:** TensorFlow 2.x / Keras (`MobileNetV2`, `VGG16`, `InceptionV3`, `DenseNet169`)
- **Web App & API Readiness:** Streamlit (`app.py`), CLI inference (`predict.py`), REST-compatible inference utilities
- **Data & Persistence:** NumPy, Pillow, Scikit-Learn, MongoDB Atlas (`db_manager.py`, optional offline fallback)

---

## Phase I Folder Structure

```text
ResQ_Ai/ (main)
├── app.py                  # Streamlit screening UI + fixed 3-question symptom intake
├── predict.py              # CLI inference script (single image or batch directory)
├── evaluate_test_set.py    # Batch test-split evaluation script
├── download_model.py       # Automated GitHub Release downloader for .keras model
├── db_manager.py           # Optional MongoDB Atlas prediction & progression logger
├── requirements.txt        # Python dependencies (TensorFlow, Streamlit, Scikit-Learn, etc.)
├── .env.example            # Environment variable template (MODEL_PATH, MODEL_URL, MONGO_URI)
├── .gitignore              # Git ignore rules for large binaries, venv, and secrets
├── models/                 # Target directory for bug_bite_8class_stacked_model.keras
└── test_images/            # Sample lesion image(s) for smoke testing
```

---

## Quick-Start Setup & Run

### 1. Clone & Checkout `main`
```bash
git clone https://github.com/nithishv17-dot/ResQ_Ai.git
cd ResQ_Ai
git checkout main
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

### 3. Launch the Application
```bash
streamlit run app.py
```

*(Optional CLI check on `test_images/`: `python predict.py --image "test_images/es_spidersimage207 (copy).jpg"`)*

---

## Medical Disclaimer

> [!WARNING]
> ResQ_Ai is an **educational and decision-support screening prototype**, not a certified medical device or diagnostic substitute. Skin lesions caused by arthropod bites can resemble infections, allergic reactions, or systemic dermatological conditions. Always seek evaluation from a qualified healthcare professional—especially if you experience spreading redness, worsening pain, fever, necrotic skin changes, or signs of an allergic reaction.
