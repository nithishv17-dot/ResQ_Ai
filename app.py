"""
app.py
======
ResQ_Ai Root Streamlit Application:
- Primary server-side DINOv2 + TTA classifier (`inference.py`)
- Exclusive dynamic VLM follow-up questioning (`vlm_reasoner.py`, zero static question banks)
- Tamil voice Q&A loop & spoken diagnosis via Kokoro-82M-Tamil (`tamil_tts.py`) + Faster-Whisper STT (`phase2_voice_triage.py`)
- Strict conditional microphone activation (active ONLY after dynamic question audio playback, turned OFF immediately after capture)
- Strict nearby-radius hospital guidance button (`nearby_care.py`, zero Google Maps references)
"""

import hashlib
import importlib
import logging
import os
import pathlib
from typing import Any, Dict, List, Optional

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from config_utils import get_secret
from db_manager import BiteDBManager
from inference import (
    predict_with_tta,
    MODEL_PATH as DINO_MODEL_PATH,
    DEVICE as DINO_DEVICE,
)
from specialist_router import (
    DenseNet169Specialist,
    SWIN_CONF_THRESHOLD,
    predict_with_specialist_router,
)
from nearby_care import build_nearby_hospital_widget_html
import phase2_voice_triage as _pvt

if not hasattr(_pvt, "render_tamil_audio_player"):
    importlib.reload(_pvt)

from phase2_voice_triage import (
    transcribe_patient_audio,
    generate_tamil_audio_bytes,
    render_tamil_audio_player,
    is_whisper_available,
    is_tts_available,
)
from vlm_reasoner import (
    ENTROPY_TRIGGER_THRESHOLD,
    apply_answers_to_posterior,
    build_tamil_diagnosis_announcement,
    compute_prediction_entropy,
    generate_clinical_rationale,
    generate_dynamic_questions,
    select_clarification_questions,
    submit_voice_answer_to_vlm,
)

# ---------------------------------------------------------
# Page Configuration & Constants
# ---------------------------------------------------------
st.set_page_config(
    page_title="ResQ_Ai · Voice-Driven Insect Bite Triage",
    page_icon="🦟",
    layout="wide",
)

CLASSES: List[str] = [
    "ants",
    "bed_bugs",
    "chiggers",
    "fleas",
    "mosquitos",
    "no_bites",
    "spiders",
    "ticks",
]

CHANNEL_MEANS = np.array([170.88408, 134.76701, 118.84133], dtype=np.float32)
BASE_DIR = pathlib.Path(__file__).resolve().parent
MODEL_PATH = get_secret("MODEL_PATH", str(BASE_DIR / "models" / "bug_bite_8class_stacked_model.keras"))
SWIN_MODEL_PATH = get_secret("SWIN_MODEL_PATH", str(BASE_DIR / "models" / "swin_v5_skintone_best.pth"))


logger = logging.getLogger("resq_app")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# ---------------------------------------------------------
# Lazy Resource Loaders (Cloud-RAM Safe)
# ---------------------------------------------------------
@st.cache_resource
def load_db() -> BiteDBManager:
    return BiteDBManager()


@st.cache_resource
def load_densenet169_specialist() -> Optional[DenseNet169Specialist]:
    """Extracts ONLY DenseNet169 from the Keras stacked ensemble (drops MobileNetV2/VGG16/InceptionV3)."""
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        return DenseNet169Specialist(keras_model_path=MODEL_PATH)
    except Exception as exc:
        logger.warning(f"Unable to extract DenseNet169 specialist: {exc}")
        return None


@st.cache_resource
def load_optional_swin_model():
    """Loads Swin-B Transformer model when checkpoint is present on disk."""
    if not os.path.exists(SWIN_MODEL_PATH):
        return None
    try:
        from swin_classifier import SwinClassifier
        return SwinClassifier(model_path=SWIN_MODEL_PATH)
    except Exception as exc:
        logger.warning(f"Unable to load Swin-B classifier: {exc}")
        return None


db = load_db()


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Preprocesses input image with 224x224 resize and channel-mean subtraction."""
    img = image.convert("RGB").resize((224, 224))
    img_arr = (np.array(img, dtype=np.float32) - CHANNEL_MEANS) / 255.0
    return np.expand_dims(img_arr, axis=0)


# ---------------------------------------------------------
# Clinical Prior & Conflict Helpers (Retained for API/Fusion Utility)
# ---------------------------------------------------------
def get_clinical_weights(location: str, timing: str, symptoms: list):
    is_loc = location != "Select / Not specified"
    is_time = timing != "Select / Not specified"
    is_sym = len(symptoms) > 0 and ("None / Unsure" not in symptoms)
    if not (is_loc or is_time or is_sym):
        return False, np.ones(len(CLASSES), dtype=np.float32)

    weights = {c: 1.0 for c in CLASSES}
    if location == "Ankles / Feet / Lower Legs":
        weights["fleas"] *= 2.2
        weights["chiggers"] *= 1.6
        weights["ants"] *= 1.4
    elif location == "Waistband / Groin / Skin Folds":
        weights["chiggers"] *= 2.5
        weights["ticks"] *= 1.5
    elif location == "Neck / Face / Arms (Exposed while sleeping)":
        weights["bed_bugs"] *= 2.5
        weights["mosquitos"] *= 1.3
    elif location == "Scalp / Behind Ears / Armpits":
        weights["ticks"] *= 2.5
        weights["spiders"] *= 1.2

    if timing == "Immediate / within minutes (Instant burning or sharp pain)":
        weights["ants"] *= 2.2
        weights["mosquitos"] *= 1.8
        weights["spiders"] *= 1.5
        weights["bed_bugs"] *= 0.2
    elif timing == "Woke up with bites / Noticed in the morning":
        weights["bed_bugs"] *= 2.5
        weights["fleas"] *= 1.2
    elif timing == "Delayed reaction over 1–3 days (Gradual itching)":
        weights["ticks"] *= 2.0
        weights["chiggers"] *= 2.0
        weights["fleas"] *= 1.3

    if "Linear track / 'Breakfast-Lunch-Dinner' clustered line" in symptoms:
        weights["bed_bugs"] *= 3.0
        weights["fleas"] *= 1.5
        weights["spiders"] *= 0.2
    if "Intense itching with small red papules" in symptoms:
        weights["fleas"] *= 1.8
        weights["chiggers"] *= 1.8
        weights["mosquitos"] *= 1.4
    if "Expanding bullseye / target ring rash" in symptoms:
        weights["ticks"] *= 4.0
        weights["spiders"] *= 0.3
    if "Pustule or white fluid-filled blister" in symptoms:
        weights["ants"] *= 2.5
    if "Two distinct fang marks / Central necrosis" in symptoms:
        weights["spiders"] *= 3.5
        weights["bed_bugs"] *= 0.2
        weights["fleas"] *= 0.2
    if "No itching / completely painless" in symptoms:
        weights["no_bites"] *= 2.0
        weights["ticks"] *= 1.5

    prior_vec = np.array([weights[c] for c in CLASSES], dtype=np.float32)
    return True, (prior_vec / np.sum(prior_vec))


def resolve_multimodal_conflict(cnn_probs, prior_probs, confidence_threshold=0.50, similarity_threshold=0.35):
    top_cnn_idx = int(np.argmax(cnn_probs))
    top_cnn_conf = float(cnn_probs[top_cnn_idx])
    top_prior_idx = int(np.argmax(prior_probs))
    cosine_sim = float(
        np.dot(cnn_probs, prior_probs)
        / (np.linalg.norm(cnn_probs) * np.linalg.norm(prior_probs) + 1e-7)
    )
    if top_cnn_conf >= confidence_threshold and top_cnn_idx != top_prior_idx:
        return True, cnn_probs, "Conflict Detected: Strong visual features contradict clinical prior. Reverted to pure vision."
    if cosine_sim < similarity_threshold:
        return True, cnn_probs, f"Conflict Detected: Text prior strongly disagrees with visual evidence (Cosine Sim: {cosine_sim:.2f})."
    fused = cnn_probs * prior_probs
    return False, (fused / np.sum(fused)), "Multimodal Fusion: Vision features and clinical context aligned."


def get_clinical_guidance(predicted_class: str, confidence: float, symptoms: list = None) -> dict:
    """Computes clinical risk level, first-aid action plan, and emergency red flags."""
    symptoms = symptoms or []
    if predicted_class == "spiders":
        risk_level = "HIGH / URGENT" if confidence >= 60.0 else "MODERATE"
        risk_type = "error" if confidence >= 60.0 else "warning"
        rationale = "Suspected spider bite requiring close observation for necrosis, ulceration, or systemic symptoms."
        first_aid = [
            "Wash the bite area thoroughly with mild soap and clean water.",
            "Apply a cool compress wrapped in cloth (15 min on / 15 min off).",
            "Keep the limb elevated and avoid cutting, suction, or tight tourniquets.",
        ]
        red_flags = [
            "Rapidly expanding dark, purple, or sunken center (tissue necrosis).",
            "Severe muscle cramps, abdominal rigidity, dizziness, or breathing distress.",
        ]
    elif predicted_class == "ticks":
        risk_level = "HIGH / URGENT" if confidence >= 60.0 else "MODERATE"
        risk_type = "error" if confidence >= 60.0 else "warning"
        rationale = "Suspected tick bite carrying potential risk of vector-borne infection."
        first_aid = [
            "Inspect hairlines, ears, skin folds, and waistband for any attached tick.",
            "Remove embedded ticks gently using fine-tipped tweezers upward without twisting.",
            "Clean the area thoroughly with antiseptic or soap and water.",
        ]
        red_flags = [
            "Expanding circular bullseye rash (>5 cm diameter).",
            "Fever, chills, severe headache, neck stiffness, or joint pain within weeks.",
        ]
    elif predicted_class == "ants":
        risk_level = "LOW to MODERATE"
        risk_type = "warning"
        rationale = "Stinging ant envenomation with potential localized pustules or allergic reaction."
        first_aid = [
            "Wash gently with soap and cool water; do not pop blisters or pustules.",
            "Apply cold compress and soothing hydrocortisone or calamine lotion.",
        ]
        red_flags = [
            "Facial or lip swelling, wheezing, dizziness, or difficulty swallowing.",
        ]
    elif predicted_class in ["bed_bugs", "fleas", "chiggers", "mosquitos"]:
        risk_level = "LOW (Symptomatic)"
        risk_type = "info"
        rationale = "Common superficial insect bite usually managed with supportive skin care."
        first_aid = [
            "Wash with mild soap and lukewarm water.",
            "Apply a cool compress and anti-itch lotion; avoid scratching.",
        ]
        red_flags = [
            "Spreading warmth, pus, worsening pain beyond 48 hours, or fever.",
        ]
    else:
        risk_level = "MINIMAL / BENIGN"
        risk_type = "success"
        rationale = "No clear evidence of a hazardous arthropod bite detected."
        first_aid = [
            "Maintain routine gentle skin hygiene and observe for 24–48 hours.",
        ]
        red_flags = [
            "Seek medical advice if unexpected swelling, pain, or spreading rash appears.",
        ]

    return {
        "risk_level": risk_level,
        "risk_type": risk_type,
        "rationale": rationale,
        "first_aid": first_aid,
        "red_flags": red_flags,
    }


# ---------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------
def _init_session_state() -> None:
    defaults = {
        "mic_active": False,
        "has_active_diagnosis": False,
        "qa_completed": False,
        "vlm_questions": [],
        "vlm_q_index": 0,
        "vlm_qa_history": [],
        "interactive_answers": {},
        "processed_audio_hashes": {},
        "question_audio_cache": {},
        "final_audio_cache": {},
        "rationale_cache": {},
        "last_active_file_id": None,
        "gate_image_hash": None,
        "show_nearby_care": False,
        "specialist_router_debug": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()


# ---------------------------------------------------------
# UI Layout & Sidebar
# ---------------------------------------------------------
st.title("🦟 ResQ_Ai · Tamil Voice & Dynamic VLM Bite Triage")
st.caption("3-Model Class-Specialist Router (Swin + DINOv2 + DenseNet169) • Dynamic VLM Tamil Q&A • Nearby medical care guidance")

with st.sidebar:
    st.header("👤 Session Settings")
    user_id_val = st.text_input("Patient ID:", value="PATIENT_001")

    st.markdown("---")
    st.header("🧠 3-Model Specialist Router")
    vision_options = [
        "3-Model Class-Specialist Router (Swin + DINOv2 + DenseNet169)",
        "Phase 2 DINOv2 (TTA Only)",
    ]
    if os.path.exists(SWIN_MODEL_PATH):
        vision_options.append("PyTorch Swin-B Transformer (Only)")
    if os.path.exists(MODEL_PATH):
        vision_options.append("Keras DenseNet169 Specialist (Only)")

    vision_mode = st.selectbox(
        "Active Vision Pipeline:",
        vision_options,
        index=0,
        help=(
            "Routes `ants` via DINOv2 ViT, `chiggers` via DenseNet169, other 6 classes via "
            "Swin-B, and falls back to DINOv2 + DenseNet169 soft average when Swin confidence < threshold."
        ),
    )
    swin_conf_threshold = st.slider(
        "Swin Low-Confidence Fallback Threshold:",
        min_value=0.30,
        max_value=0.75,
        value=float(SWIN_CONF_THRESHOLD),
        step=0.05,
        help="When Swin-B predicts a generalist class below this confidence, fall back to soft average of DINOv2 + DenseNet169.",
    )
    st.caption(f"🎯 **Generalist (6 classes):** `{os.path.basename(SWIN_MODEL_PATH)}` ({'Ready' if os.path.exists(SWIN_MODEL_PATH) else 'Missing'})")
    st.caption(f"🐜 **Ants Specialist:** `{DINO_MODEL_PATH.name}` (`{DINO_DEVICE}`)")
    st.caption(f"🌾 **Chiggers Specialist:** `DenseNet169` ({'Ready' if os.path.exists(MODEL_PATH) else 'Missing'})")

    st.markdown("---")
    st.header("🏥 Nearby Care Radius")
    nearby_radius_km = st.select_slider(
        "Strict Search Radius (km):",
        options=[2, 5, 10],
        value=5,
        help="Only hospitals/clinics inside this distance from your current location are shown.",
    )

    st.markdown("---")
    hf_configured = bool(get_secret("HF_TOKEN", "")) and "your_huggingface" not in get_secret("HF_TOKEN", "").lower()
    st.caption(f"🗣️ **Tamil TTS (Kokoro-82M):** {'Ready' if is_tts_available() else 'Unavailable'}")
    st.caption(f"🎙️ **Voice STT (Whisper):** {'Ready' if is_whisper_available() else 'Unavailable'}")
    st.caption(f"🧠 **VLM Dynamic Q&A:** {'Configured' if hf_configured else 'Needs HF_TOKEN Secret'}")
    if db.is_connected:
        st.success("🟢 MongoDB Atlas Connected")
    else:
        st.info("⚪ Database Logging Optional (Offline)")


# ---------------------------------------------------------
# 1. Image Input (Mic Strictly Disabled Here)
# ---------------------------------------------------------
st.subheader("1. Capture or Upload Bite Image")
tab_upload, tab_camera = st.tabs(["📁 Upload Image", "📷 Live Camera"])

with tab_upload:
    uploaded_file = st.file_uploader(
        "Upload lesion image (JPG, JPEG, PNG):",
        type=["jpg", "jpeg", "png"],
        help="All inference runs on the server with zero mobile model downloads.",
    )
    if uploaded_file is not None:
        st.image(Image.open(uploaded_file), caption="Uploaded Image Preview", use_container_width=True)

with tab_camera:
    camera_file = st.camera_input(
        "Capture bite lesion photo:",
        help="Position the lesion clearly in frame and take a photo.",
    )
    if camera_file is not None:
        st.caption("✅ Live camera photo captured.")

def _get_file_digest(file_obj) -> Optional[str]:
    """Computes a stable SHA-256 digest for uploaded/captured image files."""
    if file_obj is None:
        return None
    try:
        pos = file_obj.tell() if hasattr(file_obj, "tell") else None
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        raw = file_obj.read()
        if hasattr(file_obj, "seek"):
            file_obj.seek(pos if pos is not None else 0)
        if raw:
            return hashlib.sha256(raw).hexdigest()
    except Exception:
        pass
    return f"{getattr(file_obj, 'name', '')}:{getattr(file_obj, 'size', '')}"


current_active_id = (
    _get_file_digest(camera_file),
    _get_file_digest(uploaded_file),
)
if current_active_id != st.session_state.get("last_active_file_id"):
    st.session_state["last_active_file_id"] = current_active_id
    st.session_state["gate_image_hash"] = current_active_id
    st.session_state["has_active_diagnosis"] = False
    st.session_state["qa_completed"] = False
    st.session_state["mic_active"] = False
    st.session_state["vlm_questions"] = []
    st.session_state["vlm_q_index"] = 0
    st.session_state["vlm_qa_history"] = []
    st.session_state["interactive_answers"] = {}
    st.session_state["rationale_cache"] = {}
    st.session_state["final_audio_cache"] = {}
    st.session_state["show_nearby_care"] = False
    st.session_state["specialist_router_debug"] = {}
    st.session_state.pop("diagnosis_state", None)

scan_button = st.button("🚀 Analyze Lesion & Run Dynamic Triage", type="primary", use_container_width=True)

if scan_button:
    # Keep microphone strictly disabled during scanning
    st.session_state["mic_active"] = False
    st.session_state["show_nearby_care"] = False

    active_image = camera_file if camera_file is not None else uploaded_file
    input_source_label = "Live Camera Capture" if camera_file is not None else "Uploaded File"

    if active_image is None:
        st.error("⚠️ Please upload an image or capture a photo before running analysis.")
    else:
        with st.spinner("Running 3-model specialist vision pipeline (Swin + DINOv2 + DenseNet169)..."):
            image_obj = Image.open(active_image).convert("RGB")
            router_debug: Dict[str, Any] = {}

            if "Class-Specialist Router" in vision_mode:
                swin_m = load_optional_swin_model()
                dense_m = load_densenet169_specialist()
                router_out = predict_with_specialist_router(
                    image=image_obj,
                    swin_classifier=swin_m,
                    densenet_classifier=dense_m,
                    dino_predict_fn=lambda img: predict_with_tta(img, top_k=3),
                    swin_conf_threshold=swin_conf_threshold,
                )
                active_vision_probs = router_out["active_probs"]
                tta_result = router_out.get("dino_tta_result")
                dino_probs = router_out["branch_vectors"]["P_dino"]
                routing_branch = router_out["routing_branch"]
                vision_label = f"3-Model Specialist Router [{routing_branch}]"
                dino_payload = {
                    "top_predictions": router_out["top_predictions"],
                    "all_probabilities": router_out["all_probabilities_pct"],
                    "prior_probabilities": router_out["prior_probabilities"],
                    "routing_branch": routing_branch,
                }
                router_debug = {
                    "routing_branch": routing_branch,
                    "routing_reason": router_out["routing_reason"],
                    "swin_conf_threshold": float(swin_conf_threshold),
                    "model_predictions": {
                        name: {
                            "top_class": info["top_class"],
                            "confidence": info["confidence"],
                        }
                        for name, info in router_out["model_predictions"].items()
                    },
                    "pre_vlm_probs": router_out["prior_probabilities"],
                    "post_vlm_probs": None,
                }
            else:
                tta_result = predict_with_tta(image_obj, top_k=3)
                all_probs_pct = tta_result["all_probabilities"]
                dino_probs = np.array(
                    [all_probs_pct.get(c, 0.0) / 100.0 for c in CLASSES],
                    dtype=np.float32,
                )
                if float(np.sum(dino_probs)) > 0:
                    dino_probs = dino_probs / float(np.sum(dino_probs))

                active_vision_probs = dino_probs
                vision_label = "Phase 2 DINOv2 (TTA)"
                routing_branch = "DINO-only"

                if "Swin-B" in vision_mode:
                    swin_m = load_optional_swin_model()
                    if swin_m is not None:
                        active_vision_probs = swin_m.predict_proba(image_obj)
                        vision_label = "PyTorch Swin-B Transformer"
                        routing_branch = "Swin-only"
                elif "DenseNet169" in vision_mode:
                    dense_m = load_densenet169_specialist()
                    if dense_m is not None:
                        active_vision_probs = dense_m.predict_proba(image_obj)
                        vision_label = "Keras DenseNet169 Specialist"
                        routing_branch = "DenseNet-only"

                ranked = np.argsort(active_vision_probs)[::-1]
                prior_map = {CLASSES[i]: float(active_vision_probs[i]) for i in range(len(CLASSES))}
                dino_payload = {
                    "top_predictions": [
                        {"class": CLASSES[i], "confidence": round(float(active_vision_probs[i] * 100), 2)}
                        for i in ranked[:3]
                    ],
                    "all_probabilities": {
                        CLASSES[i]: round(float(active_vision_probs[i] * 100), 2) for i in range(len(CLASSES))
                    },
                    "prior_probabilities": prior_map,
                    "routing_branch": routing_branch,
                }
                router_debug = {
                    "routing_branch": routing_branch,
                    "routing_reason": f"Manual single-model override ({vision_label}).",
                    "swin_conf_threshold": float(swin_conf_threshold),
                    "model_predictions": {
                        vision_label: {
                            "top_class": CLASSES[int(ranked[0])],
                            "confidence": round(float(active_vision_probs[int(ranked[0])] * 100), 2),
                        }
                    },
                    "pre_vlm_probs": prior_map,
                    "post_vlm_probs": None,
                }

            st.session_state["specialist_router_debug"] = router_debug
            logger.info(
                "Pre-VLM Router State stored: branch=%s, top1=%s",
                router_debug.get("routing_branch"),
                dino_payload["top_predictions"][0] if dino_payload["top_predictions"] else None,
            )

            clarification_info = select_clarification_questions(
                image=image_obj,
                dino_result=dino_payload,
                asked_questions=[],
                max_questions=1,
            )

            questions = clarification_info.get("questions", [])
            question_registry = {q["id"]: q for q in questions}

            st.session_state["interactive_answers"] = {}
            st.session_state["vlm_qa_history"] = []
            st.session_state["vlm_questions"] = questions
            st.session_state["vlm_q_index"] = 0
            st.session_state["question_audio_cache"] = {}
            st.session_state["final_audio_cache"] = {}
            st.session_state["rationale_cache"] = {}

            # Strict Invariant: ALWAYS halt and query user (even at 90%+ confidence). Zero bypass.
            st.session_state["qa_completed"] = False
            st.session_state["mic_active"] = bool(questions)
            st.session_state["gate_image_hash"] = current_active_id
            st.session_state["has_active_diagnosis"] = True

            st.session_state["diagnosis_state"] = {
                "image_hash": current_active_id,
                "image_obj": image_obj,
                "base_probs": active_vision_probs,
                "current_probs": active_vision_probs.copy(),
                "dino_probs": dino_probs,
                "vision_label": vision_label,
                "routing_branch": router_debug.get("routing_branch"),
                "router_debug": router_debug,
                "input_source_label": input_source_label,
                "tta_result": tta_result,
                "clarification_info": clarification_info,
                "question_registry": question_registry,
                "doc_id": None,
            }


# ---------------------------------------------------------
# 2. Voice-Triggered Dynamic VLM Q&A Loop OR Spoken Final Result
# ---------------------------------------------------------
def _record_answer_and_advance(
    diag: Dict[str, Any],
    active_q: Dict[str, Any],
    raw_transcript: str,
) -> None:
    """Submits transcribed voice (or quick choice) back to VLM and advances/finalizes Q&A."""
    # Disable mic immediately once answer is captured
    st.session_state["mic_active"] = False

    q_id = active_q["id"]
    current_probs = diag["current_probs"]
    qa_history = st.session_state["vlm_qa_history"]

    submission = submit_voice_answer_to_vlm(
        image=diag["image_obj"],
        current_probs=current_probs,
        question_obj=active_q,
        raw_transcript=raw_transcript,
        qa_history=qa_history,
        initial_dino_probs=diag["base_probs"],
    )

    diag["current_probs"] = submission["updated_probs"]
    post_probs_map = {CLASSES[i]: float(submission["updated_probs"][i]) for i in range(len(CLASSES))}
    if isinstance(diag.get("router_debug"), dict):
        diag["router_debug"]["post_vlm_probs"] = post_probs_map
    if isinstance(st.session_state.get("specialist_router_debug"), dict):
        st.session_state["specialist_router_debug"]["post_vlm_probs"] = post_probs_map
    logger.info(
        "Post-VLM Posterior updated (branch=%s): top1=%s (%.2f%%)",
        diag.get("routing_branch"),
        CLASSES[int(np.argmax(submission["updated_probs"]))],
        float(np.max(submission["updated_probs"]) * 100.0),
    )
    st.session_state["interactive_answers"][q_id] = {
        k: v for k, v in submission.items() if k != "updated_probs"
    }
    qa_history.append({
        "question_id": q_id,
        "question_text": active_q.get("question_text"),
        "question_text_ta": active_q.get("question_text_ta"),
        "raw_transcript": raw_transcript,
        "core_answer": submission["core_answer"],
        "mapped_option": submission["mapped_option"],
    })

    next_idx = st.session_state["vlm_q_index"] + 1
    questions_list = st.session_state["vlm_questions"]

    if next_idx < len(questions_list):
        st.session_state["vlm_q_index"] = next_idx
        st.session_state["mic_active"] = True
        return

    # Single targeted discriminator Q&A answer captured & fused -> unlock final verified diagnosis
    st.session_state["qa_completed"] = True
    st.session_state["mic_active"] = False


if st.session_state.get("has_active_diagnosis") and "diagnosis_state" in st.session_state:
    diag = st.session_state["diagnosis_state"]
    clarification_info = diag["clarification_info"]

    st.markdown("---")

    # --- CASE A: Mandatory Clinical Verification Gate (Zero Early Predictions / Scores) ---
    questions_list = st.session_state.get("vlm_questions", [])
    q_idx = st.session_state.get("vlm_q_index", 0)

    # Strict Invariant: under no circumstances may any final verdict appear before answer fusion completes
    if not st.session_state.get("interactive_answers"):
        st.session_state["qa_completed"] = False

    if not st.session_state.get("qa_completed", False) or not st.session_state.get("interactive_answers"):
        if q_idx < len(questions_list):
            active_q = questions_list[q_idx]
            q_id = active_q["id"]
            q_en = active_q.get("question_text", "")
            q_ta = active_q.get("question_text_ta") or q_en

            st.session_state["mic_active"] = True

            with st.container(border=True):
                st.info(
                    "🛡️ **Clinical Verification Required** — Visual scan complete. "
                    "Please answer the question below before your verified diagnosis is revealed."
                )
                st.subheader("🗣️ Clinical Verification Question")
                st.markdown(f"#### 🇮🇳 {q_ta}")
                if q_ta != q_en:
                    st.caption(f"English: {q_en}")

                # Synthesize & autoplay Tamil audio via Kokoro-82M-Tamil
                q_audio_cache = st.session_state["question_audio_cache"]
                if q_id not in q_audio_cache:
                    q_audio_cache[q_id] = generate_tamil_audio_bytes(q_ta)
                q_audio_bytes = q_audio_cache[q_id]

                if q_audio_bytes:
                    st.caption("🔊 Playing Tamil discriminator question — microphone activates automatically once finished:")
                    render_tamil_audio_player(
                        q_audio_bytes,
                        autoplay=True,
                        file_name=f"resq_question_{q_idx + 1}_{q_id}.wav",
                        key=f"dl_vlm_q_{q_idx}_{q_id}",
                        trigger_mic_on_end=True,
                    )
                else:
                    st.info("ℹ️ Spoken reply ready via microphone below.")

                # Conditional Microphone: Active ONLY right here during dynamic question capture
                if st.session_state.get("mic_active", False):
                    mic_recording = st.audio_input(
                        "🎙️ Speak your answer (Tamil or English — Yes/No or describe your symptoms):",
                        key=f"vlm_voice_mic_{q_id}_{q_idx}",
                    )
                    if mic_recording is not None:
                        audio_bytes = mic_recording.getvalue()
                        audio_hash = hashlib.sha256(audio_bytes).hexdigest()
                        if st.session_state["processed_audio_hashes"].get(q_id) != audio_hash:
                            st.session_state["processed_audio_hashes"][q_id] = audio_hash
                            with st.spinner("Transcribing spoken reply and updating Bayesian posterior via VLM..."):
                                transcript = transcribe_patient_audio(audio_bytes)
                            _record_answer_and_advance(diag, active_q, transcript)
                            st.rerun()

                # Quick-tap & text fallback (keeps gate strictly enforced without dead-ends)
                st.caption("Or tap / type a reply if your device does not have a microphone:")
                opt_cols = st.columns(len(active_q.get("options", ["Yes", "No", "Not sure"])))
                for col, opt in zip(opt_cols, active_q.get("options", ["Yes", "No", "Not sure"])):
                    with col:
                        if st.button(opt, key=f"tap_{q_id}_{opt}", use_container_width=True):
                            _record_answer_and_advance(diag, active_q, opt)
                            st.rerun()

                fb_col1, fb_col2 = st.columns([4, 1], vertical_alignment="bottom")
                with fb_col1:
                    typed_reply = st.text_input(
                        "Text Fallback Reply (Tamil or English):",
                        placeholder="e.g., Describe symptoms, location, timing, or Yes / No",
                        key=f"text_fb_{q_id}_{q_idx}",
                    )
                with fb_col2:
                    if st.button("Submit Reply", key=f"submit_fb_{q_id}_{q_idx}", use_container_width=True):
                        if typed_reply.strip():
                            _record_answer_and_advance(diag, active_q, typed_reply.strip())
                            st.rerun()
        else:
            st.session_state["mic_active"] = False
            st.error(
                "🚫 **Final Diagnosis Withheld — Verification Required:**\n\n"
                "Please complete the clinical verification question before viewing your verified diagnosis."
            )
            if st.button("🔄 Load Verification Question", key="retry_vlm_gate_btn", type="primary"):
                base_p = diag["base_probs"]
                ranked_b = np.argsort(base_p)[::-1]
                retry_payload = {
                    "top_predictions": [
                        {"class": CLASSES[i], "confidence": round(float(base_p[i] * 100), 2)}
                        for i in ranked_b[:3]
                    ],
                    "all_probabilities": {
                        CLASSES[i]: round(float(base_p[i] * 100), 2) for i in range(len(CLASSES))
                    },
                }
                retry_info = select_clarification_questions(
                    image=diag["image_obj"],
                    dino_result=retry_payload,
                    asked_questions=[],
                    max_questions=1,
                )
                diag["clarification_info"] = retry_info
                retry_qs = retry_info.get("questions", [])
                st.session_state["vlm_questions"] = retry_qs
                st.session_state["vlm_q_index"] = 0
                diag["question_registry"] = {q["id"]: q for q in retry_qs}
                if retry_qs:
                    st.session_state["mic_active"] = True
                st.rerun()

    # --- CASE B: Final Diagnosis Ready (Mic Disabled + Tamil Spoken Summary + Nearby Button) ---
    else:
        st.session_state["mic_active"] = False
        final_probs = diag["current_probs"]
        base_probs = diag["base_probs"]
        answered = st.session_state.get("interactive_answers", {})

        top_idx = int(np.argmax(final_probs))
        top_class = CLASSES[top_idx]
        top_conf = float(final_probs[top_idx] * 100.0)
        base_top_idx = int(np.argmax(base_probs))
        base_top_class = CLASSES[base_top_idx]
        base_top_conf = float(base_probs[base_top_idx] * 100.0)

        ranked_final = np.argsort(final_probs)[::-1]
        top2_conf = float(final_probs[ranked_final[1]] * 100.0) if len(ranked_final) > 1 else 0.0
        margin_pct = top_conf - top2_conf

        current_payload = {
            "top_predictions": [
                {"class": CLASSES[i], "confidence": round(float(final_probs[i] * 100), 2)}
                for i in ranked_final[:3]
            ],
            "all_probabilities": {
                CLASSES[i]: round(float(final_probs[i] * 100), 2) for i in range(len(CLASSES))
            },
        }
        current_entropy = compute_prediction_entropy(current_payload["all_probabilities"])

        st.subheader("📊 Final Diagnostic Verdict")
        st.success(
            f"**Predicted Class:** `{top_class.upper()}` | **Confidence:** {top_conf:.2f}% | "
            f"**Model:** `{diag['vision_label']}` | **Source:** {diag['input_source_label']}"
        )
        if answered:
            if base_top_class != top_class:
                st.info(
                    f"🔄 **Bayesian Probability Flip Applied:** Routed vision prior `{base_top_class.upper()}` "
                    f"({base_top_conf:.1f}%) flipped to **`{top_class.upper()}` ({top_conf:.1f}%)** after voice Q&A."
                )
            else:
                st.info(
                    f"🧬 **Bayesian Posterior Updated:** `{top_class.upper()}` adjusted from "
                    f"{base_top_conf:.1f}% → **{top_conf:.1f}%** after {len(answered)} verification answer(s)."
                )

        # Log final prediction once
        if diag.get("doc_id") is None and db.is_connected:
            diag["doc_id"] = db.log_prediction(
                user_id=user_id_val,
                predicted_class=top_class,
                confidence=top_conf,
                location="VLM Dynamic Voice Triage",
                symptoms=[h["core_answer"] for h in st.session_state.get("vlm_qa_history", [])],
                timing="Dynamic Q&A",
                raw_probs={CLASSES[i]: float(final_probs[i]) for i in range(len(CLASSES))},
            )

        cache_key = tuple((k, str(v.get("core_answer", v))) for k, v in sorted(answered.items()))
        if cache_key not in st.session_state["rationale_cache"]:
            st.session_state["rationale_cache"][cache_key] = generate_clinical_rationale(
                image=diag["image_obj"],
                dino_result=current_payload,
                user_answers=answered or None,
            )
        vlm_rationale = st.session_state["rationale_cache"][cache_key]
        triage_info = vlm_rationale.get("red_flag_triage", {})
        urgency = triage_info.get("urgency", "Low")

        # Speak Final Diagnosis in Tamil via Kokoro-82M-Tamil
        tamil_final_script = build_tamil_diagnosis_announcement(
            predicted_class=top_class,
            confidence=top_conf,
            urgency=urgency,
        )
        final_audio_cache = st.session_state["final_audio_cache"]
        if cache_key not in final_audio_cache:
            final_audio_cache[cache_key] = generate_tamil_audio_bytes(tamil_final_script)
        final_audio_bytes = final_audio_cache[cache_key]

        with st.container(border=True):
            st.subheader("🔊 Spoken Tamil Diagnosis Summary")
            st.markdown(f"**தமிழ் சுருக்கம்:** {tamil_final_script}")
            if final_audio_bytes:
                diag_dl_hash = hashlib.md5(tamil_final_script.encode("utf-8")).hexdigest()[:8]
                render_tamil_audio_player(
                    final_audio_bytes,
                    autoplay=True,
                    file_name="resq_diagnosis_ta.wav",
                    key=f"dl_final_diag_{diag_dl_hash}_{len(answered)}",
                    trigger_mic_on_end=False,
                )

        # Nearby Location Action Button (Zero Google Maps Mentions)
        st.markdown("---")
        st.subheader("🏥 Seek Nearby Medical Care")
        st.caption(
            f"Click the button below to use your current location and direct you to a nearby hospital "
            f"strictly within a {nearby_radius_km} km radius."
        )
        if st.button(
            f"🏥 Direct Me to Nearest Hospital (Within {nearby_radius_km} km)",
            key="nearby_hospital_btn",
            type="primary",
            use_container_width=True,
        ):
            st.session_state["show_nearby_care"] = True

        if st.session_state.get("show_nearby_care", False):
            components.html(
                build_nearby_hospital_widget_html(radius_km=nearby_radius_km, auto_trigger=True),
                height=340,
                scrolling=True,
            )

        # Voice Q&A History Recap (if dynamic questions were answered)
        if st.session_state.get("vlm_qa_history"):
            with st.expander("🗣️ Dynamic VLM Voice Q&A Transcript", expanded=False):
                for idx_h, item in enumerate(st.session_state["vlm_qa_history"], 1):
                    st.markdown(
                        f"**Q{idx_h}:** {item.get('question_text')}  \n"
                        f"*Spoken reply:* `{item.get('raw_transcript')}` → "
                        f"**Extracted answer:** `{item.get('core_answer')}` (`{item.get('mapped_option')}`)"
                    )

        # Entropy & Triage Metrics
        with st.container(border=True):
            st.subheader("📈 Confidence & Uncertainty Metrics")
            g1, g2, g3 = st.columns(3)
            with g1:
                st.metric("Normalized Entropy (H)", f"{current_entropy:.3f}")
            with g2:
                st.metric("Top-1 vs Top-2 Margin", f"{margin_pct:.1f}%")
            with g3:
                st.metric("Triage Urgency", urgency)

        # Clinical Rationale & Action Plan
        with st.container(border=True):
            st.subheader("🩺 Clinical Rationale & Red-Flag Triage")
            r_col1, r_col2 = st.columns(2, gap="medium")
            with r_col1:
                st.markdown("#### 🔍 Visual Findings")
                st.write(vlm_rationale.get("visual_findings", ""))
            with r_col2:
                st.markdown("#### 🧠 Differential Reasoning")
                st.write(vlm_rationale.get("differential_reasoning", ""))

            warning_signs = triage_info.get("warning_signs", [])
            if warning_signs:
                st.markdown("**Watch for Red-Flag Warning Signs:**")
                for w in warning_signs:
                    st.markdown(f"- {w}")

        guidance = get_clinical_guidance(top_class, top_conf)
        with st.expander("📋 Medical Action Plan & First-Aid Protocol", expanded=True):
            gc1, gc2 = st.columns(2, gap="medium")
            with gc1:
                st.markdown("#### 🩹 First-Aid & Immediate Actions")
                for item in guidance["first_aid"]:
                    st.markdown(f"- {item}")
            with gc2:
                st.markdown("#### 🚨 Emergency Red-Flag Warnings")
                for flag in guidance["red_flags"]:
                    st.markdown(f"- {flag}")

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.write("### Probability Breakdown")
            for idx in ranked_final:
                st.write(f"**{CLASSES[idx]:<12}** `{final_probs[idx] * 100:5.2f}%`")
                st.progress(float(final_probs[idx]))
        with res_col2:
            if diag.get("router_debug"):
                st.write("### 🔀 3-Model Specialist Router Debug")
                st.json(diag["router_debug"])
            elif diag.get("tta_result") is not None:
                st.write("### Top-3 DINOv2 (TTA) Output")
                st.json(diag["tta_result"])
