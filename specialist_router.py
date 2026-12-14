"""
specialist_router.py
====================
3-Model Class-Specialist Routing Architecture for ResQ_Ai:
- Swin Transformer (PyTorch/timm): Generalist across 6 classes
  (bed_bugs, fleas, mosquitos, no_bites, spiders, ticks).
- DINOv2 ViT (PyTorch + TTA): Specialist for `ants` (F1 = 0.8852).
- DenseNet169 (extracted standalone from the 4-model Keras stacked ensemble,
  dropping MobileNetV2, VGG16, and InceptionV3): Specialist for `chiggers`
  (F1 = 0.7576).
- Low-confidence fallback: when Swin is the active generalist and
  max(P_swin) < SWIN_CONF_THRESHOLD (default 0.50), computes the soft average
  across DINOv2 and DenseNet169 (0.5 * P_dino + 0.5 * P_dense).
"""

import gc
import logging
import os
import pathlib
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from config_utils import get_secret

logger = logging.getLogger("specialist_router")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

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

BASE_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_KERAS_PATH = str(BASE_DIR / "models" / "bug_bite_8class_stacked_model.keras")

SWIN_CONF_THRESHOLD: float = 0.50
IMG_SIZE: int = 224

# Exact dataset RGB channel means used when training DenseNet169 inside
# models/bug_bite_8class_stacked_model.keras
CHANNEL_MEANS = np.array([170.88408, 134.76701, 118.84133], dtype=np.float32)

ROUTING_BRANCH_LABELS = {
    "DINO-ants",
    "DenseNet-chiggers",
    "Swin-primary",
    "Low-Conf-SoftAvg",
}


def _normalize_probs(vec: Sequence[float]) -> np.ndarray:
    """Coerces an 8-class vector into non-negative float32 probabilities summing to 1.0."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.shape[0] != len(CLASSES):
        raise ValueError(f"Expected {len(CLASSES)} class probabilities, got shape {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.maximum(arr, 0.0)
    total = float(np.sum(arr))
    if total <= 0.0:
        return np.ones(len(CLASSES), dtype=np.float32) / float(len(CLASSES))
    return (arr / total).astype(np.float32)


def preprocess_densenet_input(
    image: Image.Image,
    preprocess_mode: str = "channel_means",
) -> np.ndarray:
    """
    Preprocesses a PIL image to (1, 224, 224, 3) float32 for the extracted DenseNet169 branch.

    The DenseNet169 sub-model inside `bug_bite_8class_stacked_model.keras` was trained with
    dataset channel-mean subtraction `(x - CHANNEL_MEANS) / 255.0`; pass
    `preprocess_mode="densenet_keras"` to invoke `tf.keras.applications.densenet.preprocess_input`
    when evaluating ImageNet-standardized checkpoints.
    """
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32)
    if preprocess_mode == "densenet_keras":
        import tensorflow as tf
        processed = tf.keras.applications.densenet.preprocess_input(arr.copy())
    else:
        processed = (arr - CHANNEL_MEANS) / 255.0
    return np.expand_dims(processed.astype(np.float32), axis=0)


def extract_densenet169_submodel(keras_model_path: Optional[str] = None):
    """
    Loads the saved 4-model Keras stacked ensemble, extracts ONLY the `DenseNet169`
    sub-model branch, and drops `MobileNetV2`, `VGG16`, and `InceptionV3` from memory.
    """
    import tensorflow as tf

    resolved_path = keras_model_path or get_secret("MODEL_PATH", DEFAULT_KERAS_PATH)
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"Keras ensemble checkpoint not found at: {resolved_path}")

    stacked_model = tf.keras.models.load_model(resolved_path, compile=False)
    try:
        dn_layer = stacked_model.get_layer("DenseNet169")
        densenet_model = tf.keras.Model(
            inputs=dn_layer.inputs,
            outputs=dn_layer.outputs,
            name="DenseNet169_Specialist",
        )
    finally:
        # Release the 3 unused CNN backbones (MobileNetV2, VGG16, InceptionV3)
        del stacked_model
        gc.collect()

    logger.info("Extracted standalone DenseNet169 specialist branch (dropped MobileNetV2, VGG16, InceptionV3).")
    return densenet_model


class DenseNet169Specialist:
    """Wrapper around the standalone DenseNet169 branch extracted from the Keras ensemble."""

    def __init__(
        self,
        keras_model_path: Optional[str] = None,
        preprocess_mode: str = "channel_means",
        model: Optional[Any] = None,
    ):
        self.keras_model_path = keras_model_path or get_secret("MODEL_PATH", DEFAULT_KERAS_PATH)
        self.preprocess_mode = preprocess_mode
        self.model = model if model is not None else extract_densenet169_submodel(self.keras_model_path)

    def predict_proba(self, image: Image.Image) -> np.ndarray:
        """Runs DenseNet169 forward pass and returns normalized (8,) float32 probabilities."""
        tensor = preprocess_densenet_input(image, preprocess_mode=self.preprocess_mode)
        raw_preds = self.model.predict(tensor, verbose=0)[0]
        return _normalize_probs(raw_preds)


def _summarize_model_prediction(probs: np.ndarray) -> Dict[str, Any]:
    """Formats top class, confidence %, and probability map for a single model."""
    norm = _normalize_probs(probs)
    top_idx = int(np.argmax(norm))
    return {
        "top_class": CLASSES[top_idx],
        "confidence": round(float(norm[top_idx]) * 100.0, 2),
        "confidence_ratio": float(norm[top_idx]),
        "probabilities": {CLASSES[i]: float(norm[i]) for i in range(len(CLASSES))},
    }


def route_specialist_probabilities(
    p_swin: Optional[Sequence[float]],
    p_dino: Sequence[float],
    p_dense: Optional[Sequence[float]],
    swin_conf_threshold: float = SWIN_CONF_THRESHOLD,
    fallback_mode: str = "two_model",
) -> Dict[str, Any]:
    """
    Executes the 3-model class-specialist routing decision tree:
    1. If `ants` is predicted by DINOv2 (or DINOv2 holds the strongest `ants` signal
       when the generalist predicts `ants`), route to `P_dino` (`DINO-ants`).
    2. If `chiggers` is predicted by DenseNet169 (or DenseNet169 holds the strongest
       `chiggers` signal when the generalist predicts `chiggers`), route to `P_dense`
       (`DenseNet-chiggers`).
       If both specialist flags fire, select the specialist with higher confidence.
    3. Otherwise default to Swin Transformer (`Swin-primary`) for the remaining 6 classes.
    4. If Swin is the active router and `max(P_swin) < swin_conf_threshold`, trigger
       low-confidence fallback (`Low-Conf-SoftAvg`) using the soft average across the
       other two models (`0.5 * P_dino + 0.5 * P_dense`, or 3-model average if requested).
    """
    dino_vec = _normalize_probs(p_dino)
    swin_vec = _normalize_probs(p_swin) if p_swin is not None else dino_vec
    dense_vec = _normalize_probs(p_dense) if p_dense is not None else dino_vec

    ants_idx = CLASSES.index("ants")
    chiggers_idx = CLASSES.index("chiggers")

    dino_top_idx = int(np.argmax(dino_vec))
    swin_top_idx = int(np.argmax(swin_vec))
    dense_top_idx = int(np.argmax(dense_vec))

    dino_top_class = CLASSES[dino_top_idx]
    swin_top_class = CLASSES[swin_top_idx]
    dense_top_class = CLASSES[dense_top_idx]
    swin_top_conf = float(swin_vec[swin_top_idx])

    dino_ants_signal = (dino_top_class == "ants") or (
        swin_top_class == "ants"
        and float(dino_vec[ants_idx]) >= max(float(swin_vec[ants_idx]), float(dense_vec[ants_idx]))
    )
    dense_chiggers_signal = (dense_top_class == "chiggers") or (
        swin_top_class == "chiggers"
        and float(dense_vec[chiggers_idx]) >= max(float(swin_vec[chiggers_idx]), float(dino_vec[chiggers_idx]))
    )

    if dino_ants_signal and dense_chiggers_signal:
        if float(dino_vec[ants_idx]) >= float(dense_vec[chiggers_idx]):
            routing_branch = "DINO-ants"
            active_probs = dino_vec
            routing_reason = (
                f"DINOv2 ants signal ({dino_vec[ants_idx] * 100:.1f}%) outperformed "
                f"DenseNet169 chiggers signal ({dense_vec[chiggers_idx] * 100:.1f}%)."
            )
        else:
            routing_branch = "DenseNet-chiggers"
            active_probs = dense_vec
            routing_reason = (
                f"DenseNet169 chiggers signal ({dense_vec[chiggers_idx] * 100:.1f}%) outperformed "
                f"DINOv2 ants signal ({dino_vec[ants_idx] * 100:.1f}%)."
            )
    elif dino_ants_signal:
        routing_branch = "DINO-ants"
        active_probs = dino_vec
        routing_reason = (
            f"Ants specialist DINOv2 ViT fired (P_dino[ants]={dino_vec[ants_idx] * 100:.1f}%)."
        )
    elif dense_chiggers_signal:
        routing_branch = "DenseNet-chiggers"
        active_probs = dense_vec
        routing_reason = (
            f"Chiggers specialist DenseNet169 fired (P_dense[chiggers]={dense_vec[chiggers_idx] * 100:.1f}%)."
        )
    elif swin_top_conf < float(swin_conf_threshold):
        routing_branch = "Low-Conf-SoftAvg"
        if fallback_mode == "three_model":
            active_probs = _normalize_probs((swin_vec + dino_vec + dense_vec) / 3.0)
            routing_reason = (
                f"Swin confidence ({swin_top_conf * 100:.1f}%) < {swin_conf_threshold * 100:.0f}% threshold; "
                "using 3-model soft average fallback."
            )
        else:
            active_probs = _normalize_probs(0.5 * dino_vec + 0.5 * dense_vec)
            routing_reason = (
                f"Swin confidence ({swin_top_conf * 100:.1f}%) < {swin_conf_threshold * 100:.0f}% threshold; "
                "using soft average across DINOv2 and DenseNet169 (0.5 * P_dino + 0.5 * P_dense)."
            )
    else:
        routing_branch = "Swin-primary"
        active_probs = swin_vec
        routing_reason = (
            f"Generalist Swin Transformer routed '{swin_top_class}' "
            f"(confidence {swin_top_conf * 100:.1f}% >= {swin_conf_threshold * 100:.0f}%)."
        )

    active_probs = _normalize_probs(active_probs)
    ranked = np.argsort(active_probs)[::-1]
    prior_probabilities = {CLASSES[i]: float(active_probs[i]) for i in range(len(CLASSES))}
    all_probabilities_pct = {
        CLASSES[i]: round(float(active_probs[i] * 100.0), 2) for i in range(len(CLASSES))
    }
    top_predictions = [
        {"class": CLASSES[int(i)], "confidence": round(float(active_probs[int(i)] * 100.0), 2)}
        for i in ranked[:3]
    ]

    model_predictions = {
        "Swin": _summarize_model_prediction(swin_vec),
        "DINOv2": _summarize_model_prediction(dino_vec),
        "DenseNet169": _summarize_model_prediction(dense_vec),
    }

    return {
        "active_probs": active_probs,
        "prior_probabilities": prior_probabilities,
        "all_probabilities_pct": all_probabilities_pct,
        "top_predictions": top_predictions,
        "routed_top1_class": CLASSES[int(ranked[0])],
        "routed_top1_conf": float(active_probs[int(ranked[0])]),
        "routing_branch": routing_branch,
        "routing_reason": routing_reason,
        "swin_conf_threshold": float(swin_conf_threshold),
        "model_predictions": model_predictions,
        "branch_vectors": {
            "P_swin": swin_vec,
            "P_dino": dino_vec,
            "P_dense": dense_vec,
        },
    }


def predict_with_specialist_router(
    image: Image.Image,
    swin_classifier: Optional[Any] = None,
    densenet_classifier: Optional[DenseNet169Specialist] = None,
    dino_predict_fn: Optional[Callable[[Image.Image], Any]] = None,
    swin_conf_threshold: float = SWIN_CONF_THRESHOLD,
    fallback_mode: str = "two_model",
) -> Dict[str, Any]:
    """
    Runs Swin Transformer, DINOv2 ViT (TTA), and standalone DenseNet169 on `image`,
    routes the active prior via `route_specialist_probabilities`, and logs per-model outputs.
    """
    if dino_predict_fn is None:
        from inference import predict_with_tta
        dino_predict_fn = predict_with_tta

    dino_raw = dino_predict_fn(image)
    if isinstance(dino_raw, dict):
        if "raw_probabilities" in dino_raw:
            p_dino = _normalize_probs(dino_raw["raw_probabilities"])
        else:
            all_p = dino_raw.get("all_probabilities", {})
            p_dino = _normalize_probs([all_p.get(c, 0.0) for c in CLASSES])
    else:
        p_dino = _normalize_probs(dino_raw)

    p_swin = swin_classifier.predict_proba(image) if swin_classifier is not None else None
    p_dense = densenet_classifier.predict_proba(image) if densenet_classifier is not None else None

    result = route_specialist_probabilities(
        p_swin=p_swin,
        p_dino=p_dino,
        p_dense=p_dense,
        swin_conf_threshold=swin_conf_threshold,
        fallback_mode=fallback_mode,
    )
    result["dino_tta_result"] = dino_raw if isinstance(dino_raw, dict) else None

    mp = result["model_predictions"]
    logger.info(
        "Specialist Router Branch=%s | RoutedTop1=%s (%.2f%%) | Swin=%s (%.2f%%) | "
        "DINOv2=%s (%.2f%%) | DenseNet169=%s (%.2f%%)",
        result["routing_branch"],
        result["routed_top1_class"],
        result["routed_top1_conf"] * 100.0,
        mp["Swin"]["top_class"],
        mp["Swin"]["confidence"],
        mp["DINOv2"]["top_class"],
        mp["DINOv2"]["confidence"],
        mp["DenseNet169"]["top_class"],
        mp["DenseNet169"]["confidence"],
    )
    return result
