"""
src.triage.image_question_engine
================================
Dynamic Uncertainty Evaluation & Bayesian Posterior Updater for ResQ_Ai.

All static hardcoded question banks have been removed; follow-up questions are
generated dynamically at runtime by the Vision-Language Model (VLM) via
`vlm_reasoner.py` when DINOv2 classifier confidence is low or ambiguous.
"""

import math
import logging
from typing import Dict, List, Optional, Any
import numpy as np

logger = logging.getLogger("VisualTriageQuestionEngine")

CLASSES = [
    "ants",
    "bed_bugs",
    "chiggers",
    "fleas",
    "mosquitos",
    "no_bites",
    "spiders",
    "ticks",
]
NUM_CLASSES = len(CLASSES)
EPSILON = 1e-12
LOG_NUM_CLASSES = math.log(NUM_CLASSES)


class VisualTriageQuestionEngine:
    """
    Uncertainty evaluator and Bayesian posterior probability updater for
    VLM-generated dynamic follow-up triage questions.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.80,
        margin_threshold: float = 0.25,
        entropy_threshold: float = 0.55,
        competing_threshold: float = 0.10,
    ):
        self.confidence_threshold = float(confidence_threshold)
        self.margin_threshold = float(margin_threshold)
        self.entropy_threshold = float(entropy_threshold)
        self.competing_threshold = float(competing_threshold)

    @staticmethod
    def calculate_normalized_entropy(probs: np.ndarray) -> float:
        """
        Calculates normalized Shannon entropy H(P) in range [0, 1].
        H(P) = - sum(p_i * ln(p_i)) / ln(K)
        """
        p = np.clip(np.asarray(probs, dtype=np.float32), EPSILON, 1.0)
        p = p / np.sum(p)
        raw_entropy = -float(np.sum(p * np.log(p)))
        norm_entropy = raw_entropy / LOG_NUM_CLASSES
        return float(np.clip(norm_entropy, 0.0, 1.0))

    def evaluate_uncertainty(self, vision_probs: np.ndarray) -> Dict[str, Any]:
        """Evaluates uncertainty metrics for an 8-class probability vector."""
        p = np.asarray(vision_probs, dtype=np.float32).flatten()
        if len(p) != NUM_CLASSES:
            raise ValueError(f"Expected {NUM_CLASSES} class probabilities, got {len(p)}")

        p = np.clip(p, EPSILON, 1.0)
        p = p / np.sum(p)

        sorted_indices = np.argsort(p)[::-1]
        top1_idx = int(sorted_indices[0])
        top2_idx = int(sorted_indices[1])

        top1_prob = float(p[top1_idx])
        top2_prob = float(p[top2_idx])
        margin = float(top1_prob - top2_prob)
        entropy = self.calculate_normalized_entropy(p)

        trigger_reasons: List[str] = []
        if top1_prob < self.confidence_threshold:
            trigger_reasons.append(
                f"Top-1 confidence ({top1_prob*100:.1f}%) < threshold ({self.confidence_threshold*100:.1f}%)"
            )
        if top2_prob >= self.competing_threshold:
            trigger_reasons.append(
                f"Competing candidate '{CLASSES[top2_idx]}' ({top2_prob*100:.1f}%) >= threshold ({self.competing_threshold*100:.1f}%)"
            )
        if margin < self.margin_threshold:
            trigger_reasons.append(
                f"Candidate margin between '{CLASSES[top1_idx]}' and '{CLASSES[top2_idx]}' ({margin*100:.1f}%) < threshold ({self.margin_threshold*100:.1f}%)"
            )
        if entropy > self.entropy_threshold:
            trigger_reasons.append(
                f"Normalized Shannon entropy ({entropy:.3f}) > threshold ({self.entropy_threshold:.3f})"
            )

        needs_clarification = len(trigger_reasons) > 0

        return {
            "top1_idx": top1_idx,
            "top1_class": CLASSES[top1_idx],
            "top1_prob": top1_prob,
            "top2_idx": top2_idx,
            "top2_class": CLASSES[top2_idx],
            "top2_prob": top2_prob,
            "margin": margin,
            "entropy": entropy,
            "needs_clarification": needs_clarification,
            "trigger_reasons": trigger_reasons,
        }

    def update_posterior(
        self,
        current_probs: np.ndarray,
        question_id: str,
        answer: str,
        question_obj: Optional[Dict[str, Any]] = None,
        custom_multipliers: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        """
        Executes a Bayesian posterior update using dynamic VLM
        `class_likelihood_multipliers` or VLM-interpreted `custom_multipliers`.
        """
        p = np.clip(np.asarray(current_probs, dtype=np.float32).flatten(), EPSILON, 1.0)
        p = p / np.sum(p)
        clean_ans = str(answer).strip()
        lower_ans = clean_ans.lower()

        if lower_ans in ["not sure", "unsure", "skip", "neutral", "unknown", ""]:
            return p

        likelihood = None

        if isinstance(custom_multipliers, dict):
            raw_vec = np.array(
                [float(custom_multipliers.get(c, 1.0)) for c in CLASSES],
                dtype=np.float32,
            )
            likelihood = np.clip(raw_vec, 1e-4, 100.0)
        elif question_obj and isinstance(question_obj.get("class_likelihood_multipliers"), dict):
            mult_map = question_obj["class_likelihood_multipliers"]
            chosen = None
            for opt_key, cls_weights in mult_map.items():
                if opt_key.strip().lower() == lower_ans:
                    chosen = cls_weights
                    break
            if chosen is None and lower_ans in ["yes", "y", "true", "positive"]:
                chosen = mult_map.get("Yes")
            elif chosen is None and lower_ans in ["no", "n", "false", "negative"]:
                chosen = mult_map.get("No")

            if isinstance(chosen, dict):
                raw_vec = np.array(
                    [float(chosen.get(c, 1.0)) for c in CLASSES],
                    dtype=np.float32,
                )
                likelihood = np.clip(raw_vec, 1e-4, 100.0)

        if likelihood is None:
            logger.warning(f"No dynamic likelihood mapping for '{question_id}' with answer '{answer}'.")
            return p

        unnormalized = p * likelihood
        evidence = float(np.sum(unnormalized))
        if evidence < EPSILON:
            return p
        return np.asarray(unnormalized / evidence, dtype=np.float32)

    def process_answered_questions(
        self,
        initial_probs: np.ndarray,
        answers: Dict[str, Any],
        question_registry: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> np.ndarray:
        """Sequentially updates probabilities across VLM-answered dynamic questions."""
        probs = np.asarray(initial_probs, dtype=np.float32).copy()
        reg = question_registry or {}
        for q_id, ans_val in answers.items():
            if isinstance(ans_val, dict):
                ans_text = str(ans_val.get("mapped_option") or ans_val.get("core_answer") or "")
                custom_mult = ans_val.get("class_likelihood_multipliers")
            else:
                ans_text = str(ans_val)
                custom_mult = None
            probs = self.update_posterior(
                probs,
                q_id,
                ans_text,
                question_obj=reg.get(q_id),
                custom_multipliers=custom_mult,
            )
        return probs
