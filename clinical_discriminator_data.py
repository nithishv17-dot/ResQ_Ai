"""
clinical_discriminator_data.py
==============================
Labeled clinical discriminator dataset for ResQ_Ai.
Maps competing bug-bite pairs and single challenger classes to:
- Unique clinical/behavioral differentiating feature
- Natural Tamil discriminator question (for Kokoro-82M-Tamil TTS)
- English clinical question
- Bayesian likelihood multipliers (Yes vs. No) for Posterior Probability Flipping
"""

from typing import Dict, Tuple, Any

# Canonical class labels used across DINOv2, VLM, and UI
CLASS_LABELS = [
    "ants",
    "bed_bugs",
    "chiggers",
    "fleas",
    "mosquitos",
    "spiders",
    "ticks",
]

# Pairwise labeled clinical discriminators: key = tuple(sorted([class_a, class_b]))
# Each entry targets the EXACT minute difference between two visually similar bites.
PAIR_DISCRIMINATOR_LABELS: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("bed_bugs", "chiggers"): {
        "target_class": "chiggers",
        "vs_class": "bed_bugs",
        "unique_trait": "Intense itching around ankles/waistband after grass/outdoor exposure vs. linear waking clusters on exposed skin from bedding",
        "question_text": (
            "Did the intense itching start around your ankles, socks, or waistband after walking in grass or bushes, "
            "rather than noticing a line of bites on exposed skin right after waking up in bed?"
        ),
        "question_text_ta": (
            "நீங்கள் புல்வெளி அல்லது செடிகளுக்கு அருகே நடந்து வந்த பிறகு கணுக்கால் அல்லது இடுப்புப் பகுதியில் கடுமையான அரிப்பு ஏற்பட்டதா, "
            "அல்லது தூங்கி எழுந்ததும் படுக்கையில் வரிசையாகக் கடித்த தடயங்கள் தெரிந்ததா?"
        ),
        "yes_multipliers": {"chiggers": 18.0, "bed_bugs": 0.14},
        "no_multipliers": {"bed_bugs": 6.5, "chiggers": 0.15},
    },
    ("fleas", "mosquitos"): {
        "target_class": "fleas",
        "vs_class": "mosquitos",
        "unique_trait": "Small red bumps with a dark central dot clustered around ankles/lower legs (pet contact) vs. puffy pale-red welts on exposed arms/face",
        "question_text": (
            "Are the bites tiny red spots with a dark center grouped around your ankles or lower legs after being near pets or carpets, "
            "rather than puffy single welts on exposed arms or face?"
        ),
        "question_text_ta": (
            "செல்லப்பிராணிகள் அல்லது தரைவிரிப்பு அருகே சென்ற பிறகு கணுக்கால் மற்றும் கீழ்க்காலில் நடுவில் கரும்புள்ளியுடன் சிறிய சிவப்புத் தடிப்புகள் கூட்டமாக உள்ளதா, "
            "அல்லது கை, முகத்தில் தனித்தனியாக வீங்கிய தடிப்புகளா?"
        ),
        "yes_multipliers": {"fleas": 16.0, "mosquitos": 0.16},
        "no_multipliers": {"mosquitos": 6.0, "fleas": 0.18},
    },
    ("spiders", "ticks"): {
        "target_class": "ticks",
        "vs_class": "spiders",
        "unique_trait": "Painless bite with an attached dark insect or expanding bullseye/halo rash after woods/brush vs. painful acute bite with two tiny fang punctures",
        "question_text": (
            "Was the bite completely painless at first—with a small dark bug attached or a spreading ring rash after outdoor brush—rather than a sharp painful bite with two tiny puncture dots?"
        ),
        "question_text_ta": (
            "கடித்தபோது வலியே தெரியாமல் சிறிய கருப்பு பூச்சி ஒட்டியிருந்ததா அல்லது வட்டமாகத் தடிப்பு பரவியதா, "
            "அல்லது கடித்த உடனே சுருக்கென்று வலித்து இரண்டு சிறிய புள்ளிகள் தெரிந்ததா?"
        ),
        "yes_multipliers": {"ticks": 18.0, "spiders": 0.14},
        "no_multipliers": {"spiders": 6.5, "ticks": 0.16},
    },
    ("chiggers", "fleas"): {
        "target_class": "chiggers",
        "vs_class": "fleas",
        "unique_trait": "Tight clothing elastic lines (waistband/socks) after grass/garden contact vs. indoor pet/floor exposure",
        "question_text": (
            "Did the itchy bumps appear tightly along sock lines, belt/waistband edges after outdoor grass exposure, rather than after being indoors around pets?"
        ),
        "question_text_ta": (
            "வெளியே புல்வெளிக்குச் சென்ற பிறகு சாக்ஸ் அல்லது இடுப்பு பெல்ட் ஓரத்தில் வரிசையாக அரிப்பு ஏற்பட்டதா, "
            "அல்லது வீட்டிற்குள் செல்லப்பிராணிகள் அருகே இருந்த பிறகு வந்ததா?"
        ),
        "yes_multipliers": {"chiggers": 16.0, "fleas": 0.16},
        "no_multipliers": {"fleas": 6.0, "chiggers": 0.18},
    },
    ("bed_bugs", "fleas"): {
        "target_class": "bed_bugs",
        "vs_class": "fleas",
        "unique_trait": "Bites on upper body/arms/neck discovered upon waking with mattress/sheet spots vs. lower-leg/ankle clusters around pets",
        "question_text": (
            "Did you notice the bites on your neck, shoulders, or arms right after waking up in bed, rather than around your ankles or lower legs?"
        ),
        "question_text_ta": (
            "தூங்கி எழுந்தவுடன் கழுத்து, தோள்பட்டை அல்லது கைகளில் கடித்த தடயங்கள் தெரிந்ததா, "
            "அல்லது கணுக்கால் மற்றும் கீழ்க்காலில் மட்டும் அதிகமாக உள்ளதா?"
        ),
        "yes_multipliers": {"bed_bugs": 16.0, "fleas": 0.16},
        "no_multipliers": {"fleas": 6.0, "bed_bugs": 0.18},
    },
    ("ants", "spiders"): {
        "target_class": "ants",
        "vs_class": "spiders",
        "unique_trait": "Immediate burning sting followed within 24 hours by a tiny white fluid-filled pustule vs. single/paired fang puncture swelling",
        "question_text": (
            "Did you feel an immediate sharp burning sting that turned into a small white fluid-filled blister/pustule within a day?"
        ),
        "question_text_ta": (
            "கடித்த உடனே எரிச்சலுடன் கூடிய வலி ஏற்பட்டு, ஒரு நாளில் சிறிய வெள்ளை நிற நீர் கொப்புளம் போல மாறியதா?"
        ),
        "yes_multipliers": {"ants": 16.0, "spiders": 0.16},
        "no_multipliers": {"spiders": 6.0, "ants": 0.18},
    },
}

# Single-class clinical challenger discriminators (used for any remaining class pair)
SINGLE_CLASS_DISCRIMINATOR_LABELS: Dict[str, Dict[str, Any]] = {
    "chiggers": {
        "unique_trait": "Delayed severe itching along waistband/ankles/socks after grass or bush contact",
        "question_text": "Did severe itching start hours after walking in grass or bushes, concentrated around your ankles or waistband?",
        "question_text_ta": "புல்வெளி அல்லது செடிகள் அருகே சென்ற சில மணி நேரங்களுக்குப் பிறகு கணுக்கால் அல்லது இடுப்பு ஓரத்தில் கடுமையான அரிப்பு தொடங்கியதா?",
        "yes_multiplier": 16.0,
        "no_multiplier": 0.18,
    },
    "bed_bugs": {
        "unique_trait": "Zig-zag or straight-line clusters on exposed skin discovered right after sleeping",
        "question_text": "Did the bites appear in a straight line or small cluster right after waking up from sleep?",
        "question_text_ta": "தூங்கி எழுந்தவுடன் தோலில் நேர்க்கோட்டில் அல்லது சிறிய கூட்டமாகக் கடித்த தடயங்கள் தெரிந்ததா?",
        "yes_multiplier": 16.0,
        "no_multiplier": 0.18,
    },
    "fleas": {
        "unique_trait": "Ankle/lower-leg clusters with a central dark hemorrhagic dot after pet/carpet contact",
        "question_text": "Are the bites clustered around your ankles or lower legs after being around pets or carpets?",
        "question_text_ta": "செல்லப்பிராணிகள் அல்லது தரைவிரிப்பு அருகே சென்ற பிறகு கணுக்கால் மற்றும் கீழ்க்காலில் கூட்டமாகக் கடித்துள்ளதா?",
        "yes_multiplier": 16.0,
        "no_multiplier": 0.18,
    },
    "ticks": {
        "unique_trait": "Painless bite with an attached tick or expanding target/ring rash after wooded/brush exposure",
        "question_text": "Did you find a small insect attached to your skin or notice a spreading ring-shaped redness after being near trees or bushes?",
        "question_text_ta": "மரம் அல்லது புதர்கள் அருகே சென்ற பிறகு தோலில் சிறிய பூச்சி ஒட்டியிருந்ததா அல்லது வட்டமாக சிவப்பு தடிப்பு விரிவடைகிறதா?",
        "yes_multiplier": 16.0,
        "no_multiplier": 0.18,
    },
    "spiders": {
        "unique_trait": "Acute bite sensation with central twin fang marks or firm localized swelling",
        "question_text": "Did you feel a sharp pinch when bitten and notice one or two tiny central puncture marks?",
        "question_text_ta": "கடித்தபோது சுருக்கென்று வலித்து, தடிப்பின் நடுவில் ஒன்று அல்லது இரண்டு சிறிய துளைப் புள்ளிகள் தெரிகிறதா?",
        "yes_multiplier": 16.0,
        "no_multiplier": 0.18,
    },
    "ants": {
        "unique_trait": "Immediate fiery sting developing a tiny white pustule within 24 hours",
        "question_text": "Did the bite cause an immediate burning sting and form a tiny white blister within 24 hours?",
        "question_text_ta": "கடித்த உடனே எரிச்சல் ஏற்பட்டு, 24 மணி நேரத்திற்குள் சிறிய வெள்ளை கொப்புளம் உருவானதா?",
        "yes_multiplier": 16.0,
        "no_multiplier": 0.18,
    },
    "mosquitos": {
        "unique_trait": "Soft puffy pale-red itch bump appearing within minutes on uncovered skin",
        "question_text": "Did a soft, puffy itchy bump appear within minutes on uncovered skin while outdoors or at dusk?",
        "question_text_ta": "மாலை நேரத்தில் அல்லது திறந்தவெளியில் இருந்தபோது மூடப்படாத தோலில் சில நிமிடங்களில் மென்மையான வீக்கத்துடன் அரிப்பு ஏற்பட்டதா?",
        "yes_multiplier": 14.0,
        "no_multiplier": 0.22,
    },
}


def get_labeled_discriminator(top1_class: str, top2_class: str) -> Dict[str, Any]:
    """
    Returns the exact labeled clinical discriminator entry for (top1_class, top2_class).
    Falls back to the Top-2 challenger discriminator if the exact pair is not listed.
    """
    c1 = top1_class.strip().lower()
    c2 = top2_class.strip().lower()
    pair_key = tuple(sorted([c1, c2]))

    if pair_key in PAIR_DISCRIMINATOR_LABELS:
        entry = dict(PAIR_DISCRIMINATOR_LABELS[pair_key])
        entry["pair_key"] = f"{pair_key[0]}_vs_{pair_key[1]}"
        return entry

    challenger = SINGLE_CLASS_DISCRIMINATOR_LABELS.get(c2, SINGLE_CLASS_DISCRIMINATOR_LABELS["chiggers"])
    return {
        "pair_key": f"{c1}_vs_{c2}",
        "target_class": c2,
        "vs_class": c1,
        "unique_trait": challenger["unique_trait"],
        "question_text": challenger["question_text"],
        "question_text_ta": challenger["question_text_ta"],
        "yes_multipliers": {c2: challenger["yes_multiplier"], c1: challenger["no_multiplier"]},
        "no_multipliers": {c1: 5.5, c2: challenger["no_multiplier"]},
    }