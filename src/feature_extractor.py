"""Extract linguistic features associated with suicide risk."""

import re
from typing import Dict

HOPELESSNESS_WORDS = {"hopeless", "pointless", "worthless", "useless", "meaningless",
                      "nothing", "nowhere", "never", "impossible", "futile"}
WITHDRAWAL_WORDS = {"alone", "isolated", "nobody", "everyone", "burden", "away",
                    "leave", "disappear", "gone", "goodbye"}
FUTURE_NEGATIVE = {"will never", "wont get better", "no future", "no hope", "no point",
                   "whats the point", "never improve"}


def extract_features(text: str) -> Dict[str, float]:
    words = re.findall(r'\b\w+\b', text.lower())
    total = len(words) or 1
    sentences = re.split(r'[.!?]+', text)

    hopelessness = sum(1 for w in words if w in HOPELESSNESS_WORDS) / total
    withdrawal = sum(1 for w in words if w in WITHDRAWAL_WORDS) / total
    first_person = sum(1 for w in words if w in {"i", "me", "my", "myself", "mine"}) / total
    future_neg = sum(1 for phrase in FUTURE_NEGATIVE if phrase in text.lower()) / max(len(sentences), 1)
    avg_sentence_len = total / max(len(sentences), 1)
    cognitive_constriction = 1.0 if avg_sentence_len < 6 else 0.0

    return {
        "hopelessness_score": round(hopelessness, 4),
        "social_withdrawal_score": round(withdrawal, 4),
        "first_person_rate": round(first_person, 4),
        "future_negativity_ratio": round(future_neg, 4),
        "cognitive_constriction": cognitive_constriction,
    }
