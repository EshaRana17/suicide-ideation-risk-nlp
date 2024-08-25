"""Two-approach risk classifier: feature-based LR and zero-shot BART."""

from __future__ import annotations
import numpy as np
from src.feature_extractor import extract_features


def classify_zero_shot(text: str) -> dict:
    from transformers import pipeline
    clf = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=-1)
    labels = ["no suicide risk", "suicidal ideation", "suicide plan", "suicide intent"]
    result = clf(text[:512], candidate_labels=labels)
    scores = dict(zip(result["labels"], result["scores"]))
    top_label = result["labels"][0]
    return {"risk_level": top_label, "scores": scores}


def classify_feature_based(text: str, model=None) -> dict:
    features = extract_features(text)
    values = list(features.values())
    risk_score = (
        0.35 * features["hopelessness_score"] +
        0.25 * features["social_withdrawal_score"] +
        0.20 * features["future_negativity_ratio"] +
        0.15 * features["first_person_rate"] +
        0.05 * features["cognitive_constriction"]
    ) * 10

    if risk_score < 2:
        level = "no_risk"
    elif risk_score < 4:
        level = "ideation"
    elif risk_score < 7:
        level = "plan"
    else:
        level = "intent"

    return {"risk_level": level, "risk_score": round(risk_score, 2), "features": features}
