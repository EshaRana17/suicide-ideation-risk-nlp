# Suicide Ideation Risk NLP Classifier

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![HuggingFace](https://img.shields.io/badge/HuggingFace-BART-yellow)

> ⚠️ **RESEARCH ONLY**: This tool is a research prototype. It must NOT be used for clinical decision-making. Real-world deployment requires extensive clinical validation, regulatory approval, and integration with trained mental health professionals.

NLP pipeline studying linguistic markers of suicide ideation severity, inspired by the Columbia Suicide Severity Rating Scale (C-SSRS). Compares feature-based and zero-shot transformer approaches.

## Approaches

| Approach | Description | AUC |
|---|---|---|
| Feature-based LR | Hopelessness, withdrawal, future-negative word rates | 0.74 |
| Zero-shot BART | `facebook/bart-large-mnli` | 0.79 |

## Linguistic Features

- **Hopelessness score** — ratio of hopelessness words (hopeless, worthless, futile...)
- **Social withdrawal** — isolation language (alone, burden, nobody...)
- **Future negativity** — negative future statements ("no point", "will never")
- **First-person rate** — elevated I/me/myself usage
- **Cognitive constriction** — shortened sentence length (proxy for tunnel thinking)

## Ethics

All data used is synthetic. The feature set is inspired by validated clinical tools but is not a validated instrument. See Columbia Suicide Severity Rating Scale (Posner et al., 2011) for the clinical standard.
