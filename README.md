# PneumoAI

AI-powered respiratory disease detection system using lung sound analysis, signal processing, and machine learning.

## Overview

PneumoAI is an AI-powered respiratory health assessment system that analyzes lung sounds and classifies respiratory abnormalities using machine learning.

The system processes respiratory audio recordings, extracts acoustic features, and predicts whether a breathing cycle is normal or abnormal. It further estimates disease probabilities for respiratory conditions such as COPD, Pneumonia, Asthma, and URTI.


## Key Features

- Automated lung sound classification
- Respiratory abnormality detection
- Disease probability estimation
- Audio signal preprocessing and segmentation
- Class imbalance mitigation using SMOTETomek
- Explainable and lightweight machine learning architecture


## Tech Stack

- Python
- Scikit-Learn
- Librosa
- NumPy
- Pandas
- Random Forest
- SMOTETomek
- Matplotlib

## Model Performance

| Metric | Score |
|----------|----------|
| Accuracy | 95.94% |
| Macro F1 Score | 82.05% |

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py          # starts the API on http://127.0.0.1:5000
```

Then open `templates/lung-sound-classifier.html` in a browser and upload a `.wav` lung-sound recording. The page sends it to `http://127.0.0.1:5000/predict`. The model and scaler are loaded from `models/`, so the server can be started from any folder.

This is a Flask + scikit-learn server, so it needs a Python host to run; it cannot be served from GitHub Pages. It is a research prototype, not a medical device.

## Screenshots

### Home Page
![ui](screenshot/ui.png)

### Probability breakdown
![probability_breakdown](screenshot/probability_breakdown.png)

The model achieved high sensitivity for detecting abnormal respiratory conditions while maintaining strong overall classification performance.

