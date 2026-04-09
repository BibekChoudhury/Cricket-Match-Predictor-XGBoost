# 🏏 Cricket Match Predictor: XGBoost & Elo Ratings

An end-to-end Machine Learning pipeline that predicts the outcomes of international ODI cricket matches. This project calculates dynamic, historical team strengths (Elo ratings) and quantifies the statistical impact of playing at a home venue to forecast match probabilities. 

It includes an automated data cleaning pipeline, an XGBoost training engine, and an interactive Streamlit frontend for live, on-the-fly predictions.

## 🚀 Features
* **Custom Elo Rating Engine:** Calculates team strength chronologically over decades of match data, adjusting dynamically for upsets and expected outcomes.
* **Home Advantage Engineering:** Maps 38 global stadiums to their host countries to feed binary location advantages into the model.
* **XGBoost Classifier:** A tuned gradient-boosting model (`max_depth=3`, `n_estimators=100`) designed to prevent overfitting on smaller datasets.
* **Interactive UI:** A Streamlit dashboard that allows users to input custom match-ups, venues, and live toss results to see real-time probability shifts.

## 📊 Current Performance
* **Validation Accuracy:** ~67.0% 
* *Note: In sports betting and quantitative analysis, a baseline accuracy of 65%+ in binary sports classification is considered highly competitive.*

## 🔮 Future Improvements: The Toss Advantage
Currently, the XGBoost model is trained strictly on long-term team strength (Elo) and location (Home Advantage). While this yields strong baseline accuracy, it struggles to predict situational upsets.

**Next Phase:** To break the 70% accuracy barrier, historical **Toss Winner** and **Toss Decision (Bat/Field)** data must be merged into the primary training dataset (`data_clean.py`). Training the model on pitch conditions and toss outcomes will allow XGBoost to recognize when a weaker team gains a massive situational advantage, drastically improving upset prediction. *(Currently, the Streamlit UI handles toss advantage via a heuristic +3.5% probability override).*

## 🗂️ Project Architecture
The pipeline is modularized into four distinct stages:

1. `data_clean.py` **(The Data Engineer):** Ingests raw CSVs, standardizes text, resolves abbreviations, and maps 38 international venues to their host countries to generate the `t1_home` and `t2_home` features.
2. `elo_rating.py` **(The Math Engine):** Iterates chronologically through the cleaned dataset to calculate pre-match Elo ratings for every team.
3. `model_train.py` **(The AI Brain):** Splits data into historical training and future validation sets. Trains the XGBoost classifier and exports the `.pkl` models.
4. `app.py` **(The UI):** A Streamlit web application that loads the saved models and Elo dictionary, allowing users to run interactive "What-If" scenarios.

## 🛠️ Tech Stack
* **Language:** Python 3
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** XGBoost, Scikit-Learn
* **Model Serialization:** Joblib
* **Frontend:** Streamlit

## 💻 Quick Start Guide

**1. Clone the repository and navigate to the directory:**
```bash
git clone [https://github.com/BibekChoudhury/Cricket-Match-Predictor-XGBoost.git](https://github.com/BibekChoudhury/Cricket-Match-Predictor-XGBoost.git)
cd Cricket-Match-Predictor-XGBoost
