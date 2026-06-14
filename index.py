"""
Student Academic Performance Predictor — FastAPI Backend
=========================================================
Dataset : Kaggle — Student_Performance_Dataset.csv (5,000 records)
Target  : Academic_Score — weighted by study habits, attendance, support factors
Model   : Ridge Regression via scikit-learn Pipeline (R² = 0.87)

Flat folder layout (everything in one folder):
  Student Grade Predictor/
    ├── index.py
    ├── model.pkl
    ├── metadata.json
    ├── train_model.py
    ├── Student_Performance_Dataset.csv
    └── index.html
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pickle, json, numpy as np, pandas as pd
from pathlib import Path

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Student Academic Performance Predictor",
    description=(
        "Predicts academic performance using study habits, attendance, "
        "and educational support — trained on 5,000 Kaggle student records."
    ),
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load Artifacts ─────────────────────────────────────────────────────────────
# model.pkl and metadata.json sit in the SAME folder as index.py
BASE = Path(__file__).resolve().parent

print("FILE      =", __file__)
print("MODEL DIR =", BASE)
print("model.pkl =", BASE / "model.pkl")

with open(BASE / "model.pkl", "rb") as f:
    _model = pickle.load(f)

with open(BASE / "metadata.json") as f:
    _meta = json.load(f)

NUMERICAL   = _meta["numerical"]    # ['Age','Class','Study_Hours_Per_Day','Attendance_Percentage','Previous_Year_Score']
CATEGORICAL = _meta["categorical"]  # ['Gender','Parental_Education','Internet_Access','Extracurricular_Activities']

print("Loaded model ✅  |  R² =", _meta["r2"])

# ── Schemas ────────────────────────────────────────────────────────────────────
class StudentInput(BaseModel):
    Age:                        int   = Field(..., ge=14,  le=19,  example=17)
    Class:                      int   = Field(..., ge=9,   le=12,  example=11)
    Study_Hours_Per_Day:        float = Field(..., ge=0.5, le=6.0, example=3.5)
    Attendance_Percentage:      int   = Field(..., ge=50,  le=100, example=78)
    Previous_Year_Score:        int   = Field(..., ge=40,  le=95,  example=70)
    Gender:                     str   = Field(..., example="Female")
    Parental_Education:         str   = Field(..., example="Graduate")
    Internet_Access:            str   = Field(..., example="Yes")
    Extracurricular_Activities: str   = Field(..., example="Yes")


class PredictionResponse(BaseModel):
    predicted_score:    float
    grade_letter:       str
    performance_level:  str
    pass_fail:          str
    confidence_range:   dict
    tips:               list[str]
    r2_score:           float


# ── Helpers ────────────────────────────────────────────────────────────────────
def _grade(score: float) -> tuple[str, str]:
    if score >= 90: return "A+", "Excellent"
    if score >= 80: return "A",  "Very Good"
    if score >= 70: return "B",  "Good"
    if score >= 60: return "C",  "Average"
    if score >= 50: return "D",  "Below Average"
    return               "F",  "Needs Improvement"


def _tips(inp: StudentInput, score: float) -> list[str]:
    tips = []

    if inp.Study_Hours_Per_Day < 2:
        tips.append(
            f"You study {inp.Study_Hours_Per_Day}h/day — even one extra hour "
            "can meaningfully improve your score. Study hours are the strongest "
            "predictor in this model."
        )
    elif inp.Study_Hours_Per_Day < 3.5:
        tips.append(
            "Your study time is decent. Pushing to 3–4 hours a day with focused "
            "practice (no distractions) tends to give the best results."
        )

    if inp.Attendance_Percentage < 75:
        tips.append(
            f"Your attendance is {inp.Attendance_Percentage}%. Students below 75% "
            "miss key explanations that are hard to pick up from notes alone. "
            "Even 5% more attendance helps."
        )

    if inp.Previous_Year_Score < 55:
        tips.append(
            f"Your previous score ({inp.Previous_Year_Score}) suggests some gaps. "
            "Spend time revisiting fundamentals before moving ahead — a stronger "
            "base makes new topics much easier."
        )

    if inp.Internet_Access == "No":
        tips.append(
            "Without internet access, lean on school libraries, peer study groups, "
            "and printed resources. Structured offline revision plans work very well."
        )

    if inp.Extracurricular_Activities == "Yes" and inp.Study_Hours_Per_Day < 3:
        tips.append(
            "You're involved in extracurriculars — great for overall development. "
            "Make sure your study schedule is consistent so activities don't eat "
            "into revision time."
        )

    if inp.Parental_Education == "High School" and score < 65:
        tips.append(
            "Seek out a mentor or teacher you trust — the first person in a family "
            "to reach higher education often benefits enormously from that one "
            "experienced voice in their corner."
        )

    if not tips:
        tips.append(
            "Strong habits, good attendance, solid background — keep this up "
            "consistently and your results will reflect it."
        )

    return tips[:3]


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "status": "ok",
        "project": "Student Academic Performance Predictor",
        "version": "2.0",
        "r2_score": _meta["r2"],
    }


@app.get("/api/metadata")
def metadata():
    return _meta


@app.post("/api/predict", response_model=PredictionResponse)
def predict(s: StudentInput):
    row = [[
        s.Age, s.Class, s.Study_Hours_Per_Day,
        s.Attendance_Percentage, s.Previous_Year_Score,
        s.Gender, s.Parental_Education,
        s.Internet_Access, s.Extracurricular_Activities,
    ]]
    X     = pd.DataFrame(row, columns=NUMERICAL + CATEGORICAL)
    score = float(np.clip(_model.predict(X)[0], 35, 98))

    letter, level = _grade(score)
    rmse          = _meta["rmse"]

    return PredictionResponse(
        predicted_score   = round(score, 2),
        grade_letter      = letter,
        performance_level = level,
        pass_fail         = "Pass" if score >= 50 else "Fail",
        confidence_range  = {
            "low" : round(max(35,  score - rmse), 2),
            "high": round(min(98,  score + rmse), 2),
        },
        tips     = _tips(s, score),
        r2_score = _meta["r2"],
    )
