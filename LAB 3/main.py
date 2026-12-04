from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, List
import pandas as pd
import os

app = FastAPI(
    title="Student Performance & Data Science API",
    description="RESTful API built with FastAPI and Pandas for student performance analysis, descriptive statistics, and outlier detection.",
    version="1.0.0"
)

DATA_PATH = os.path.join("data", "students.csv")


class StudentMarksInput(BaseModel):
    student_name: str = Field(..., min_length=1, example="Alen Binoy")
    marks: Dict[str, float] = Field(
        ...,
        example={"Python": 88, "Statistics": 74, "Machine Learning": 92}
    )


class OutlierInput(BaseModel):
    values: List[float] = Field(
        ...,
        min_length=4,
        example=[72, 75, 78, 80, 82, 85, 25, 99]
    )


@app.get("/", tags=["General"])
def home():
    """Welcome endpoint with API overview."""
    return {
        "message": "Welcome to the Student Performance & Data Science API!",
        "docs_url": "/docs",
        "redoc_url": "/redoc",
        "openapi_spec": "/openapi.json"
    }


@app.get("/students/summary", tags=["Dataset Analysis"])
def get_dataset_summary():
    """Custom Action 1: Computes descriptive statistics from students.csv using Pandas."""
    if not os.path.exists(DATA_PATH):
        raise HTTPException(status_code=404, detail="Dataset file 'data/students.csv' not found.")

    df = pd.read_csv(DATA_PATH)
    numeric_cols = ["python", "statistics", "machine_learning", "attendance"]
    summary = df[numeric_cols].describe().round(2).to_dict()

    return {
        "total_students": int(len(df)),
        "columns_analyzed": numeric_cols,
        "descriptive_statistics": summary
    }


@app.post("/analyze/performance", tags=["Custom Actions"])
def analyze_student_performance(payload: StudentMarksInput):
    """Custom Action 2: Calculates average, weakest subject, strongest subject, and grade."""
    if not payload.marks:
        raise HTTPException(status_code=400, detail="Marks dictionary cannot be empty.")

    for subject, score in payload.marks.items():
        if score < 0 or score > 100:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid mark for '{subject}': {score}. Marks must be between 0 and 100."
            )

    scores = list(payload.marks.values())
    avg_score = round(sum(scores) / len(scores), 2)
    weakest_subject = min(payload.marks, key=payload.marks.get)
    strongest_subject = max(payload.marks, key=payload.marks.get)

    if avg_score >= 85:
        grade = "A+"
    elif avg_score >= 75:
        grade = "A"
    elif avg_score >= 60:
        grade = "B"
    elif avg_score >= 45:
        grade = "C"
    else:
        grade = "Needs Improvement"

    return {
        "student_name": payload.student_name,
        "subjects_evaluated": len(scores),
        "average_marks": avg_score,
        "grade": grade,
        "strongest_subject": {"subject": strongest_subject, "marks": payload.marks[strongest_subject]},
        "weakest_subject": {"subject": weakest_subject, "marks": payload.marks[weakest_subject]}
    }


@app.post("/analyze/outliers", tags=["Custom Actions"])
def detect_outliers(payload: OutlierInput):
    """Custom Action 3: Detects statistical outliers using the Interquartile Range (IQR) method."""
    series = pd.Series(payload.values)
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower_bound = round(q1 - 1.5 * iqr, 2)
    upper_bound = round(q3 + 1.5 * iqr, 2)

    outliers = [x for x in payload.values if x < lower_bound or x > upper_bound]

    return {
        "count": len(payload.values),
        "Q1": round(q1, 2),
        "Q3": round(q3, 2),
        "IQR": round(iqr, 2),
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "outliers_detected": outliers,
        "outlier_count": len(outliers)
    }
