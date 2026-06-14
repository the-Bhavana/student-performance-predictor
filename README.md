GradeIQ — Student Academic Performance Predictor

A machine learning web application that predicts student academic performance using study habits, attendance, and educational background.
Built end-to-end from data preprocessing to an interactive web application, this project pushed me to work with real-world data, make deliberate modelling decisions, and ship something that people can actually use.

The Core Question:
Can everyday behavioural factors such as study habits, attendance, and educational support meaningfully predict academic outcomes?

The application takes inputs such as:
Study hours per day
Attendance percentage
Previous academic score
Parental education
Internet access
Extracurricular participation

and returns:
Predicted final percentage
Grade letter (A–F)
Pass/Fail status
Confidence range
Personalised improvement tips

The prediction engine is exposed through a FastAPI backend and consumed by a clean, interactive frontend.

Model Performance
Model	             R²      MAE
Ridge Regression	0.8727	3.83
Gradient Boosting	0.8587	4.06
Ridge Regression was selected because it demonstrated slightly better generalisation while remaining simple and interpretable.

A Deliberate Design Decision:
Subject scores such as Math, Science, and English were intentionally excluded from the feature set.
Since the final percentage is derived from these scores, including them would introduce data leakage and artificially inflate performance. Instead, the model focuses on factors available before examinations, making the prediction task more realistic.

Tech Stack:
Python • Pandas • Scikit-learn • FastAPI • HTML • CSS • JavaScript

ML Pipeline:
ColumnTransformer → StandardScaler + OneHotEncoder → Ridge Regression

Credits:
Dataset: Student Performance Dataset (5,000 records) sourced from Kaggle.
Developer: Final implementation, integration, testing, UI design, and project decisions were completed by me.
AI Assistance: Claude AI and ChatGPT were used as learning and pair-programming tools for debugging, exploring alternatives, and refining documentation.

Built by Bhavana Pediredla
B.Tech Computer Science Engineering Student