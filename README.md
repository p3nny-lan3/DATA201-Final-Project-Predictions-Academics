# Predicting Student Dropout and Academic Success  

DATA 201 Final Project, Fall 2026  

Rin Hwang  

---

## Prediction Question
Can enrollment details, background info, economic indicators, and first-year academic performance predict whether an undergraduate student will **Graduate**, stay **Enrolled**, or **Drop Out**?

## Dataset
* **Source:** [UCI Machine Learning Repository — Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
* **Size:** 4,424 students, 36 predictors, 1 target (`Graduate`: 2,209 | `Dropout`: 1,421 | `Enrolled`: 794) with **0 missing values** and **0 duplicates**.
* **Cleaning:** Parsed the semicolon-delimited CSV, standardized headers to `snake_case`, fixed `nacionality` → `nationality`, stripped trailing tabs, and cast nominal ID codes as categorical features.

## Model Path and Setup
* **Split:** Stratified **60% train (2,654) / 20% validation (885) / 20% test (885)** with `random_state=0`. All preprocessing (`OneHotEncoder`, `StandardScaler`) was fit on `X_train` only to prevent data leakage.
* **Path C:** **Random Forest Classifier** tuned via validation macro recall across `n_estimators` (`[50, 100, 200, 400]`) and `max_depth` (`[3, 6, 12, None]`), selecting **`n_estimators=200`** and **`max_depth=None`**.

## Main Finding
Both models hit ~78% accuracy on the untouched test set (`n = 885`), but the simpler **Logistic Regression** baseline edged out the tuned Random Forest on **macro recall** (**70.0%** vs. **68.0%**). Top predictors in the Random Forest were 1st- and 2nd-semester courses approved/grades and tuition payment status.

| Model | Settings | Test Accuracy | Test Macro Recall |
| :--- | :--- | :---: | :---: |
| **Logistic Regression** | `max_iter=1000`, `StandardScaler` | **0.7819** | **0.6996** |
| **Random Forest** | `n_estimators=200`, `max_depth=None` | 0.7808 | 0.6795 |

## Takeaway
**Logistic Regression** is the better model here. It it catches more students across all three groups, runs faster, and is easier for advisors to interpret. Because the strongest predictors rely on completed first-year grades, future work should add early-term data (like attendance or LMS activity) to flag at-risk students in their first few weeks.
