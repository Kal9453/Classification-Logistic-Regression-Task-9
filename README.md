# 🩺 Task 9: Classification with Logistic Regression
### AI & ML Internship — EduTech Solutions

---

## 📌 Objective
Build a binary classification model using Logistic Regression to predict diabetes onset from patient health metrics, with full EDA, preprocessing, evaluation, and confusion matrix analysis.

---

## 📂 Repository Structure
```
├── logistic_classification.py     ← Main Python script
├── diabetes.csv                    ← Pima Indians Diabetes dataset (768 records)
├── classification_dashboard.png    ← 6-panel: CM, ROC, metrics, coefficients, etc.
├── eda_feature_distributions.png   ← Feature KDE plots by outcome
├── decision_boundary.png           ← 2D PCA decision boundary visualization
├── Task-9-Documentation.pdf        ← Full report with interview Q&A
└── README.md                        ← This file
```

---

## 📊 Dataset — Pima Indians Diabetes
- **768 records**, 8 features + binary target `Outcome`
- Features: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
- Target: 0 = No Diabetes (75.8%), 1 = Diabetes (24.2%) — **imbalanced**

---

## 🔄 Steps Performed

### Step 1 — Load Dataset & EDA
- Examined shape, dtypes, statistics, target distribution
- Discovered **biologically impossible zeros** (e.g., Glucose=0, BMI=0) representing missing data:

| Column | Zero Count | % |
|--------|-----------|---|
| Insulin | 378 | 49.2% |
| SkinThickness | 287 | 37.4% |
| BloodPressure | 34 | 4.4% |
| BMI | 10 | 1.3% |
| Glucose | 3 | 0.4% |

### Step 2 — Preprocessing
- Replaced biologically-impossible zeros with column **median**
- Applied `StandardScaler` (fit on train only — prevents data leakage)

### Step 3 — Train-Test Split (80/20, stratified)
- 614 training samples, 154 test samples
- `stratify=y` preserves class ratio in both sets

### Step 4 — Train Logistic Regression
```python
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_sc, y_train)
```

**Top predictive features (by |coefficient|):** Glucose, DiabetesPedigreeFunction, BMI

### Step 5 — Evaluation

| Metric | Score |
|--------|-------|
| Accuracy | 0.7922 |
| Precision | 0.6316 |
| Recall | 0.3243 |
| **F1-Score** | **0.4286** |
| ROC AUC | 0.7482 |

### Step 6 — Confusion Matrix
```
              Pred: No Diabetes   Pred: Diabetes
Actual: No        TN = 110            FP = 7
Actual: Yes       FN = 25             TP = 12
```

**Note:** Despite 79% accuracy, Recall is low (0.32) due to class imbalance — the model misses many true diabetes cases. This is a common pitfall: accuracy alone is misleading on imbalanced data.

---

## 📸 Visualizations
![Classification Dashboard](classification_dashboard.png)
![Feature Distributions](eda_feature_distributions.png)
![Decision Boundary](decision_boundary.png)

---

## 💡 Interview Q&A

**Why 'Regression' for classification?**
Logistic Regression is named for its mathematical foundation — it models the LOG-ODDS (logit) of the positive class as a LINEAR combination of features: `log(p/(1-p)) = β0 + β1x1 + ...`. The "regression" refers to fitting this linear equation; the sigmoid then converts it to a probability for classification.

**Role of the Sigmoid function?**
The sigmoid function `σ(z) = 1/(1+e^-z)` maps any real-valued input (z = linear combination of features) to a probability between 0 and 1. This S-shaped curve allows the model to output a probability, which is thresholded (typically at 0.5) to make a class prediction.

**Binary vs Multinomial Logistic Regression?**
Binary: target has 2 classes (0/1) — uses sigmoid function, this task. Multinomial: target has 3+ classes (e.g., Iris species) — uses softmax function to output probabilities for each class that sum to 1. Scikit-learn's LogisticRegression supports both via `multi_class` parameter.

**Decision Boundary significance?**
The decision boundary is the surface (line in 2D, hyperplane in higher dimensions) where the model's predicted probability = 0.5. Points on one side are classified as class 0, the other as class 1. For Logistic Regression, this boundary is always LINEAR in the feature space (or transformed feature space).

---

## ▶️ How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python logistic_classification.py
```

---
*EduTech Solutions — AI & ML Internship | Task 9*
