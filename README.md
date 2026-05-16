# Teen Mental Health & Social Media — Machine Learning Analysis

**Course:** BAN644 / BAN744 — Applied Machine Learning for Business Analytics with Python

**Dataset Source:** [Kaggle – Social Media Impact on Teen Mental Health](https://www.kaggle.com/datasets/algozee/teenager-menthal-healy)

---

## 📋 Project Overview

This repository contains a comprehensive end-to-end machine learning workflow to predict depression risk among adolescents (ages 13–19) using behavioral, lifestyle, and psychological indicators derived from social media usage patterns and daily habits.

### Study Objective

The project aims to:
- **Predict teenager mental health conditions** accurately using supervised classification
- **Compare multiple ML models** (Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost)
- **Develop a Hybrid Stacking Ensemble** that combines the strengths of three algorithmically diverse base learners
- **Provide interpretable insights** into behavioral and lifestyle factors most strongly associated with depression risk
- **Support evidence-based early screening and intervention planning** for educational and healthcare settings

### Primary Model

The **Hybrid Stacking Ensemble Classifier** is the core deliverable:
- **Level-0 Base Learners:** Random Forest + XGBoost + SVM
- **Level-1 Meta-Classifier:** Logistic Regression
- **Technique:** StackingClassifier with 5-fold out-of-fold cross-validation

This hybrid approach exploits algorithmic diversity to achieve higher predictive power than any single baseline model.

---

## 📊 Dataset Description

### File: `Teen_Mental_Health_Dataset_with_nulls_duplicates.csv`

**Size:** 1,200 records × 13 features

**Target Variable:** `depression_label` (Binary: 0 = No Depression, 1 = Depression)

### Features

| Column | Type | Description | Range |
|---|---|---|---|
| `age` | Numeric | Teen's age in years | 13–19 |
| `gender` | Categorical | Male / Female | — |
| `daily_social_media_hours` | Numeric | Hours/day on social media | 0–8 |
| `platform_usage` | Categorical | Instagram / TikTok / Both | — |
| `sleep_hours` | Numeric | Nightly sleep duration | 4–10 |
| `screen_time_before_sleep` | Numeric | Hours of screen use before bed | 0–5 |
| `academic_performance` | Numeric | GPA-scale score | 1–10 |
| `physical_activity` | Numeric | Hours/day of physical activity | 0–5 |
| `social_interaction_level` | Categorical | Low / Medium / High | — |
| `stress_level` | Numeric | Self-reported stress | 1–10 |
| `anxiety_level` | Numeric | Self-reported anxiety | 1–10 |
| `addiction_level` | Numeric | Social media addiction score | 1–10 |
| `depression_label` | Binary Target | 0 = No Depression, 1 = Depression | {0, 1} |

### Data Quality

The dataset includes synthetic missing values and duplicates to simulate real-world data challenges:
- **Missing Values Handling:** Mean/median/mode imputation by variable type
- **Duplicate Removal:** Identified and removed via `duplicated()`
- **Outlier Capping:** Winsorization using IQR method (Q1 − 1.5×IQR, Q3 + 1.5×IQR)

---

## 📓 Notebook Structure

The analysis is organized into **8 sequential sections** in `teen-mental-health-ml-analysis.ipynb`:

### **Section 1: Setup & Library Imports**
- Core libraries: pandas, numpy, matplotlib, seaborn, scikit-learn, XGBoost
- Global plot styling and color palette configuration
- ✅ Output: All dependencies loaded

### **Section 2: Data Collection & Overview**
- Load CSV dataset
- Create derived analytical features (age_group, sleep_quality, mental_health_score)
- Display dataset shape, data types, and statistical summary
- ✅ Output: Dataset inspection tables

### **Section 3: Data Preprocessing & Exploratory Data Analysis (EDA)**

#### 3.1 — Missing Values & Duplicates
- Identify missing values per column
- Apply imputation strategy (mean/median/mode)
- Remove duplicate rows
- ✅ Visual: Before/after missing value table

#### 3.2 — Class Imbalance Check
- Calculate imbalance ratio (majority/minority)
- Trigger `class_weight='balanced'` for all classifiers if ratio > 1.5
- ✅ Visual: Count and pie charts of target distribution

#### 3.3 — Outlier Detection
- IQR-based outlier flagging
- Winsorize extremes to boundary thresholds (preserve sample size)
- ✅ Visual: Box plots of all numeric features post-capping

#### 3.4 — Categorical Encoding
- **One-hot encoding:** Gender, Social Interaction Level
- **Label encoding:** Platform Usage
- ✅ Output: Encoded feature columns with mapping documentation

#### 3.5 — EDA: Demographic Analysis
- **Bar chart:** Age distribution by count
- **Donut chart:** Gender split (%)
- **Grouped bar chart:** Age group × Gender interaction
- ✅ Visuals: 3-panel demographic summary

#### 3.6 — EDA: Social Media Usage
- **Histogram + KDE:** Daily hours by gender
- **Violin plot:** Hours by platform with quartile lines
- **100% stacked bar:** Platform preference by age group
- **Strip plot + mean markers:** Hours vs social interaction level
- ✅ Visuals: 4-panel social media usage patterns

#### 3.7 — EDA: Sleep & Screen Time
- **Box plot:** Sleep hours by age group & gender
- **Scatter + regression line:** Screen time before sleep vs sleep hours (correlation)
- **Pivot heatmap:** Avg sleep by platform × social interaction
- **KDE curves:** Social media usage distribution by sleep quality category
- ✅ Visuals: 4-panel sleep behavior analysis

#### 3.8 — EDA: Mental Health Indicators
- **Radar chart:** Stress, Anxiety, Addiction profiles by platform
- **KDE overlays:** Distribution shifts by gender
- **Grouped bar chart:** Mean mental health scores by age group
- ✅ Visuals: 2-panel mental health indicator comparison

#### 3.9 — EDA: Correlation Heatmap
- Pairwise Pearson correlations among 15 numeric features
- Mask upper triangle to avoid redundancy
- Highlight top correlations with depression_label
- ✅ Visual: Lower-triangle heatmap + ranked feature list

#### 3.10 — EDA: Depression Deep Dive
- Box plots comparing feature distributions: Depressed vs Non-Depressed
- **Lollipop chart:** Mean differences ranked by magnitude
- Identifies most discriminative features
- ✅ Visuals: 6-panel comparison + lollipop ranking

#### 3.11 — Feature Scaling
- **StandardScaler:** Fit on training data only
- Apply to both train and test to prevent leakage
- Result: Scaled features with mean=0, std=1
- ✅ Output: Scaled train/test DataFrames

### **Section 4: Feature Selection**

Five complementary feature importance ranking methods:
1. **Mutual Information** — Non-linear, model-agnostic dependency
2. **Random Forest Importance** — Impurity reduction across ensemble splits
3. **Absolute Pearson Correlation** — Linear univariate association with target
4. **SelectKBest (ANOVA F-test)** — Statistical discrimination strength
5. **RFE (Recursive Feature Elimination)** — Model-driven iterative subset selection

**Combined Ranking:** Average rank across all five methods

✅ Visual: 5-method comparison bar charts + top 8 selected features list

**Selected Features (8):**
- `daily_social_media_hours`
- `sleep_hours`
- `screen_time_before_sleep`
- `stress_level`
- `anxiety_level`
- `addiction_level`
- `academic_performance`
- `physical_activity`

---

### **Section 5: Model Building — Phase 1: Baseline Models**

#### 5.1 — Algorithm Selection Rationale

| Model | Type | Strengths | Use in Project |
|---|---|---|---|
| **Logistic Regression** | Linear classifier | Efficient, interpretable, probabilistic | Baseline + Meta-Learner in Hybrid |
| **Decision Tree** | Rule-based classifier | Transparent, non-linear | Baseline only |
| **Random Forest** | Bagging ensemble | Robust, captures interactions | Baseline → **Base Model 1** |
| **SVM (RBF)** | Margin-based classifier | High-dim generalization, margin-based | Baseline → **Base Model 3** |
| **XGBoost** | Gradient boosting | High accuracy, handles imbalance | Baseline → **Base Model 2** |

#### 5.2 — Cross-Validation Strategy

**Stratified 5-Fold Cross-Validation:**
- Preserves class proportions across folds
- More stable estimate than holdout split
- Prevents data leakage

✅ Output: CV Accuracy Mean, Std, CV AUC Mean for each model

#### 5.3 — Training & Initial Predictions

All five baseline models trained on 80% training set; predictions evaluated on 20% test set.

✅ Visual: Grouped bar chart comparing Accuracy, Precision, Recall, F1-Score, ROC-AUC

---

### **Section 6: Hybrid Stacking Ensemble — Phase 2 (Primary Model)**

#### 6.1 — Hybrid Architecture

```
Input Features
       ↓
┌──────────────────────────────────────────────┐
│           Level-0: Base Learners             │
│  ┌─────────────┐ ┌─────────┐ ┌───────────┐  │
│  │Random Forest│ │ XGBoost │ │    SVM    │  │
│  └──────┬──────┘ └────┬────┘ └─────┬─────┘  │
└─────────┼─────────────┼────────────┼─────────┘
          ↓             ↓            ↓
   Prediction 1   Prediction 2  Prediction 3
          ↓             ↓            ↓
┌──────────────────────────────────────────────┐
│          Level-1: Meta Classifier            │
│           (Logistic Regression)              │
└──────────────────────────┬───────────────────┘
                           ↓
                   Final Prediction
            (Mental Health Condition)
```

#### 6.2 — Hyperparameter Tuning (GridSearchCV)

Each baseline model's hyperparameters optimized under 5-fold cross-validation using ROC-AUC as scoring metric.

**Tuned Hyperparameters:**

- **Random Forest:** n_estimators ∈ {100, 200, 300}, max_depth ∈ {5, 10, None}, min_samples_leaf ∈ {1, 2, 4}
- **XGBoost:** n_estimators ∈ {150, 250}, max_depth ∈ {3, 5, 7}, learning_rate ∈ {0.03, 0.05, 0.1}, subsample ∈ {0.8, 1.0}
- **SVM:** C ∈ {0.1, 1, 10}, gamma ∈ {'scale', 0.1, 0.01}, kernel = 'rbf'

#### 6.3 — Stacking Configuration

```python
StackingClassifier(
    estimators=[
        ('rf',  RandomForest_tuned),    # Base Model 1
        ('xgb', XGBoost_tuned),         # Base Model 2
        ('svm', SVM_tuned)              # Base Model 3
    ],
    final_estimator=LogisticRegression(),  # Meta-Classifier
    cv=5,                    # Out-of-fold cross-validation
    stack_method='predict_proba'  # Pass class probabilities
)
```

**Key Design Choices:**
- **Out-of-fold training:** Prevents data leakage into meta-classifier
- **Predict_proba as meta-input:** Richer probabilistic signal than hard predictions
- **Logistic Regression meta-model:** Transparent, computationally efficient, avoids over-stacking

✅ Output: Hybrid CV ROC-AUC, Test ROC-AUC, Recall, F1-Score

✅ Visual: Before/After tuning comparison with hybrid reference line

---

### **Section 7: Model Optimization (Complete)**

Covered in Section 6 Step 1 and 2 above.

---

### **Section 8: Model Evaluation & Business Insights**

#### 8.1 — Evaluation Metrics

| Metric | Formula | Interpretation |
|---|---|---|
| **Accuracy** | (TP+TN) / Total | Overall correctness |
| **Precision** | TP / (TP+FP) | Of predicted depressed, how many truly depressed? |
| **Recall** | TP / (TP+FN) | Of actual depressed, how many detected? ★ Prioritized |
| **F1-Score** | 2×(P×R)/(P+R) | Harmonic mean; balances precision & recall |
| **ROC-AUC** | Area under ROC | Ranking ability across all thresholds |

#### 8.2 — Visual Evaluation

- **Confusion Matrices:** All 6 models side-by-side (TP, TN, FP, FN)
- **ROC Curves:** Superimposed for model comparison; hybrid highlighted
- **Precision-Recall Curves:** Useful under class imbalance
- **Classification Reports:** Per-class and aggregate metrics

#### 8.3 — Business Insights Dashboard

**Insight 1: Higher Social Media Use → Higher Depression Risk**
- Depressed teens use ~2.5 more hours/day on average

**Insight 2: Depressed Teens Sleep Less**
- Sleep deficit: ~1.5 hours vs non-depressed group
- Below recommended 8 hours

**Insight 3: All Mental Health Scores Elevated in Depressed Teens**
- Stress, Anxiety, Addiction levels significantly higher

**Insight 4: Depression Rate Rises with Social Media Usage**
- Low usage (≤2h): ~20% depression rate
- High usage (>5h): ~55% depression rate

#### 8.4 — Feature Importance (Hybrid Model)

Extracted from best base learner; ranked features show which behavioral indicators most influence depression prediction.

✅ Visual: Horizontal bar chart of feature importance

---

## 🎯 Key Findings & Recommendations

### Key Findings

1. **Daily social media duration** is a strong predictor; adolescents with >5 hours/day usage show 55% depression prevalence
2. **Sleep deprivation** correlates with poorer mental health across all indicators
3. **Stress, anxiety, and addiction scores** are substantially elevated in depressed cohort
4. **Academic performance** inversely correlates with depression risk
5. **Hybrid Stacking Ensemble** outperforms all individual baseline models in ROC-AUC and Recall

### Model Recommendation

**Deploy the Hybrid Stacking Ensemble as the primary screening model.**

- **Architecture:** Random Forest + XGBoost + SVM → Logistic Regression
- **Primary Metric:** Recall (minimize missed depression cases)
- **Output:** Continuous risk score (predict_proba) ranging 0–1
- **Recommended Threshold:** 0.35 (prioritizes sensitivity/recall for early intervention)

### Stakeholder Recommendations

| Stakeholder | Action |
|---|---|
| **Schools / Educators** | Prioritize counseling referral for students flagged as high-risk by the hybrid model |
| **Platform Developers** | Implement usage-friction interventions (bedtime reminders, screen-time caps) |
| **Healthcare Providers** | Use hybrid model probability score as preliminary triage aid in clinical workflows |
| **Parents / Guardians** | Monitor social media intensity and reinforce sleep routines |


---

## 🚀 How to Run

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
```

### Execution

1. Open `teen-mental-health-ml-analysis.ipynb` in Jupyter Lab or VS Code
2. Execute cells sequentially from top to bottom
3. All data preprocessing, visualization, and modeling occurs in-place

**Runtime:** ~10–15 minutes (depending on hyperparameter grid size)

---

## 📊 Visualization Summary

The notebook generates 30+ publication-quality visualizations:

### Data Exploration
- Age distribution & demographics (bar, donut, grouped bar)
- Social media usage patterns (histogram, KDE, violin, strip plots)
- Sleep & screen time behavior (box, scatter, heatmap, KDE)
- Mental health indicators (radar, KDE, grouped bar)
- Correlation matrix (lower-triangle heatmap)
- Depression deep dive (6-panel box plots, lollipop ranking)

### Model Performance
- Cross-validation results (CV scores by model)
- Before/After tuning comparison (grouped bar)
- Confusion matrices (6 models side-by-side heatmaps)
- ROC curves (superimposed, model comparison)
- Precision-Recall curves
- Feature importance (horizontal bar chart)

### Business Insights
- Social media hours vs depression (bar chart with insight annotation)
- Sleep deficit visualization (with recommended threshold)
- Mental health scores heatmap
- Depression prevalence by usage category (stacked visualization)

---

## 📖 References

- **Dataset Source:** [Kaggle – Teen Mental Health Dataset](https://www.kaggle.com/datasets/algozee/teenager-menthal-healy)
- **Stacking Ensemble:** Wolpert, D. H. (1992). "Stacked Generalization." Neural Networks, 5(2), 241–259
- **Scikit-learn Documentation:** [StackingClassifier](https://scikit-learn.org/stable/modules/ensemble.html#stacking)
- **XGBoost Documentation:** [XGBoost for Classification](https://xgboost.readthedocs.io/)

---

## ⚠️ Limitations & Future Work

### Limitations
- Research-grade dataset requires external validation before clinical deployment
- Self-reported mental health indicators may contain reporting bias
- Platform coverage limited to three categories (Instagram, TikTok, Both)
- Observational associations do not establish causality

### Future Work
- Validate pipeline on longitudinal, clinically-adjudicated data
- Incorporate SHAP explainability analysis on hybrid model
- Explore additional base learner diversity (Neural Network, additional GBM variant)
- Operationalize calibrated risk-scoring service with recall-optimized threshold policy
- Real-time monitoring and model drift detection in production environment

---

## 👤 Author

**Course:** BAN644 / BAN744 — Applied Machine Learning for Business Analytics with Python

**Last Updated:** May 2026

---

**License:** Apache 2.0 (Dataset) | Project Documentation: MIT

