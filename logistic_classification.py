# ============================================================
# Task 9: Classification with Logistic Regression
# AI & ML Internship – EduTech Solutions
# Dataset: Pima Indians Diabetes Dataset
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report, roc_curve, auc)
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

NAVY='#0D2B55'; ORANGE='#E87722'; GREEN='#27ae60'; RED='#e74c3c'; PURPLE='#8e44ad'

print("="*65)
print("  TASK 9: CLASSIFICATION WITH LOGISTIC REGRESSION")
print("  Dataset: Pima Indians Diabetes Dataset")
print("="*65)

# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD DATASET & EDA
# ─────────────────────────────────────────────────────────────
print("\n" + "─"*65)
print("STEP 1: LOAD DATASET & EXPLORATORY DATA ANALYSIS")
print("─"*65)

df = pd.read_csv('diabetes.csv')
print(f"\nShape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nData types:\n{df.dtypes.to_string()}")
print(f"\nStatistical Summary:\n{df.describe().round(2)}")

print(f"\nTarget Distribution (Outcome):\n{df['Outcome'].value_counts().to_string()}")
print(f"  → {(df['Outcome'].mean()*100):.1f}% positive (diabetic) cases — imbalanced dataset")

# Check for biologically impossible zeros (treated as missing)
zero_cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
print(f"\nBiologically-impossible zero values (= missing data):")
for col in zero_cols:
    n_zero = (df[col] == 0).sum()
    print(f"  {col:25s}: {n_zero:3d} ({n_zero/len(df)*100:.1f}%)")

# ─────────────────────────────────────────────────────────────
# STEP 2 — PREPROCESS DATA (handle "missing" zeros + scaling)
# ─────────────────────────────────────────────────────────────
print("\n" + "─"*65)
print("STEP 2: PREPROCESSING (Handle missing values + scaling)")
print("─"*65)

df_clean = df.copy()
for col in zero_cols:
    df_clean[col] = df_clean[col].replace(0, np.nan)
    median_val = df_clean[col].median()
    df_clean[col] = df_clean[col].fillna(median_val)
    print(f"  {col:25s}: filled {df[col].eq(0).sum()} zeros with median = {median_val:.1f}")

print(f"\nMissing values after imputation: {df_clean.isnull().sum().sum()}")

# Features and target
X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']

# ─────────────────────────────────────────────────────────────
# STEP 3 — TRAIN-TEST SPLIT (80/20)
# ─────────────────────────────────────────────────────────────
print("\n" + "─"*65)
print("STEP 3: TRAIN-TEST SPLIT (80/20, stratified)")
print("─"*65)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining set: {len(X_train)} samples ({len(X_train)/len(df)*100:.0f}%)")
print(f"Test set    : {len(X_test)} samples ({len(X_test)/len(df)*100:.0f}%)")
print(f"\nTrain class balance:\n{y_train.value_counts(normalize=True).round(3).to_string()}")
print(f"\nTest class balance:\n{y_test.value_counts(normalize=True).round(3).to_string()}")

# Scaling — important for Logistic Regression (gradient-based optimization)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print("\n✅ StandardScaler applied — fit on train only (no data leakage).")

# ─────────────────────────────────────────────────────────────
# STEP 4 — TRAIN LOGISTIC REGRESSION
# ─────────────────────────────────────────────────────────────
print("\n" + "─"*65)
print("STEP 4: TRAIN LOGISTIC REGRESSION MODEL")
print("─"*65)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_sc, y_train)
print("\n✅ Model trained successfully.")
print(f"  Intercept (b0) = {model.intercept_[0]:.4f}")

coef_df = pd.DataFrame({'feature': X.columns, 'coefficient': model.coef_[0]})
coef_df['abs_coef'] = coef_df['coefficient'].abs()
coef_df = coef_df.sort_values('abs_coef', ascending=False)
print(f"\nFeature Coefficients (sorted by importance):\n{coef_df[['feature','coefficient']].to_string(index=False)}")

# ─────────────────────────────────────────────────────────────
# STEP 5 — PREDICT & EVALUATE
# ─────────────────────────────────────────────────────────────
print("\n" + "─"*65)
print("STEP 5: PREDICT & EVALUATE (Accuracy, F1-score)")
print("─"*65)

y_pred      = model.predict(X_test_sc)
y_pred_prob = model.predict_proba(X_test_sc)[:, 1]

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)
cm        = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)

print(f"""
  Accuracy   = {accuracy:.4f}  ({accuracy*100:.1f}%)
  Precision  = {precision:.4f}
  Recall     = {recall:.4f}
  F1-Score   = {f1:.4f}
  ROC AUC    = {roc_auc:.4f}
""")
print(classification_report(y_test, y_pred,
      target_names=['No Diabetes (0)', 'Diabetes (1)']))

print(f"Confusion Matrix:\n  TN={tn}  FP={fp}\n  FN={fn}  TP={tp}")

# ─────────────────────────────────────────────────────────────
# STEP 6 — VISUALIZATIONS
# ─────────────────────────────────────────────────────────────
print("\n" + "─"*65)
print("STEP 6: VISUALIZATIONS")
print("─"*65)

# ── FIG 1: EDA + Confusion Matrix dashboard ──
fig = plt.figure(figsize=(20, 14))
fig.suptitle("Task 9 — Classification with Logistic Regression\nPima Indians Diabetes Dataset",
             fontsize=15, fontweight='bold')

# 1. Target distribution
ax1 = fig.add_subplot(2, 3, 1)
counts = df['Outcome'].value_counts()
ax1.pie(counts.values, labels=['No Diabetes (0)','Diabetes (1)'],
        colors=[NAVY, ORANGE], autopct='%1.1f%%', startangle=90,
        wedgeprops={'edgecolor':'white','linewidth':2})
ax1.set_title("Target Distribution\n(Class Imbalance)", fontweight='bold')

# 2. Confusion Matrix
ax2 = fig.add_subplot(2, 3, 2)
annot = np.array([[f'TN\n{tn}', f'FP\n{fp}'], [f'FN\n{fn}', f'TP\n{tp}']])
sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', ax=ax2,
            xticklabels=['Pred: No Diabetes','Pred: Diabetes'],
            yticklabels=['Actual: No Diabetes','Actual: Diabetes'],
            linewidths=2, linecolor='white', annot_kws={'size':12,'weight':'bold'})
ax2.set_title("Confusion Matrix", fontweight='bold')

# 3. Metrics bar
ax3 = fig.add_subplot(2, 3, 3)
mvals = [accuracy, precision, recall, f1]
bars = ax3.bar(['Accuracy','Precision','Recall','F1'], mvals,
               color=[NAVY, ORANGE, GREEN, RED], edgecolor='white', lw=1.5)
ax3.set_ylim(0, 1.15)
ax3.axhline(0.8, color='gray', ls='--', alpha=0.5, label='0.8 line')
ax3.set_title("Evaluation Metrics", fontweight='bold')
for b,v in zip(bars, mvals):
    ax3.text(b.get_x()+b.get_width()/2, b.get_height()+0.02, f'{v:.3f}',
             ha='center', fontweight='bold', fontsize=11)
ax3.legend()

# 4. ROC Curve
ax4 = fig.add_subplot(2, 3, 4)
ax4.plot(fpr, tpr, color=NAVY, lw=2.5, label=f'AUC = {roc_auc:.3f}')
ax4.plot([0,1],[0,1], 'gray', ls='--', lw=1.5, label='Random Classifier')
ax4.fill_between(fpr, tpr, alpha=0.1, color=NAVY)
ax4.set_xlabel("False Positive Rate"); ax4.set_ylabel("True Positive Rate")
ax4.set_title("ROC Curve", fontweight='bold')
ax4.legend()

# 5. Feature coefficients
ax5 = fig.add_subplot(2, 3, 5)
cplot = coef_df.sort_values('coefficient')
colors_bar = [RED if c<0 else GREEN for c in cplot['coefficient']]
ax5.barh(cplot['feature'], cplot['coefficient'], color=colors_bar, edgecolor='white')
ax5.axvline(0, color='black', lw=0.8)
ax5.set_title("Feature Coefficients\n(Standardized)", fontweight='bold')
import matplotlib.patches as mpatches
ax5.legend(handles=[mpatches.Patch(color=GREEN,label='↑ Diabetes Risk'),
                    mpatches.Patch(color=RED,label='↓ Diabetes Risk')], fontsize=8)

# 6. Predicted probability distribution
ax6 = fig.add_subplot(2, 3, 6)
ax6.hist(y_pred_prob[y_test==0], bins=20, alpha=0.6, color=NAVY, label='Actual: No Diabetes', edgecolor='white')
ax6.hist(y_pred_prob[y_test==1], bins=20, alpha=0.6, color=ORANGE, label='Actual: Diabetes', edgecolor='white')
ax6.axvline(0.5, color=RED, ls='--', lw=2, label='Decision Boundary (0.5)')
ax6.set_xlabel("Predicted Probability of Diabetes"); ax6.set_ylabel("Count")
ax6.set_title("Predicted Probability Distribution\n(Sigmoid Output)", fontweight='bold')
ax6.legend(fontsize=8)

plt.tight_layout()
plt.savefig('classification_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: classification_dashboard.png")

# ── FIG 2: EDA — feature distributions by outcome ──
fig2, axes = plt.subplots(2, 4, figsize=(20, 9))
fig2.suptitle("Figure 2 — Feature Distributions by Outcome (EDA)\nPima Indians Diabetes Dataset",
              fontsize=14, fontweight='bold')
for ax, col in zip(axes.flat, X.columns):
    sns.kdeplot(df_clean[df_clean['Outcome']==0][col], ax=ax, color=NAVY, label='No Diabetes', fill=True, alpha=0.4)
    sns.kdeplot(df_clean[df_clean['Outcome']==1][col], ax=ax, color=ORANGE, label='Diabetes', fill=True, alpha=0.4)
    ax.set_title(col, fontweight='bold', fontsize=10)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig('eda_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: eda_feature_distributions.png")

# ── FIG 3: Decision boundary (2D PCA projection) ──
print("[INFO] Generating decision boundary visualization (2D PCA)...")
pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_sc)
X_test_pca  = pca.transform(X_test_sc)

# Train a 2D logistic regression for visualization purposes only
model_2d = LogisticRegression(max_iter=1000, random_state=42)
model_2d.fit(X_train_pca, y_train)

xx, yy = np.meshgrid(
    np.linspace(X_train_pca[:,0].min()-1, X_train_pca[:,0].max()+1, 300),
    np.linspace(X_train_pca[:,1].min()-1, X_train_pca[:,1].max()+1, 300))
Z = model_2d.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:,1].reshape(xx.shape)

fig3, ax = plt.subplots(figsize=(10, 8))
cf = ax.contourf(xx, yy, Z, levels=20, cmap='RdYlBu_r', alpha=0.6)
ax.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2.5, linestyles='--')
scatter = ax.scatter(X_train_pca[:,0], X_train_pca[:,1], c=y_train,
                     cmap='RdYlBu_r', edgecolors='white', linewidth=0.6, s=40)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
ax.set_title("Logistic Regression Decision Boundary\n(2D PCA Projection — black dashed line = boundary)",
             fontweight='bold', fontsize=12)
plt.colorbar(cf, ax=ax, label='P(Diabetes)')
plt.tight_layout()
plt.savefig('decision_boundary.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: decision_boundary.png")

# ─────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────
print(f"""
{'='*65}
FINAL SUMMARY
{'='*65}
Dataset       : Pima Indians Diabetes (768 records, 8 features)
Target        : Outcome (0=No Diabetes, 1=Diabetes) — {df['Outcome'].mean()*100:.1f}% positive

Pipeline:
  ✅ EDA performed — class imbalance & biologically-impossible zeros found
  ✅ Preprocessing — zeros in 5 columns replaced with median
  ✅ Train-Test Split — 80/20 stratified
  ✅ StandardScaler — fit on train only
  ✅ Logistic Regression trained (max_iter=1000)

Results:
  Accuracy  = {accuracy:.4f}
  Precision = {precision:.4f}
  Recall    = {recall:.4f}
  F1-Score  = {f1:.4f}
  ROC AUC   = {roc_auc:.4f}

Top predictive features: {', '.join(coef_df['feature'].head(3).tolist())}
{'='*65}
✅ Task 9 Complete!
""")
