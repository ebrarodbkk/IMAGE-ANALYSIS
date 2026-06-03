import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# 1. Data Loading
file_path = r"c:\Users\HP\OneDrive\Desktop\BBL 588E- IMAGE ANALYSIS\TERM PROJECT\CODES\uav_smoke_features_FINAL.csv"
df = pd.read_csv(file_path)

# 2. Features and Labels (6-D Feature Vector)
features = ['edge_density', 'edge_std', 'contrast', 'homogeneity', 'energy', 'correlation']
X = df[features]
y = df['label']

# Stratified split to maintain class balance across train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Model 1: Random Forest
print("\n Training Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

# 4. Model 2: Support Vector Machine (Grid Search Optimization)
print(" Initiating SVM Grid Search Optimization (This process may take a few minutes)...")
param_grid = {'C': [0.1, 1, 10], 'gamma': [1, 0.1, 0.01], 'kernel': ['rbf']}
grid = GridSearchCV(SVC(probability=True), param_grid, refit=True, verbose=0, cv=3)
grid.fit(X_train, y_train)
svm_model = grid.best_estimator_
svm_preds = svm_model.predict(X_test)

# --- PRINT PERFORMANCE REPORTS TO THE TERMINAL ---
print("\n" + "="*40)
print("RANDOM FOREST PERFORMANCE REPORT")
print(classification_report(y_test, rf_preds, target_names=['Smoke', 'Forest', 'Challenging']))

print("\n" + "="*40)
print(f"SVM PERFORMANCE REPORT (Best Hyperparameters: {grid.best_params_})")
print(classification_report(y_test, svm_preds, target_names=['Smoke', 'Forest', 'Challenging']))

# --- VISUAL COMPARATIVE ANALYSIS FOR THE REPORT (Confusion Matrices) ---
fig, ax = plt.subplots(1, 2, figsize=(16, 6))

# Random Forest Confusion Matrix Heatmap
sns.heatmap(confusion_matrix(y_test, rf_preds), annot=True, fmt='d', cmap='Blues', ax=ax[0],
            xticklabels=['Smoke', 'Forest', 'Challenging'], yticklabels=['Smoke', 'Forest', 'Challenging'])
ax[0].set_title('Confusion Matrix: Random Forest', fontsize=14)
ax[0].set_xlabel('Predicted Label')
ax[0].set_ylabel('True Label')

# SVM Confusion Matrix Heatmap
sns.heatmap(confusion_matrix(y_test, svm_preds), annot=True, fmt='d', cmap='Reds', ax=ax[1],
            xticklabels=['Smoke', 'Forest', 'Challenging'], yticklabels=['Smoke', 'Forest', 'Challenging'])
ax[1].set_title(f'Confusion Matrix: SVM\n(C={grid.best_params_["C"]}, Gamma={grid.best_params_["gamma"]})', fontsize=12)
ax[1].set_xlabel('Predicted Label')
ax[1].set_ylabel('True Label')

plt.tight_layout()
plt.savefig('comparative_model_performance.png', dpi=300)
print("\n Comparative performance visualization saved successfully as 'comparative_model_performance.png'.")
plt.show()
