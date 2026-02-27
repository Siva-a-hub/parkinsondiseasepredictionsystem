# ===============================================
# Parkinson’s Disease Prediction - Full VS Code Version
# ===============================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt
import zipfile
import os

# ---------------------------
# Step 1: Load dataset from ZIP
# ---------------------------
zip_path = os.path.join("dataset", "Dataset.zip")

with zipfile.ZipFile(zip_path, 'r') as z:
    files_in_zip = z.namelist()
    print("Files inside the zip:")
    for f in files_in_zip:
        print(f)
    
    # Automatically select a .data or .csv file
    data_filename = None
    for f in files_in_zip:
        if f.lower().endswith('.data') or f.lower().endswith('.csv'):
            data_filename = f
            break
    
    if data_filename is None:
        raise FileNotFoundError("No .data or .csv file found inside the zip.")
    
    print(f"\n✅ Using file: {data_filename}")
    
    with z.open(data_filename) as f:
        data = pd.read_csv(f)

print("\nDataset loaded successfully!")
print("Shape:", data.shape)
print("Columns:", list(data.columns))

# ---------------------------
# Step 2: Preprocess dataset
# ---------------------------
if 'name' in data.columns:
    data = data.drop(['name'], axis=1)

X = data.drop(['status'], axis=1)
y = data['status']

# ---------------------------
# Step 3: Train-test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------
# Step 4: Train Random Forest
# ---------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ---------------------------
# Step 5: Predictions
# ---------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]  # For ROC curve

# ---------------------------
# Step 6: Model Evaluation
# ---------------------------
accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Model Accuracy: {accuracy * 100:.2f}%")

cm = confusion_matrix(y_test, y_pred)
print("\n📊 Confusion Matrix:\n", cm)
print("\n📈 Classification Report:\n", classification_report(y_test, y_pred))

# ---------------------------
# Step 7: Confusion Matrix Heatmap
# ---------------------------
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm')
plt.title('Confusion Matrix - Parkinson’s Disease Prediction')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# ---------------------------
# Step 8: Feature Importance
# ---------------------------
importances = model.feature_importances_
feat_names = X.columns
feat_imp_df = pd.DataFrame({'Feature': feat_names, 'Importance': importances}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feat_imp_df, palette='viridis')
plt.title('Feature Importance - Random Forest')
plt.show()

# ---------------------------
# Step 9: ROC Curve and AUC
# ---------------------------
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)
print(f"\n🎯 AUC Score: {auc_score:.4f}")

plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, color='blue', label=f'Random Forest (AUC = {auc_score:.4f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Parkinson’s Disease Prediction')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()
