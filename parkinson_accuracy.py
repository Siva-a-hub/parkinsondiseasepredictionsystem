# ===============================================
# Parkinson’s Disease Prediction - Model Accuracy (VS Code Version)
# ===============================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import zipfile
import os

# Step 1: Define zip file path
zip_path = os.path.join("dataset", "Dataset.zip")

# Step 2: List files inside zip and automatically pick the first data file
with zipfile.ZipFile(zip_path, 'r') as z:
    files_in_zip = z.namelist()
    print("Files inside the zip:")
    for f in files_in_zip:
        print(f)
    
    # Automatically select a file ending with .data or .csv
    data_filename = None
    for f in files_in_zip:
        if f.lower().endswith('.data') or f.lower().endswith('.csv'):
            data_filename = f
            break
    
    if data_filename is None:
        raise FileNotFoundError("No .data or .csv file found inside the zip.")
    
    print(f"\n✅ Using file: {data_filename}")
    
    # Load dataset into pandas
    with z.open(data_filename) as f:
        data = pd.read_csv(f)

# Step 3: Display basic info
print("\nDataset loaded successfully!")
print("Shape:", data.shape)
print("Columns:", list(data.columns))

# Step 4: Drop non-numeric column if present
if 'name' in data.columns:
    data = data.drop(['name'], axis=1)

# Step 5: Define features and target
X = data.drop(['status'], axis=1)
y = data['status']

# Step 6: Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 7: Train Random Forest Classifier
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 8: Predictions
y_pred = model.predict(X_test)

# Step 9: Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Model Accuracy: {accuracy * 100:.2f}%")

# Step 10: Confusion Matrix & Classification Report
cm = confusion_matrix(y_test, y_pred)
print("\n📊 Confusion Matrix:\n", cm)
print("\n📈 Classification Report:\n", classification_report(y_test, y_pred))

# Step 11: Plot Confusion Matrix Heatmap
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm')
plt.title('Confusion Matrix - Parkinson’s Disease Prediction')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# Step 12: Feature Importance Plot
importances = model.feature_importances_
feat_names = X.columns
feat_imp_df = pd.DataFrame({'Feature': feat_names, 'Importance': importances}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feat_imp_df, palette='viridis')
plt.title('Feature Importance - Random Forest')
plt.show()
