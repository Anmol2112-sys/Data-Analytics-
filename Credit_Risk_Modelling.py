import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
import shap
import matplotlib.pyplot as plt

# STEP 1: Load your dataset
# Replace this with your own dataset
# Example dummy dataset
from sklearn.datasets import make_classification
X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                           n_redundant=2, n_classes=2, weights=[0.7, 0.3],
                           random_state=42)

# Convert to DataFrame
feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
X = pd.DataFrame(X, columns=feature_names)

# STEP 2: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.3,
                                                    random_state=42,
                                                    stratify=y)

# STEP 3: Scale features (optional but recommended)
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

# STEP 4: Handle imbalance with SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

# STEP 5: Convert back to DataFrame to preserve column names
X_train_res = pd.DataFrame(X_train_res, columns=X_train.columns)

# STEP 6: Train models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

for name, model in models.items():
    model.fit(X_train_res, y_train_res)
    y_pred = model.predict(X_test_scaled)
    print(f"\n{name} Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print(f"{name} Classification Report:\n", classification_report(y_test, y_pred))

# STEP 7: Explain Random Forest using SHAP
print("\nGenerating SHAP plot for Random Forest...")
rf_model = models["Random Forest"]

# Use shap.Explainer (safe version for any SHAP version)
explainer = shap.Explainer(rf_model, X_train_res)
shap_values = explainer(X_test_scaled)

# Plot
shap.summary_plot(shap_values.values, X_test_scaled, show=False)
plt.tight_layout()
plt.show()
