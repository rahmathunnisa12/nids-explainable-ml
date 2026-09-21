import pandas as pd
import joblib
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix

print("Loading multiclass datasets...")

# Load datasets
train = pd.read_csv("data/processed/multiclass_training.csv")
test = pd.read_csv("data/processed/multiclass_testing.csv")

print("Training shape:", train.shape)
print("Testing shape :", test.shape)

# Separate features and target
X_train = train.drop(columns=["attack_cat", "label"])
y_train = train["attack_cat"]

X_test = test.drop(columns=["attack_cat", "label"])
y_test = test["attack_cat"]

# Convert categorical columns using one-hot encoding
categorical_columns = ["proto", "service", "state"]

X_train = pd.get_dummies(
    X_train,
    columns=categorical_columns
)

X_test = pd.get_dummies(
    X_test,
    columns=categorical_columns
)

# Make sure train and test have exactly the same columns
X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)

print("\nFeature shapes:")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)

print("\nTraining Random Forest Multiclass model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("Training completed!")

# Prediction
print("\nMaking predictions...")

y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)
recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)
f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\n===== MULTICLASS RANDOM FOREST RESULTS =====")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\n===== CLASSIFICATION REPORT =====")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))

# Save model
os.makedirs("models", exist_ok=True)

model_file = "models/random_forest_multiclass.pkl"

joblib.dump(model, model_file)

print("\nModel saved:")
print(model_file)

print("\nMulticlass Random Forest completed successfully!")