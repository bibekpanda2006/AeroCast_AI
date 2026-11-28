
import joblib
from pathlib import Path

MODEL_PATH = Path("models/hybrid_residual_model.pkl")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

artifact = joblib.load(MODEL_PATH)

print("\n========== AEROCAST AI MODEL INSPECTION ==========\n")

if isinstance(artifact, dict):
    print("Artifact keys:")
    for key, value in artifact.items():
        print(f"  {key}: {type(value).__name__}")
else:
    print("Artifact type:", type(artifact).__name__)

model = None
feature_names = None

if isinstance(artifact, dict):
    feature_names = artifact.get("feature_columns")

    for key, value in artifact.items():
        if hasattr(value, "feature_importances_"):
            model = value
            print(f"\nModel found under key: {key}")
            break
else:
    if hasattr(artifact, "feature_importances_"):
        model = artifact

if model is None:
    raise ValueError(
        "Could not locate a model with feature_importances_. "
        "Share the artifact keys printed above."
    )

importances = model.feature_importances_

if feature_names is None:
    feature_names = getattr(model, "feature_names_in_", None)

if feature_names is None:
    feature_names = [
        f"Feature_{i}" for i in range(len(importances))
    ]

if len(feature_names) != len(importances):
    raise ValueError("Feature names and importance counts do not match.")

results = sorted(
    zip(feature_names, importances),
    key=lambda item: item[1],
    reverse=True
)

print("\nGLOBAL FEATURE IMPORTANCE")
print("-" * 45)

for name, importance in results:
    print(f"{name:25s} {importance:.6f}")

print("\nTotal features:", len(results))
print("\nInspection completed.")
