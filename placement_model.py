# ==============================
# Student Placement Predictor
# ML Backend — Colab / Local
# ==============================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler

# ── STEP 1: LOAD DATASET ────────────────────────────────────────────────────
# In Colab: upload your CSV and update the path below
DATA_PATH = "students_dataset.csv"

try:
    data = pd.read_csv(DATA_PATH)
    print("✅ Dataset loaded successfully")
    print(f"   Shape: {data.shape}")
    print("\n📋 Preview:\n")
    print(data.head())
except FileNotFoundError:
    print(f"⚠️  File '{DATA_PATH}' not found. Generating synthetic demo data...\n")
    np.random.seed(42)
    n = 300
    data = pd.DataFrame({
        "CGPA":          np.round(np.random.uniform(5.0, 10.0, n), 1),
        "Python":        np.random.randint(0, 4, n),
        "Java":          np.random.randint(0, 4, n),
        "DSA":           np.random.randint(0, 4, n),
        "Projects":      np.random.randint(0, 8, n),
        "Internship":    np.random.randint(0, 3, n),
        "Communication": np.random.randint(3, 11, n),
        "Aptitude":      np.random.randint(40, 101, n),
    })
    # Derive label: placed if weighted score > threshold
    score = (
        data["CGPA"] * 0.75 +
        data["Python"] * 0.65 +
        data["DSA"] * 0.60 +
        data["Internship"] * 0.80 +
        data["Projects"] * 0.65 +
        data["Aptitude"] * 0.025
    )
    data["Placed"] = (score > score.median()).astype(int)
    print("✅ Synthetic dataset generated")
    print(f"   Placement rate: {data['Placed'].mean():.1%}\n")

# ── STEP 2: PREPROCESSING ───────────────────────────────────────────────────
X = data.drop("Placed", axis=1)
y = data["Placed"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"✅ Train: {len(X_train)} samples | Test: {len(X_test)} samples\n")

# ── STEP 3: TRAIN MODEL ──────────────────────────────────────────────────────
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
print("✅ Logistic Regression model trained\n")

# ── STEP 4: EVALUATION ──────────────────────────────────────────────────────
y_pred = model.predict(X_test)

print("=" * 50)
print("📊 MODEL EVALUATION")
print("=" * 50)
print(f"  Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"  F1 Score  : {f1_score(y_test, y_pred):.4f}")
print("\n  Classification Report:")
print(classification_report(y_test, y_pred))

# ── STEP 5: PREDICTION FUNCTION ─────────────────────────────────────────────
def predict_student(student_data: dict) -> tuple:
    """
    Predict placement for a single student.

    Args:
        student_data (dict): Feature values with keys matching dataset columns.

    Returns:
        (probability, placed_label): float in [0,1] and int (0 or 1)
    """
    student_df = pd.DataFrame([student_data])
    student_scaled = scaler.transform(student_df)
    prob   = model.predict_proba(student_scaled)[0][1]
    result = model.predict(student_scaled)[0]

    print("\n" + "=" * 50)
    print("🎯 PLACEMENT PREDICTION")
    print("=" * 50)
    print(f"  Probability : {prob * 100:.2f}%")
    print(f"  Placed      : {'✅ YES' if result == 1 else '❌ NO'}")
    return prob, result

# ── STEP 6: SKILL GAP ANALYZER ──────────────────────────────────────────────
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
data["Cluster"] = kmeans.fit_predict(X_scaled)

cluster_scores = data.groupby("Cluster")["Placed"].mean()
best_cluster   = cluster_scores.idxmax()

print("\n" + "=" * 50)
print("🧠 CLUSTER ANALYSIS (KMeans, k=3)")
print("=" * 50)
print(f"  Cluster Placement Rates:\n{cluster_scores.round(3)}")
print(f"\n  Best Cluster (Top Students): Cluster {best_cluster}")

def find_skill_gap(student_data: dict) -> list:
    """
    Compare student to the best cluster's average profile.

    Returns:
        List of feature names where the student falls below the ideal.
    """
    student_series = pd.Series(student_data)
    ideal_profile  = (
        data[data["Cluster"] == best_cluster]
        .drop(["Placed", "Cluster"], axis=1)
        .mean()
    )
    gaps = [col for col in student_series.index if student_series[col] < ideal_profile[col]]
    return gaps

# ── STEP 7: TEST EXAMPLE ─────────────────────────────────────────────────────
new_student = {
    "CGPA":          7.5,
    "Python":        1,
    "Java":          0,
    "DSA":           0,
    "Projects":      2,
    "Internship":    0,
    "Communication": 6,
    "Aptitude":      70,
}

predict_student(new_student)
gaps = find_skill_gap(new_student)

print("\n" + "=" * 50)
print("🔍 SKILL GAP REPORT")
print("=" * 50)
if gaps:
    print("  Areas to improve (below top-cluster average):")
    for g in gaps:
        print(f"    - {g}")
else:
    print("  ✅ No significant skill gaps detected!")

print("\n" + "=" * 50)
print("✅ Pipeline complete. Model ready for deployment.")
print("=" * 50)
