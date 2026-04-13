# 🎯 PlaceAI — Student Placement Predictor

A machine learning project that predicts student placement probability using **Logistic Regression** and performs **Skill Gap Analysis** via **KMeans Clustering**.

---

## 📁 Project Structure

```
student_placement_predictor/
├── index.html            ← Interactive UI (open in browser)
├── placement_model.py    ← Full ML backend (run in Colab/local)
├── students_dataset.csv  ← Your dataset (add here)
└── README.md             ← This file
```

---

## 🚀 Quick Start

### Option A — Interactive UI (No Python needed)
1. Open `index.html` in any browser
2. Adjust sliders and skill chips
3. Click **Run Prediction Model**

### Option B — Python / Google Colab
1. Upload `placement_model.py` and your `students_dataset.csv` to Colab
2. Run: `!pip install pandas scikit-learn`
3. Run all cells

---

## 📊 Dataset Format

Your CSV must include these columns:

| Column        | Type  | Range     |
|---------------|-------|-----------|
| CGPA          | float | 0–10      |
| Python        | int   | 0–3       |
| Java          | int   | 0–3       |
| DSA           | int   | 0–3       |
| Projects      | int   | 0–10      |
| Internship    | int   | 0–2       |
| Communication | int   | 0–10      |
| Aptitude      | int   | 0–100     |
| **Placed**    | int   | **0 or 1**|

> If no CSV is found, the script auto-generates synthetic demo data.

---

## 🧠 ML Pipeline

```
Raw Data → StandardScaler → Train/Test Split (80/20)
                                    ↓
                          Logistic Regression
                                    ↓
                    Accuracy + F1 Score Evaluation
                                    ↓
                   KMeans Clustering (k=3 clusters)
                                    ↓
                Best Cluster → Skill Gap Comparison
```

---

## 📈 Output

- **Placement Probability** (0–100%)
- **Placed / Not Placed** label
- **Skill Gap List** vs top-cluster average
- **Cluster Assignment** (A / B / C tier)

---

## 🛠 Tech Stack

- Python 3.x
- pandas, NumPy
- scikit-learn (LogisticRegression, KMeans, StandardScaler)
- HTML5 / CSS3 / Vanilla JS (UI)
- Google Colab compatible
