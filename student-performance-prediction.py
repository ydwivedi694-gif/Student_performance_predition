# ============================================================
#   Student Performance Prediction - Complete ML Project
#   Tech Stack: Python, scikit-learn, Pandas, Matplotlib, Seaborn
# ============================================================

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# STEP 1: CREATE SAMPLE DATASET
# (Replace this with: df = pd.read_csv('data/student-mat.csv', sep=';'))
# ─────────────────────────────────────────────

def create_sample_dataset():
    """Generate a synthetic student dataset for demonstration."""
    np.random.seed(42)
    n = 395

    data = {
        'age':          np.random.randint(15, 22, n),
        'studytime':    np.random.randint(1, 5, n),
        'failures':     np.random.randint(0, 4, n),
        'absences':     np.random.randint(0, 30, n),
        'G1':           np.random.randint(5, 20, n),
        'G2':           np.random.randint(5, 20, n),
        'sex':          np.random.choice(['M', 'F'], n),
        'address':      np.random.choice(['U', 'R'], n),
        'Pstatus':      np.random.choice(['T', 'A'], n),
        'Medu':         np.random.randint(0, 5, n),
        'Fedu':         np.random.randint(0, 5, n),
        'traveltime':   np.random.randint(1, 5, n),
        'freetime':     np.random.randint(1, 5, n),
        'goout':        np.random.randint(1, 5, n),
        'health':       np.random.randint(1, 5, n),
        'internet':     np.random.choice(['yes', 'no'], n),
        'romantic':     np.random.choice(['yes', 'no'], n),
    }

    df = pd.DataFrame(data)

    # Simulate G3 based on key features
    df['G3'] = (
        0.4 * df['G1'] +
        0.4 * df['G2'] +
        0.5 * df['studytime'] -
        1.0 * df['failures'] -
        0.05 * df['absences'] +
        np.random.normal(0, 1.5, n)
    ).clip(0, 20).round().astype(int)

    return df


# ─────────────────────────────────────────────
# STEP 2: LOAD & EXPLORE DATA
# ─────────────────────────────────────────────

def load_and_explore(df):
    print("\n" + "="*55)
    print("  STEP 2: DATA EXPLORATION")
    print("="*55)
    print(f"\n📊 Dataset Shape   : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"🔍 Missing Values  : {df.isnull().sum().sum()}")
    print(f"🎯 Target (G3) Range: {df['G3'].min()} – {df['G3'].max()}")
    print(f"\n📋 First 5 Rows:\n{df.head()}")
    print(f"\n📈 Summary Statistics:\n{df.describe().round(2)}")


# ─────────────────────────────────────────────
# STEP 3: VISUALIZATIONS
# ─────────────────────────────────────────────

def visualize(df):
    print("\n" + "="*55)
    print("  STEP 3: VISUALIZATIONS")
    print("="*55)

    os.makedirs("plots", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Student Performance - EDA", fontsize=16, fontweight='bold')

    # 1. Grade distribution
    axes[0, 0].hist(df['G3'], bins=20, color='steelblue', edgecolor='white')
    axes[0, 0].set_title('Final Grade (G3) Distribution')
    axes[0, 0].set_xlabel('Grade')
    axes[0, 0].set_ylabel('Count')

    # 2. Study time vs Grade
    df.groupby('studytime')['G3'].mean().plot(
        kind='bar', ax=axes[0, 1], color='coral', edgecolor='white'
    )
    axes[0, 1].set_title('Avg Final Grade by Study Time')
    axes[0, 1].set_xlabel('Study Time (1=Low, 4=High)')
    axes[0, 1].set_ylabel('Avg Grade')
    axes[0, 1].tick_params(axis='x', rotation=0)

    # 3. Failures vs Grade
    df.groupby('failures')['G3'].mean().plot(
        kind='bar', ax=axes[1, 0], color='salmon', edgecolor='white'
    )
    axes[1, 0].set_title('Avg Final Grade by Past Failures')
    axes[1, 0].set_xlabel('Number of Failures')
    axes[1, 0].set_ylabel('Avg Grade')
    axes[1, 0].tick_params(axis='x', rotation=0)

    # 4. G1 vs G3 scatter
    axes[1, 1].scatter(df['G1'], df['G3'], alpha=0.5, color='mediumseagreen')
    axes[1, 1].set_title('G1 (Period 1) vs G3 (Final Grade)')
    axes[1, 1].set_xlabel('G1')
    axes[1, 1].set_ylabel('G3')

    plt.tight_layout()
    plt.savefig("plots/eda_plots.png", dpi=150)
    plt.show()
    print("✅ EDA plots saved → plots/eda_plots.png")

    # Correlation heatmap (numeric only)
    num_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(12, 8))
    sns.heatmap(num_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
    plt.title('Correlation Heatmap', fontsize=14)
    plt.tight_layout()
    plt.savefig("plots/correlation_heatmap.png", dpi=150)
    plt.show()
    print("✅ Heatmap saved     → plots/correlation_heatmap.png")


# ─────────────────────────────────────────────
# STEP 4: PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df):
    print("\n" + "="*55)
    print("  STEP 4: PREPROCESSING")
    print("="*55)

    df = df.copy()

    # Encode categorical columns
    le = LabelEncoder()
    cat_cols = df.select_dtypes(include='object').columns
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])
    print(f"✅ Encoded {len(cat_cols)} categorical columns: {list(cat_cols)}")

    # Binary target: Pass (G3 >= 10) = 1, Fail = 0
    df['pass'] = (df['G3'] >= 10).astype(int)
    pass_rate = df['pass'].mean() * 100
    print(f"✅ Target created   → Pass Rate: {pass_rate:.1f}%")

    X = df.drop(['G3', 'pass'], axis=1)
    y = df['pass']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    print(f"✅ Train size: {X_train_sc.shape} | Test size: {X_test_sc.shape}")
    return X_train_sc, X_test_sc, y_train, y_test, scaler, X.columns.tolist()


# ─────────────────────────────────────────────
# STEP 5: TRAIN MULTIPLE MODELS
# ─────────────────────────────────────────────

def train_models(X_train, X_test, y_train, y_test):
    print("\n" + "="*55)
    print("  STEP 5: MODEL TRAINING & COMPARISON")
    print("="*55)

    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree":       DecisionTreeClassifier(random_state=42),
        "Random Forest":       RandomForestClassifier(random_state=42),
        "KNN":                 KNeighborsClassifier(),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        cv  = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy').mean()
        results[name] = {'accuracy': acc, 'cv_score': cv}
        print(f"  {name:<22} → Test Acc: {acc:.2%}  |  CV Acc: {cv:.2%}")

    # Bar chart comparison
    names  = list(results.keys())
    accs   = [results[n]['accuracy'] for n in names]
    cvs    = [results[n]['cv_score']  for n in names]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width/2, accs, width, label='Test Accuracy', color='steelblue')
    ax.bar(x + width/2, cvs,  width, label='CV Accuracy',   color='coral')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylim(0.5, 1.0)
    ax.set_title('Model Comparison')
    ax.set_ylabel('Accuracy')
    ax.legend()
    plt.tight_layout()
    plt.savefig("plots/model_comparison.png", dpi=150)
    plt.show()
    print("✅ Comparison chart saved → plots/model_comparison.png")

    best_name = max(results, key=lambda n: results[n]['accuracy'])
    print(f"\n🏆 Best Model: {best_name} ({results[best_name]['accuracy']:.2%})")
    return models[best_name]


# ─────────────────────────────────────────────
# STEP 6: HYPERPARAMETER TUNING
# ─────────────────────────────────────────────

def tune_model(X_train, y_train):
    print("\n" + "="*55)
    print("  STEP 6: HYPERPARAMETER TUNING (GridSearchCV)")
    print("="*55)

    param_grid = {
        'n_estimators':    [50, 100, 200],
        'max_depth':       [None, 5, 10],
        'min_samples_split': [2, 5],
    }

    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=0
    )
    grid.fit(X_train, y_train)

    print(f"✅ Best Parameters : {grid.best_params_}")
    print(f"✅ Best CV Accuracy: {grid.best_score_:.2%}")
    return grid.best_estimator_


# ─────────────────────────────────────────────
# STEP 7: FINAL EVALUATION
# ─────────────────────────────────────────────

def evaluate(model, X_test, y_test, feature_names):
    print("\n" + "="*55)
    print("  STEP 7: FINAL MODEL EVALUATION")
    print("="*55)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n✅ Final Test Accuracy : {acc:.2%}")
    print(f"\n📋 Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=['Fail', 'Pass']))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=['Fail', 'Pass'],
        cmap='Blues', ax=axes[0]
    )
    axes[0].set_title('Confusion Matrix')

    # Feature Importance
    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances.nlargest(10).sort_values().plot(
        kind='barh', ax=axes[1], color='steelblue'
    )
    axes[1].set_title('Top 10 Feature Importances')
    axes[1].set_xlabel('Importance Score')

    plt.tight_layout()
    plt.savefig("plots/evaluation.png", dpi=150)
    plt.show()
    print("✅ Evaluation plots saved → plots/evaluation.png")

    return acc


# ─────────────────────────────────────────────
# STEP 8: SAVE MODEL
# ─────────────────────────────────────────────

def save_model(model, scaler):
    print("\n" + "="*55)
    print("  STEP 8: SAVE MODEL")
    print("="*55)

    os.makedirs("model", exist_ok=True)
    with open("model/model.pkl",  'wb') as f: pickle.dump(model,  f)
    with open("model/scaler.pkl", 'wb') as f: pickle.dump(scaler, f)
    print("✅ model.pkl  saved → model/model.pkl")
    print("✅ scaler.pkl saved → model/scaler.pkl")


# ─────────────────────────────────────────────
# STEP 9: PREDICT ON NEW STUDENT
# ─────────────────────────────────────────────

def predict_new_student():
    print("\n" + "="*55)
    print("  STEP 9: PREDICT NEW STUDENT")
    print("="*55)

    with open("model/model.pkl",  'rb') as f: model  = pickle.load(f)
    with open("model/scaler.pkl", 'rb') as f: scaler = pickle.load(f)

    # Sample new student data (must match training feature order)
    new_student = np.array([[
        17,   # age
        3,    # studytime (3 = 2–5 hrs/week)
        0,    # failures
        4,    # absences
        12,   # G1
        13,   # G2
        0,    # sex (0=F)
        1,    # address (1=U)
        1,    # Pstatus (1=T)
        3,    # Medu
        2,    # Fedu
        1,    # traveltime
        3,    # freetime
        2,    # goout
        4,    # health
        1,    # internet (1=yes)
        0,    # romantic (0=no)
    ]])

    new_scaled  = scaler.transform(new_student)
    prediction  = model.predict(new_scaled)[0]
    probability = model.predict_proba(new_scaled)[0]

    result = "✅ PASS" if prediction == 1 else "❌ FAIL"
    print(f"\n  Prediction  : {result}")
    print(f"  Probability → Fail: {probability[0]:.2%}  |  Pass: {probability[1]:.2%}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "╔" + "═"*53 + "╗")
    print("║   STUDENT PERFORMANCE PREDICTION - ML PROJECT   ║")
    print("╚" + "═"*53 + "╝")

    # 1. Load data
    print("\n📂 STEP 1: Loading Dataset...")
    df = create_sample_dataset()
    # ── To use real Kaggle data, replace above line with: ──
    # df = pd.read_csv('data/student-mat.csv', sep=';')

    # 2. Explore
    load_and_explore(df)

    # 3. Visualize
    visualize(df)

    # 4. Preprocess
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)

    # 5. Compare models
    best_model = train_models(X_train, X_test, y_train, y_test)

    # 6. Tune best model
    tuned_model = tune_model(X_train, y_train)

    # 7. Evaluate
    evaluate(tuned_model, X_test, y_test, feature_names)

    # 8. Save
    save_model(tuned_model, scaler)

    # 9. Predict
    predict_new_student()

    print("\n" + "="*55)
    print("  🎉 PROJECT COMPLETE!")
    print("  📁 Plots  → plots/")
    print("  💾 Models → model/")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()