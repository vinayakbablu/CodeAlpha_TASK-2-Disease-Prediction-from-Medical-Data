"""
Disease Prediction - Streamlit App
Supports: Logistic Regression, SVM, Random Forest, XGBoost (optional)
Datasets: sklearn breast_cancer (builtin) OR upload your own CSV (e.g., UCI Heart Disease, Pima Diabetes)

How to run:
1) pip install streamlit scikit-learn pandas numpy matplotlib joblib xgboost
2) streamlit run disease_prediction_streamlit.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
import matplotlib.pyplot as plt
import io
import joblib

# try import xgboost
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="Disease Prediction", layout="wide")
st.title("🩺 Disease Prediction from Medical Data (Streamlit)")

# ---------------- Sidebar - Config ----------------
st.sidebar.header("Configuration")

dataset_option = st.sidebar.selectbox(
    "Dataset",
    ["Breast Cancer (sklearn builtin)", "Upload CSV (your dataset)"]
)

uploaded_file = None
if dataset_option == "Upload CSV (your dataset)":
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

target_col = st.sidebar.text_input("Target column name (if uploading CSV)", value="target")
test_size = st.sidebar.slider("Test set proportion", 0.1, 0.5, 0.25)
random_state = st.sidebar.number_input("Random seed", value=42, step=1)

model_name = st.sidebar.selectbox(
    "Model",
    ["Logistic Regression", "SVM", "Random Forest"] + (["XGBoost"] if HAS_XGB else [])
)

st.sidebar.subheader("Hyperparameters")
if model_name == "Logistic Regression":
    C = st.sidebar.number_input("C (inverse regularization)", 0.01, 10.0, 1.0)
    max_iter = st.sidebar.number_input("max_iter", 100, 1000, 200)
elif model_name == "SVM":
    svm_c = st.sidebar.number_input("C (SVM)", 0.01, 10.0, 1.0)
    svm_kernel = st.sidebar.selectbox("Kernel", ["rbf", "linear", "poly"])
elif model_name == "Random Forest":
    rf_n = st.sidebar.slider("n_estimators", 10, 500, 100)
    rf_max_depth = st.sidebar.slider("max_depth", 1, 30, 8)
elif model_name == "XGBoost":
    xgb_n = st.sidebar.slider("n_estimators", 10, 500, 100)
    xgb_max_depth = st.sidebar.slider("max_depth", 1, 20, 6)

st.sidebar.markdown("---")
train_button = st.sidebar.button("Train model")

# ---------------- Data load ----------------
@st.cache_data
def load_builtin_breast_cancer():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")  # 0 = malignant, 1 = benign
    df = pd.concat([X, y], axis=1)
    return df

if dataset_option == "Breast Cancer (sklearn builtin)":
    df = load_builtin_breast_cancer()
    st.sidebar.success("Loaded builtin breast_cancer dataset (sklearn).")
else:
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.sidebar.success("CSV loaded.")
        except Exception as e:
            st.sidebar.error(f"Error reading CSV: {e}")
            df = None
    else:
        df = None

if df is None:
    st.info("Please upload a CSV in the sidebar or choose the builtin breast cancer dataset.")
    st.stop()

st.subheader("Dataset sample")
st.dataframe(df.head(10))

# Show explanation about common medical dataset targets
st.markdown(
    """
    **Notes:**  
    - For the builtin breast cancer dataset: `target=0` means malignant, `target=1` means benign.  
    - For uploaded CSVs you must set the target column name in the sidebar (commonly `target`, `Outcome`, `Diagnosis`, or `label`).
    - Ensure the target is encoded as 0/1 for classification.
    """
)

# ---------------- Preprocessing ----------------
if target_col not in df.columns and dataset_option != "Breast Cancer (sklearn builtin)":
    st.error(f"Target column '{target_col}' not found in your CSV columns: {list(df.columns)}")
    st.stop()

if dataset_option == "Breast Cancer (sklearn builtin)":
    X = df.drop(columns=["target"])
    y = df["target"]
else:
    X = df.drop(columns=[target_col])
    y = df[target_col]

numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

st.write(f"Detected numeric columns: {numeric_cols}")
st.write(f"Detected categorical columns: {cat_cols}")

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, cat_cols)
], remainder="drop")

# ---------------- Model selection ----------------
if model_name == "Logistic Regression":
    model = LogisticRegression(C=C, max_iter=max_iter, random_state=random_state)
elif model_name == "SVM":
    model = SVC(C=svm_c, kernel=svm_kernel, probability=True, random_state=random_state)
elif model_name == "Random Forest":
    model = RandomForestClassifier(n_estimators=rf_n, max_depth=rf_max_depth, random_state=random_state)
elif model_name == "XGBoost" and HAS_XGB:
    model = XGBClassifier(n_estimators=xgb_n, max_depth=xgb_max_depth, use_label_encoder=False, eval_metric="logloss", random_state=random_state)
else:
    st.error("Selected model not available.")
    st.stop()

pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])

# ---------------- Training & Evaluation ----------------
if train_button:
    st.subheader("Training model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size,
                                                        random_state=random_state,
                                                        stratify=y if len(np.unique(y))>1 else None)
    with st.spinner("Fitting..."):
        pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline.named_steps["classifier"], "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

    st.metric("Accuracy", f"{acc:.3f}")
    st.metric("Precision", f"{prec:.3f}")
    st.metric("Recall", f"{rec:.3f}")
    st.metric("F1-score", f"{f1:.3f}")
    if roc is not None:
        st.metric("ROC-AUC", f"{roc:.3f}")

    st.write("### Confusion matrix")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"])
    st.table(cm_df)

    if y_proba is not None:
        st.write("### ROC curve")
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        fig, ax = plt.subplots()
        ax.plot(fpr, tpr)
        ax.plot([0, 1], [0, 1], linestyle="--")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        st.pyplot(fig)

    # cross-val
    try:
        scoring = "roc_auc" if y_proba is not None else "accuracy"
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring=scoring)
        st.write(f"CV ({scoring}) scores: {np.round(cv_scores, 3)}")
        st.write(f"CV mean: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    except Exception as e:
        st.write("Cross-val failed:", e)

    # export model
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    buffer.seek(0)
    st.download_button("Download trained model (joblib)", data=buffer, file_name="disease_model.joblib")
    st.success("Training complete!")
else:
    st.info("Configure training options and click 'Train model' in the sidebar.")

# ---------------- Single prediction form ----------------
st.write("---")
st.header("Predict for single patient")

if len(numeric_cols) == 0 and len(cat_cols) == 0:
    st.warning("No features detected to build a prediction form.")
else:
    with st.form("single"):
        cols = st.columns(3)
        input_data = {}
        # numeric
        for i, c in enumerate(numeric_cols):
            input_data[c] = cols[i % 3].number_input(c, value=float(X[c].median()))
        # categorical
        for i, c in enumerate(cat_cols):
            opts = X[c].dropna().unique().tolist()
            input_data[c] = cols[i % 3].selectbox(c, opts, index=0 if len(opts) > 0 else None)

        submitted = st.form_submit_button("Predict")
        if submitted:
            try:
                single_df = pd.DataFrame([input_data])
                # use trained pipeline if available; otherwise fit on full data quickly
                if 'pipeline' in locals() and (train_button or 'pipeline' in globals()):
                    pred_pipeline = pipeline
                else:
                    # fit quick logistic on full data
                    quick = Pipeline(steps=[("preprocessor", preprocessor),
                                            ("classifier", LogisticRegression(max_iter=200))])
                    quick.fit(X, y)
                    pred_pipeline = quick

                pred = pred_pipeline.predict(single_df)[0]
                proba = pred_pipeline.predict_proba(single_df)[0, 1] if hasattr(pred_pipeline.named_steps["classifier"], "predict_proba") else None

                st.write(f"**Prediction:** {pred}  (0/1)")
                if proba is not None:
                    st.write(f"**Probability of class 1:** {proba:.3f}")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

# ---------------- Footer ----------------
st.write("""
---
**Important:** Medical predictions are sensitive. This demo is for learning only — do not use for clinical decisions.
- For production use: get proper consent, follow HIPAA/GDPR rules, perform careful validation, and consult medical experts.
""")
