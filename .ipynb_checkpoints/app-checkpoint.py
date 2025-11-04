# ===============================================
# 🩺 Diabetes Prediction App (Extended Version)
# ===============================================
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    has_xgb = True
except ImportError:
    has_xgb = False

st.set_page_config(page_title="Diabetes Prediction App", layout="wide")

st.title("🩺 Diabetes Prediction App")
st.markdown("Compare multiple ML models to predict diabetes based on medical parameters.")

# -----------------------------
# Load Data
# -----------------------------
@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
    df = pd.read_csv(url)
    return df

df = load_data()
st.success("Dataset loaded successfully!")
st.dataframe(df.head())

# -----------------------------
# Data Preprocessing
# -----------------------------
cols_with_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in cols_with_zero:
    df[col] = df[col].replace(0, np.nan)
    df[col].fillna(df[col].median(), inplace=True)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

test_size = st.sidebar.slider("Test size (%)", 10, 40, 30)
random_state = st.sidebar.number_input("Random state", min_value=0, max_value=9999, value=42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size/100, random_state=random_state, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Model Training
# -----------------------------
st.sidebar.header("Select Models to Train")
model_choices = [
    "Logistic Regression", "K-Nearest Neighbors", "Decision Tree", "Random Forest",
    "Gradient Boosting", "Naive Bayes"
]
if has_xgb:
    model_choices.append("XGBoost")

selected_models = st.sidebar.multiselect(
    "Choose models", model_choices, default=model_choices
)

train_btn = st.sidebar.button("Train Models")

if train_btn:
    results = {}
    models = {}
    with st.spinner("Training models... please wait"):
        for name in selected_models:
            if name == "Logistic Regression":
                model = LogisticRegression(max_iter=1000)
                model.fit(X_train_scaled, y_train)
                preds = model.predict(X_test_scaled)
                acc = accuracy_score(y_test, preds)
                cv = cross_val_score(model, X_train_scaled, y_train, cv=5).mean()
            elif name == "K-Nearest Neighbors":
                model = KNeighborsClassifier(n_neighbors=7)
                model.fit(X_train_scaled, y_train)
                preds = model.predict(X_test_scaled)
                acc = accuracy_score(y_test, preds)
                cv = cross_val_score(model, X_train_scaled, y_train, cv=5).mean()
            elif name == "Naive Bayes":
                model = GaussianNB()
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                acc = accuracy_score(y_test, preds)
                cv = cross_val_score(model, X_train, y_train, cv=5).mean()
            elif name == "Decision Tree":
                model = DecisionTreeClassifier(random_state=random_state)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                acc = accuracy_score(y_test, preds)
                cv = cross_val_score(model, X_train, y_train, cv=5).mean()
            elif name == "Random Forest":
                model = RandomForestClassifier(n_estimators=200, random_state=random_state)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                acc = accuracy_score(y_test, preds)
                cv = cross_val_score(model, X_train, y_train, cv=5).mean()
            elif name == "Gradient Boosting":
                model = GradientBoostingClassifier(n_estimators=200, random_state=random_state)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                acc = accuracy_score(y_test, preds)
                cv = cross_val_score(model, X_train, y_train, cv=5).mean()
            elif name == "XGBoost" and has_xgb:
                model = XGBClassifier(n_estimators=200, learning_rate=0.05,
                                      max_depth=4, eval_metric='logloss', random_state=random_state)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                acc = accuracy_score(y_test, preds)
                cv = cross_val_score(model, X_train, y_train, cv=5).mean()

            models[name] = model
            results[name] = [acc, cv]
    
    st.subheader("📊 Model Performance Comparison")
    results_df = pd.DataFrame(results, index=["Test Accuracy", "CV Accuracy"]).T
    st.dataframe(results_df.sort_values("CV Accuracy", ascending=False))

    # Plot CV accuracy
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=results_df.index, y=results_df["CV Accuracy"], palette="viridis")
    plt.xticks(rotation=45)
    st.pyplot(fig)

    # Ensemble Voting
    st.subheader("🧩 Ensemble Voting Classifier")
    best_models = []
    if "Random Forest" in models: best_models.append(("rf", models["Random Forest"]))
    if "Gradient Boosting" in models: best_models.append(("gb", models["Gradient Boosting"]))
    if has_xgb and "XGBoost" in models: best_models.append(("xgb", models["XGBoost"]))

    if len(best_models) >= 2:
        voting_clf = VotingClassifier(estimators=best_models, voting='soft')
        voting_clf.fit(X_train, y_train)
        preds_voting = voting_clf.predict(X_test)
        acc_voting = accuracy_score(y_test, preds_voting)
        st.write(f"✅ Ensemble Voting Accuracy: **{acc_voting:.4f}**")
        models["Voting Ensemble"] = voting_clf
    else:
        st.info("Not enough models to create an ensemble.")

    # Save best model
    best_model_name = max(results, key=lambda k: results[k][1])
    best_model = models[best_model_name]
    joblib.dump(best_model, "best_diabetes_model.joblib")
    joblib.dump(scaler, "scaler.joblib")
    st.success(f"💾 Saved best model: {best_model_name}")

# -----------------------------
# Prediction Section
# -----------------------------
st.sidebar.header("🔮 Make a Prediction")

if os.path.exists("best_diabetes_model.joblib"):
    model = joblib.load("best_diabetes_model.joblib")
    scaler = joblib.load("scaler.joblib")

    input_data = []
    st.write("Enter patient data:")

    for col in X.columns:
        val = st.number_input(f"{col}", float(X[col].min()), float(X[col].max()), float(X[col].mean()))
        input_data.append(val)

    if st.button("Predict Diabetes"):
        arr = np.array(input_data).reshape(1, -1)
        if isinstance(model, LogisticRegression) or isinstance(model, KNeighborsClassifier):
            arr = scaler.transform(arr)
        pred = model.predict(arr)[0]
        result = "Diabetic" if pred == 1 else "Non-Diabetic"
        st.subheader(f"Result: **{result}**")
else:
    st.info("Train and save a model first to make predictions.")
