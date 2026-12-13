import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# ================================
# Load Dataset
# ================================
df = pd.read_csv("Data2.csv")
df.columns = df.columns.str.strip().str.lower()
df = df.dropna()

st.title("📊 Digital Fatigue Detection Dashboard")

st.subheader("Dataset Preview")
st.write(df.head())

# ================================
# Normalize Features for Fatigue Index
# ================================
features = [
    "anxiety_level","depression_level","addiction_level",
    "daily_usage_hours","screen_time_before_bed","phone_checks_per_day",
    "time_on_social_media","sleep_hours","exercise_hours",
    "academic_performance","self_esteem","family_communication"
]

scaler = MinMaxScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df[features]), columns=features)

# ================================
# Fatigue Index Calculation
# ================================
df["fatigue_index"] = (
    df_scaled["anxiety_level"] +
    df_scaled["depression_level"] +
    df_scaled["addiction_level"] +
    df_scaled["daily_usage_hours"] +
    df_scaled["screen_time_before_bed"] +
    df_scaled["phone_checks_per_day"] +
    df_scaled["time_on_social_media"]
    -
    df_scaled["sleep_hours"] -
    df_scaled["exercise_hours"] -
    df_scaled["academic_performance"] -
    df_scaled["self_esteem"] -
    df_scaled["family_communication"]
)

# Use fixed bins instead of quantiles
df["fatigue_level"] = pd.cut(df["fatigue_index"], bins=3, labels=["Low","Medium","High"])

st.subheader("Fatigue Level Distribution")
st.bar_chart(df["fatigue_level"].value_counts())

# ================================
# Train-Test Split
# ================================
X = df[features]
y = df["fatigue_level"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler_std = StandardScaler()
X_train_scaled = scaler_std.fit_transform(X_train)
X_test_scaled = scaler_std.transform(X_test)

# ================================
# Models
# ================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=7, random_state=42),
    "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
}

results = {}
for name, model in models.items():
    if name in ["Logistic Regression", "SVM"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    results[name] = accuracy_score(y_test, y_pred)

# ================================
# Display Results
# ================================
st.subheader("Model Comparison")
st.write(pd.DataFrame.from_dict(results, orient="index", columns=["Accuracy"]))

# ================================
# Feature Importance (Random Forest)
# ================================
rf_model = models["Random Forest"]
rf_model.fit(X_train, y_train)
importances = rf_model.feature_importances_

fig, ax = plt.subplots()
ax.barh(features, importances)
ax.set_title("Random Forest Feature Importance")
st.pyplot(fig)