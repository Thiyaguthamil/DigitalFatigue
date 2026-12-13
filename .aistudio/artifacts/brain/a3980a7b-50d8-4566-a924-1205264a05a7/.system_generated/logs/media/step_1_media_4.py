import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, label_binarize
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, ConfusionMatrixDisplay,
    roc_curve, auc, precision_recall_curve, average_precision_score
)

# ================================
# Load Dataset
# ================================
df = pd.read_csv("Data2.csv")
df.columns = df.columns.str.strip().str.lower()
df = df.dropna()

st.title("📊 Digital Fatigue Detection Dashboard")

# ================================
# Pipeline Overview
# ================================
st.subheader("Pipeline Overview")
st.markdown("""
1. **Data Ingestion & Cleaning**  
2. **Feature Selection**  
3. **Scaling & Normalization**  
4. **Fatigue Index Construction**  
5. **Train-Test Split**  
6. **Model Training (Random Forest)**  
7. **Evaluation & Error Analysis**  
8. **Visualization (EDA, Feature Importance, Confusion Matrix, ROC, PR Curves)**  
9. **Interactive Prediction Form**
""")

# ================================
# Feature Selection
# ================================
features = [
    "daily_usage_hours","screen_time_before_bed","sleep_hours",
    "phone_checks_per_day","anxiety_level","depression_level",
    "addiction_level","time_on_social_media","exercise_hours"
]

# ================================
# Normalize Features for Fatigue Index
# ================================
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
    df_scaled["exercise_hours"]
)

# Classify into 5 bins
df["fatigue_level"] = pd.cut(
    df["fatigue_index"], bins=5,
    labels=["Very Low","Low","Medium","High","Very High"]
)

# ================================
# Map Fatigue Levels to Descriptive Labels
# ================================
fatigue_descriptions = {
    "Very Low": "😌 Very Relaxed / Well Rested",
    "Low": "🙂 Slightly Tired",
    "Medium": "😐 Moderately Fatigued",
    "High": "😟 Tired / Struggling",
    "Very High": "😫 Exhausted / Burnt Out"
}
df["fatigue_description"] = df["fatigue_level"].map(fatigue_descriptions)

# ================================
# Box Plot of Spent Time
# ================================
df["total_spent_minutes"] = (
    df["daily_usage_hours"]*60 +
    df["screen_time_before_bed"]*60 +
    df["time_on_social_media"]*60
)

st.subheader("Box Plot of Total Spent Time (Minutes)")
fig, ax = plt.subplots()
sns.boxplot(x=df["total_spent_minutes"], ax=ax)
st.pyplot(fig)

# ================================
# Distribution of Target Variable
# ================================
st.subheader("Distribution of Fatigue Descriptions")
fig, ax = plt.subplots()
sns.countplot(x=df["fatigue_description"], ax=ax, palette="magma")
ax.set_title("Target Variable Distribution (Descriptive)")
plt.xticks(rotation=30)
st.pyplot(fig)

# ================================
# Exploratory Data Analysis (EDA)
# ================================
st.subheader("Correlation Heatmap")
fig, ax = plt.subplots(figsize=(10,6))
sns.heatmap(df[features].corr(), annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)

# ================================
# Train-Test Split
# ================================
X = df[features]
y = df["fatigue_level"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ================================
# Model Training (Random Forest)
# ================================
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)
y_score = rf_model.predict_proba(X_test)

# ================================
# Feature Importance
# ================================
st.subheader("Feature Importance (Random Forest)")
importances = pd.Series(rf_model.feature_importances_, index=features)

fig, ax = plt.subplots()
importances.sort_values().plot(kind="barh", ax=ax)
st.pyplot(fig)

# ================================
# Error Analysis
# ================================
st.subheader("Error Analysis")
errors = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
errors["Actual Description"] = errors["Actual"].map(fatigue_descriptions)
errors["Predicted Description"] = errors["Predicted"].map(fatigue_descriptions)
st.write(errors.head(20))

# ================================
# Confusion Matrix
# ================================
st.subheader("Confusion Matrix (Random Forest)")
fig, ax = plt.subplots()
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues")
st.pyplot(fig)

# ================================
# ROC Curves
# ================================
st.subheader("ROC Curves (Random Forest)")
classes = ["Very Low","Low","Medium","High","Very High"]
y_test_bin = label_binarize(y_test, classes=classes)

fig, ax = plt.subplots()
for i, class_label in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, label=f"{class_label} (AUC={roc_auc:.2f})")

ax.plot([0, 1], [0, 1], "k--")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves (Multi-Class)")
ax.legend()
st.pyplot(fig)

# ================================
# Precision-Recall Curves
# ================================
st.subheader("Precision-Recall Curves (Random Forest)")
fig, ax = plt.subplots()
for i, class_label in enumerate(classes):
    precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_score[:, i])
    avg_prec = average_precision_score(y_test_bin[:, i], y_score[:, i])
    ax.plot(recall, precision, label=f"{class_label} (AP={avg_prec:.2f})")

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curves (Multi-Class)")
ax.legend()
st.pyplot(fig)

# ================================
# Accuracy Score
# ================================
st.subheader("Model Accuracy")
st.write(f"Random Forest Accuracy: {accuracy_score(y_test, y_pred):.2f}")

# ================================
# User Input for Prediction
# ================================
st.subheader("🔮 Predict Digital Fatigue for a Person")

daily_usage = st.number_input("Daily Usage Hours", min_value=0.0, max_value=24.0, step=0.5)
screen_time_bed = st.number_input("Screen Time Before Bed (hours)", min_value=0.0, max_value=10.0, step=0.5)
sleep_hours = st.number_input("Sleep Hours", min_value=0.0, max_value=24.0, step=0.5)
phone_checks = st.number_input("Phone Checks Per Day", min_value=0, max_value=1000, step=10)
anxiety = st.slider("Anxiety Level", 0, 10, 5)
depression = st.slider("Depression Level", 0, 10, 5)
addiction = st.slider("Addiction Level", 0, 10, 5)
social_media = st.number_input("Time on Social Media (hours)", min_value=0.0, max_value=24.0, step=0.5)
exercise = st.number_input("Exercise Hours", min_value=0.0, max_value=10.0, step=0.5)

input_data = pd.DataFrame({
    "daily_usage_hours": [daily_usage],
    "screen_time_before_bed": [screen_time_bed],
    "sleep_hours": [sleep_hours],
    "phone_checks_per_day": [phone_checks],
    "anxiety_level": [anxiety],
    "depression_level": [depression],
    "addiction_level": [addiction],
    "time_on_social_media": [social_media],
    "exercise_hours": [exercise]
})

if st.button("Predict Fatigue Level"):
    prediction = rf_model.predict(input_data)[0]
    probabilities = rf_model.predict_proba(input_data)[0]
    description = fatigue_descriptions[prediction]

    st.write(f"### Predicted Fatigue Level: **{prediction}**")
    st.write(f"**Interpretation:** {description}")
    st.write("Prediction Probabilities:")
    st.write(pd.DataFrame(probabilities, index=rf_model.classes_, columns=["Probability"]))