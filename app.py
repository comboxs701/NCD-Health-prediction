import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

st.set_page_config(page_title="NCD Health Prediction System", page_icon="🩺", layout="centered")

st.title("NCD Health Prediction System")
st.write("Enter health and lifestyle information to view experimental model estimates.")
st.warning(
    "Educational demonstration only. These experimental estimates are not clinical diagnoses "
    "or validated predictions of future disease. Do not use them for medical decisions."
)

DATA_FILE = "name change data.xlsx"
SHEET_NAME = "Original_Data_Binary"

features = [
    "Age", "Height (cm)", "Weight (kg)",
    "physical activity", "sitting hours"
]
diseases = [
    "Hypertension", "Obesity", "Piles", "type II diabities",
    "Heart disease", "cronic kidny disease", "Stroke",
    "High colestrol", "Cardiovascular disease", "Magrain"
]

@st.cache_resource
def load_and_train():
    df = pd.read_excel(DATA_FILE, sheet_name=SHEET_NAME)
    df.columns = df.columns.str.strip()

    missing = [c for c in features + diseases if c not in df.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))

    for col in ["Age", "Height (cm)", "Weight (kg)", "sitting hours"] + diseases:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["physical activity"] = df["physical activity"].astype("string").str.strip()

    numeric_features = ["Age", "Height (cm)", "Weight (kg)", "sitting hours"]
    categorical_features = ["physical activity"]
    models = {}
    evaluation = []

    for disease in diseases:
        data = df[features + [disease]].dropna(subset=[disease]).copy()
        data = data[data[disease].isin([0, 1])]
        if data.empty or data[disease].value_counts().min() < 5:
            continue

        X = data[features]
        y = data[disease].astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        numeric_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        categorical_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        preprocessing = ColumnTransformer([
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features)
        ])
        model = Pipeline([
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced"))
        ])
        model.fit(X_train, y_train)
        models[disease] = model

        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, prob) if y_test.nunique() == 2 else np.nan
        evaluation.append({
            "Disease": disease,
            "Records": len(data),
            "Accuracy (%)": round(accuracy_score(y_test, pred) * 100, 2),
            "Balanced accuracy (%)": round(balanced_accuracy_score(y_test, pred) * 100, 2),
            "ROC-AUC": round(float(auc), 3) if pd.notna(auc) else None
        })

    activities = sorted(df["physical activity"].dropna().astype(str).unique().tolist())
    return models, activities, pd.DataFrame(evaluation), len(df)

try:
    models, activities, evaluation_df, record_count = load_and_train()
except FileNotFoundError:
    st.error(f"Dataset file not found. Put '{DATA_FILE}' in the same folder as app.py.")
    st.stop()
except Exception as exc:
    st.error(f"Could not load/train the models: {exc}")
    st.stop()

if not models:
    st.error("No disease models could be trained. Check that each disease column contains enough 0 and 1 values.")
    st.stop()

st.caption(f"Dataset records loaded: {record_count} | Models trained: {len(models)}")

with st.form("ncd_form"):
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=35)
    height = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=170.0, step=0.5)
    weight = st.number_input("Weight (kg)", min_value=10.0, max_value=500.0, value=75.0, step=0.5)
    if activities:
        activity = st.selectbox("Physical activity", activities)
    else:
        activity = st.text_input("Physical activity")
    sitting = st.number_input("Sitting hours per day", min_value=0.0, max_value=24.0, value=8.0, step=0.5)
    submitted = st.form_submit_button("Predict NCD estimates", use_container_width=True)

if submitted:
    if height <= 0 or weight <= 0 or not activity:
        st.error("Please enter valid values for all fields.")
    else:
        bmi = weight / ((height / 100) ** 2)
        if bmi < 18.5:
            bmi_category = "Underweight"
        elif bmi < 25:
            bmi_category = "Normal"
        elif bmi < 30:
            bmi_category = "Overweight"
        else:
            bmi_category = "Obesity range"

        person = pd.DataFrame({
            "Age": [age],
            "Height (cm)": [height],
            "Weight (kg)": [weight],
            "physical activity": [activity],
            "sitting hours": [sitting]
        })

        st.subheader("Input summary")
        c1, c2 = st.columns(2)
        c1.metric("BMI", f"{bmi:.2f}")
        c2.metric("BMI category", bmi_category)
        st.write({
            "Age": age,
            "Physical activity": activity,
            "Sitting hours": sitting
        })

        st.subheader("Experimental model estimates")
        results = []
        for disease, model in models.items():
            classes = list(model.named_steps["classifier"].classes_)
            if 1 not in classes:
                probability = 0.0
            else:
                probability = float(model.predict_proba(person)[0, classes.index(1)] * 100)
            results.append({"Condition": disease, "Estimated model score": f"{probability:.1f}%"})
        st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)

        st.info("These are experimental model estimates based on the supplied dataset and selected inputs. They are not clinically validated disease probabilities or diagnoses.")

with st.expander("View model evaluation on the notebook's train/test split"):
    if evaluation_df.empty:
        st.write("No evaluation results are available.")
    else:
        st.dataframe(evaluation_df, use_container_width=True, hide_index=True)

st.caption("NCD Health Prediction System — academic demonstration")
