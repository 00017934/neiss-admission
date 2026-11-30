import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils import RED, GREY, load_data, split_data, show

df = load_data()

st.title("Data preparation")
st.write("How the raw NEISS file became the table that the models learn from. "
         "The code for all of this is in the notebook, sections 4 and 6.")

st.header("1. From all cases to our patients")

# numbers from the notebook (section 4), the app does not load the raw 85 MB file
steps = pd.DataFrame({
    "step": ["All NEISS 2025 cases", "Aged 65 or over", "Outcome known", "After cleaning"],
    "patients": [410201, 98274, 97108, 97099],
    "removed": ["", "younger patients (age codes 201+ are babies in months)",
                "left without being seen, died, unknown outcome",
                "5 implausible records and 4 patients with unknown sex"],
})

fig, ax = plt.subplots(figsize=(10, 2.4))
ax.barh(steps["step"][::-1], steps["patients"][::-1], color=[RED, GREY, GREY, GREY])
for i, n in enumerate(steps["patients"][::-1]):
    ax.text(n + 4000, i, f"{n:,}", va="center")
ax.set_xlim(0, 470000)
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
show(fig)
st.dataframe(steps, hide_index=True)

st.header("2. The target")
st.write(
    "`Disposition` says what happened after the visit. Codes 2 and 4 mean the patient needed hospital care, "
    "codes 1 and 5 mean they did not. Codes 6, 8 and 9 are not a decision about the injury, "
    "so those patients were removed."
)
target = pd.DataFrame({
    "code": [1, 2, 4, 5, 6, 8, 9],
    "meaning": ["treated and released", "treated and transferred", "treated and admitted",
                "held for observation", "left without being seen", "died", "unknown"],
    "patients 65+": [62399, 1978, 30081, 2650, 990, 172, 4],
    "admitted": ["0", "1", "1", "0", "removed", "removed", "removed"],
})
st.dataframe(target, hide_index=True)
st.write(f"In the end **{df['admitted'].mean() * 100:.1f}%** of patients were admitted. "
         "The classes are imbalanced, so the models use class weights and are compared with F1 and ROC-AUC, "
         "not accuracy.")

st.header("3. Unknown values")
st.write(
    "NEISS almost never leaves a cell empty. Missing information is hidden behind codes like 0 (not recorded) "
    "or 'not stated'. These codes were changed to real missing values first, so they could be counted."
)
missing = df.isna().sum().to_frame("patients")
missing = missing[missing["patients"] > 0]
missing["%"] = (missing["patients"] / len(df) * 100).round(1)
st.dataframe(missing)

st.write("Three ways of filling them were compared in two tests.")
c1, c2 = st.columns(2)
with c1:
    st.write("**Masking test:** known locations were hidden, % guessed back correctly")
    st.dataframe(pd.DataFrame({"method": ["most common value", "LOCF", "LOCF within the same hospital"],
                               "% correct": [72.2, 59.1, 60.0]}), hide_index=True)
with c2:
    st.write("**Model test:** validation F1 of XGBoost with each method")
    st.dataframe(pd.DataFrame({"method": ["'Unknown' as its own category", "LOCF", "most common value"],
                               "F1": [0.620, 0.616, 0.610]}), hide_index=True)
st.write(
    "LOCF copies the value from the previous row. That works for time series, but our patients are not related "
    "to each other, and LOCF lost both tests. The most common value guesses best, but the model is better "
    "when 'Unknown' stays a separate category. For example, 54% of patients with an unknown body part were admitted, "
    "much more than the 33% average, and filling the gaps would hide that."
)

st.header("4. New features and dropped columns")
c1, c2 = st.columns(2)
with c1:
    st.write("**Made from other columns**")
    st.dataframe(pd.DataFrame({
        "feature": ["diagnosis_clean", "has_second_injury", "n_products", "month", "fire_involved"],
        "made from": ["Diagnosis + Other_Diagnosis text", "Body_Part_2", "Product_1, Product_2, Product_3",
                      "Treatment_Date", "Fire_Involvement"],
    }), hide_index=True)
with c2:
    st.write("**Not used**")
    st.dataframe(pd.DataFrame({
        "column": ["Disposition", "Narrative_1", "PSU", "Weight", "CPSC_Case_Number"],
        "why": ["the target is made from it", "written after the visit, sometimes says 'admitted' (leakage)",
                "hospital ID", "survey weight, not about the patient", "only an ID"],
    }), hide_index=True)

st.write(
    "29% of patients had the diagnosis 'OTHER' with a short free text. The text was grouped into "
    "PAIN, NO INJURY, NOT STATED and OTHER CONDITION, because these groups are very different: "
    "25% of the PAIN group were admitted, but about 50% of NO INJURY and NOT STATED."
)

st.header("5. Split and pipeline")
X_train, X_val, X_test, y_train, y_val, y_test = split_data()
split = pd.DataFrame({
    "patients": [len(X_train), len(X_val), len(X_test)],
    "% admitted": [round(y_train.mean() * 100, 1), round(y_val.mean() * 100, 1), round(y_test.mean() * 100, 1)],
}, index=["train (60%)", "validation (20%)", "test (20%)"])
st.dataframe(split)
st.write("The split is stratified, so all three parts have the same share of admitted patients. "
         "Filling, scaling and encoding are inside a pipeline, so they only learn from the training part.")

st.code('''def make_preprocessor(numeric, binary, categorical):
    categorical_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100)),
    ])
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("bin", "passthrough", binary),
        ("cat", categorical_steps, categorical),
    ], sparse_threshold=0)''', language="python")
st.caption("`min_frequency=100` puts rare values (fewer than 100 patients, mostly products) into one 'infrequent' group.")