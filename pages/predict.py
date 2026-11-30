import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils import RED, GREY, HOSPITAL_SIZE, load_data, load_model, show

df = load_data()
model, info = load_model()
features = info["features"]

st.title("Try a patient")
st.write("Describe an injured patient aged 65 or over, and the final model estimates the chance that they are admitted.")


def options(column):
    # most common values first, and "Unknown" at the end if the column has missing values
    values = df[column].value_counts().index.tolist()
    if df[column].isna().any():
        values.append("Unknown")
    return values


months = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

left, right = st.columns(2)
with left:
    st.subheader("The patient")
    age = st.slider("Age", 65, 105, 80)
    sex = st.radio("Sex", ["FEMALE", "MALE"], horizontal=True)
    month = st.selectbox("Month of the visit", months, index=10)
    hospital = st.selectbox("Hospital size", options("Stratum"), format_func=HOSPITAL_SIZE.get)
with right:
    st.subheader("The injury")
    diagnosis = st.selectbox("Diagnosis", options("diagnosis_clean"))
    body_part = st.selectbox("Body part", options("body_part_label"))
    product = st.selectbox("Product involved", options("product_label"))
    location = st.selectbox("Where it happened", options("location_label"))
    second = st.checkbox("The patient has a second injury")

# one row with the same columns the model was trained on
patient = pd.DataFrame([{
    "Age": age,
    "has_second_injury": int(second),
    "sex_label": sex,
    "body_part_label": body_part,
    "diagnosis_clean": diagnosis,
    "location_label": location,
    "product_label": product,
    "Stratum": hospital,
    "month": str(months.index(month) + 1),
}])
chance = model.predict_proba(patient[features])[0, 1]

st.divider()

c1, c2 = st.columns([1, 1.4])
with c1:
    if chance >= info["threshold"]:
        st.subheader("Likely to be admitted")
    else:
        st.subheader("Likely to go home")
    st.metric("Estimated chance of admission", f"{chance * 100:.0f}%")
    st.write(f"If there were 100 patients exactly like this one, the model would expect about "
             f"**{round(chance * 100)}** of them to stay in hospital.")

with c2:
    # 100 dots, one for each of those patients
    n = round(chance * 100)
    fig, ax = plt.subplots(figsize=(5, 2.6))
    for i in range(100):
        if i < n:
            color = RED
        else:
            color = GREY
        ax.scatter(i % 20, 4 - i // 20, s=110, color=color)
    ax.set_xlim(-1, 20)
    ax.set_ylim(-1, 5)
    ax.axis("off")
    show(fig)

st.subheader("Real patients with the same injury")
same = df[(df["diagnosis_clean"] == diagnosis) & (df["body_part_label"].fillna("Unknown") == body_part)]
if len(same) >= 30:
    st.write(
        f"The data has **{len(same):,}** patients with diagnosis {diagnosis} and body part {body_part}. "
        f"**{same['admitted'].mean() * 100:.0f}%** of them were admitted. The model's estimate can be different, "
        "because it also looks at the age, the product, the hospital and the other inputs."
    )
else:
    st.write(f"Only {len(same)} patients in the data have this diagnosis and body part, which is too few to compare. "
             "The estimate for rare combinations is less reliable.")

st.subheader("What if one thing were different?")
what_if = {"diagnosis_clean": "the diagnosis", "body_part_label": "the body part", "Age": "the age",
           "Stratum": "the hospital size", "location_label": "the place"}
change = st.selectbox("Change", list(what_if), format_func=what_if.get)

current = patient[change][0]
if change == "Age":
    values = list(range(65, 106, 5))
else:
    values = options(change)[:12]
if current not in values:
    values.append(current)
if change == "Age":
    values.sort()

# same patient, only one column changes
chances = []
for value in values:
    other = patient.copy()
    other[change] = value
    chances.append(model.predict_proba(other[features])[0, 1] * 100)

if change == "Stratum":
    labels = [HOSPITAL_SIZE[v] for v in values]
else:
    labels = [str(v).capitalize()[:22] for v in values]
colors = [RED if v == current else GREY for v in values]

fig, ax = plt.subplots(figsize=(10, 3.6))
ax.bar(labels, chances, color=colors)
ax.axhline(chance * 100, color="black", linestyle=":", linewidth=1)
ax.set_ylabel("% chance of admission")
ax.tick_params(axis="x", rotation=45)
plt.setp(ax.get_xticklabels(), ha="right")
show(fig)
st.caption("Everything else stays the same. The red bar is the current patient. "
           "This shows how the model reacts, it does not prove what causes admission.")

st.warning("This is a coursework model trained on public NEISS data. It is not a medical tool "
           "and must not be used for decisions about real patients.")