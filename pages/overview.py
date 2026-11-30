import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils import RED, GREY, load_data, admission_table, short_name, show

df = load_data()

st.title("Who gets admitted after an injury at 65+?")
st.write(
    f"NEISS collects injuries caused by consumer products from about 100 US emergency departments. "
    f"In 2025 it has {len(df):,} patients aged 65 and over (after cleaning). Most of them went home, "
    f"but about a third stayed in hospital. This project tries to predict which of the two happens, "
    f"using what is recorded about the patient and the injury."
)

st.sidebar.header("Filters")
oldest = int(df["Age"].max())
ages = st.sidebar.slider("Age", 65, oldest, (65, oldest))
sexes = st.sidebar.multiselect("Sex", ["FEMALE", "MALE"], default=["FEMALE", "MALE"])
diagnoses = st.sidebar.multiselect("Diagnosis (empty = all)", sorted(df["diagnosis_clean"].unique()))

filtered = df[df["Age"].between(ages[0], ages[1]) & df["sex_label"].isin(sexes)]
if diagnoses:
    filtered = filtered[filtered["diagnosis_clean"].isin(diagnoses)]

if filtered.empty:
    st.warning("No patients match these filters.")
    st.stop()

rate = filtered["admitted"].mean() * 100
overall = df["admitted"].mean() * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Patients", f"{len(filtered):,}")
if len(filtered) < len(df):
    c2.metric("Admitted", f"{rate:.1f}%", f"{rate - overall:+.1f} vs all patients", delta_color="off")
else:
    c2.metric("Admitted", f"{rate:.1f}%")
c3.metric("Average age", f"{filtered['Age'].mean():.1f}")
c4.metric("Most common cause", short_name(filtered["product_label"].mode()[0]))

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Admission rate by age")
    age_group = pd.cut(filtered["Age"], [64, 69, 74, 79, 84, 89, 94, 120],
                       labels=["65-69", "70-74", "75-79", "80-84", "85-89", "90-94", "95+"])
    by_age = filtered.groupby(age_group, observed=False)["admitted"].mean() * 100

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(by_age.index.astype(str), by_age.values, color=RED)
    ax.set_xlabel("Age group")
    ax.set_ylabel("% admitted")
    show(fig)

with right:
    st.subheader("The most common causes")
    products = filtered.groupby(filtered["product_label"].map(short_name))["admitted"].agg(["count", "sum"])
    products = products.sort_values("count").tail(8)
    went_home = products["count"] - products["sum"]

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(products.index, went_home, color=GREY, label="went home")
    ax.barh(products.index, products["sum"], left=went_home, color=RED, label="admitted")
    ax.set_xlabel("Patients")
    ax.legend(frameon=False, loc="lower right")
    show(fig)

st.subheader("Admission rate by body part")
st.caption("Body parts with at least 200 patients in the filter. Red bars are above the average (dotted line).")
body = admission_table(filtered, "body_part_label")
body = body[body["patients"] >= 200].sort_values("rate")

if body.empty:
    st.write("Not enough patients in this filter.")
else:
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.bar(body.index.str.capitalize(), body["rate"], color=[RED if r > rate else GREY for r in body["rate"]])
    ax.axhline(rate, color="black", linestyle=":", linewidth=1)
    ax.set_ylabel("% admitted")
    ax.tick_params(axis="x", rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")
    show(fig)

st.download_button("Download these patients as CSV", filtered.to_csv(index=False),
                   file_name="neiss_65plus_filtered.csv", mime="text/csv")

st.info(
    "In the full data, upper leg and lower trunk injuries (hips, pelvis) are among the strongest signs of a hospital stay, "
    "while finger, hand and face injuries usually go home. Try the filters, for example fractures only "
    "or patients over 85."
)