import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from utils import RED, GREY, load_data, admission_table, show

df = load_data()

st.title("Exploring the data")
st.write(
    f"The prepared data has {len(df):,} patients and {df.shape[1] - 1} columns, plus the target `admitted` "
    "(1 = admitted or transferred, 0 = went home). It is the CSV that the notebook saves after data preparation."
)

tab1, tab2, tab3, tab4 = st.tabs(["The table", "One column at a time", "Age", "Numbers and correlation"])

with tab1:
    st.dataframe(df.head(200))
    st.caption("First 200 rows. Empty cells (None) are unknown values. The model reads them as \"Unknown\".")

    missing = (df.isna().mean() * 100).round(1)
    missing = missing[missing > 0].sort_values()

    st.write("**Unknown values, % of patients**")
    fig, ax = plt.subplots(figsize=(8, 2.2))
    ax.barh(missing.index, missing.values, color=GREY)
    for i, value in enumerate(missing.values):
        ax.text(value + 0.3, i, f"{value}%", va="center")
    show(fig)

with tab2:
    columns = ["diagnosis_clean", "body_part_label", "product_label", "location_label", "Stratum",
               "sex_label", "race_label", "hispanic_label", "month", "has_second_injury", "n_products",
               "fire_involved", "Alcohol", "Drug"]
    column = st.selectbox("Column", columns)
    top = st.slider("How many values to show", 5, 30, 12)

    table = admission_table(df, column).head(top)
    st.write(f"`{column}` has {df[column].nunique()} different values. The {min(top, len(table))} most common:")

    labels = [str(x)[:40] for x in table.index][::-1]
    fig, ax = plt.subplots(1, 2, figsize=(12, max(3, len(table) * 0.3)))
    ax[0].barh(labels, table["patients"][::-1], color=GREY)
    ax[0].set_title("Patients")
    ax[1].barh(labels, table["rate"][::-1], color=RED)
    ax[1].axvline(df["admitted"].mean() * 100, color="black", linestyle=":", linewidth=1)
    ax[1].set_title("% admitted (dotted line = average)")
    ax[1].tick_params(labelleft=False)
    plt.tight_layout()
    show(fig)

    with st.expander("See as a table"):
        st.dataframe(table)

with tab3:
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.hist(df.loc[df["admitted"] == 0, "Age"], bins=range(65, 111), color=GREY, label="went home")
    ax.hist(df.loc[df["admitted"] == 1, "Age"], bins=range(65, 111), color=RED, alpha=0.8, label="admitted")
    ax.set_xlabel("Age")
    ax.set_ylabel("Patients")
    ax.legend(frameon=False)
    show(fig)
    st.write(
        "Most patients are in their late 60s and 70s. The share that is admitted grows with age: "
        "about 25% at 65-69 and about 40% after 90."
    )

with tab4:
    numbers = ["Age", "n_products", "has_second_injury", "fire_involved", "Alcohol", "Drug", "admitted"]
    st.write("**Summary statistics**")
    st.dataframe(df[numbers].describe().round(2))

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(df[numbers].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax)
    show(fig)
    st.write(
        "All correlations are weak. Age has the strongest one with `admitted` (0.11). "
        "Most of the information is in categorical columns like diagnosis, body part and product, "
        "and a correlation matrix cannot show those. The second tab shows them instead."
    )