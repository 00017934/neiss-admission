import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RED = "#c0392b"    # admitted
GREY = "#9fb3bd"   # went home

HOSPITAL_SIZE = {"S": "Small", "M": "Medium", "L": "Large", "V": "Very large"}

# charts get the same background and font as the app (see .streamlit/config.toml)
plt.rcParams.update({
    "figure.facecolor": "#f4f7f8",
    "axes.facecolor": "#f4f7f8",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


@st.cache_data
def load_data():
    df = pd.read_csv("data/neiss_65plus_prepared.csv")
    df["month"] = df["month"].astype(str)   # month is a category in the model, same as in the notebook
    return df


@st.cache_resource
def load_model():
    model = joblib.load("models/final_model.joblib")
    with open("models/model_info.json") as f:
        info = json.load(f)
    return model, info


@st.cache_data
def split_data():
    # same split as in the notebook (60/20/20, random_state=42), so the test set has the same patients
    df = load_data()
    X = df.drop(columns="admitted")
    y = df["admitted"]
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
    return X_train, X_val, X_test, y_train, y_val, y_test


# copied from the notebook, section 6
def make_preprocessor(numeric, binary, categorical):
    categorical_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100)),
    ])
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("bin", "passthrough", binary),
        ("cat", categorical_steps, categorical),
    ], sparse_threshold=0)


def admission_table(df, column):
    # number of patients and % admitted for each value of a column, most common first
    table = df.fillna({column: "Unknown"}).groupby(column)["admitted"].agg(patients="count", rate="mean")
    table["rate"] = (table["rate"] * 100).round(1)
    return table.sort_values("patients", ascending=False)


def short_name(product):
    # "BEDS OR BEDFRAMES, OTHER OR NOT SPECIFIED" -> "Beds"
    return product.split(" OR ")[0].split("(")[0].strip().capitalize()


def show(fig):
    st.pyplot(fig)
    plt.close(fig)   # without this every rerun keeps the old figure in memory