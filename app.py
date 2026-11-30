import streamlit as st

st.set_page_config(page_title="Who gets admitted?", layout="wide")

pages = {
    "The data": [
        st.Page("pages/overview.py", title="Overview", default=True),
        st.Page("pages/explore.py", title="Exploring the data"),
        st.Page("pages/preparation.py", title="Data preparation"),
    ],
    "The model": [
        st.Page("pages/training.py", title="Training"),
        st.Page("pages/evaluation.py", title="Evaluation"),
        st.Page("pages/predict.py", title="Try a patient"),
    ],
}

st.sidebar.caption("6COSC017C Machine Learning, CW1, student 00017934")
st.sidebar.caption("Data: NEISS 2025, U.S. Consumer Product Safety Commission (public domain)")
st.sidebar.caption("Code: [GitHub repository](https://github.com/shakhnozaaytmuratova-create/neiss-admission)")
st.navigation(pages).run()