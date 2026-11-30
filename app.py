import streamlit as st

st.set_page_config(page_title="Who gets admitted?", layout="wide")

pages = {
    "The data": [
        st.Page("pages/overview.py", title="Overview", default=True),
    ],
}

st.sidebar.caption("6COSC017C Machine Learning, CW1, student 00017934")
st.navigation(pages).run()