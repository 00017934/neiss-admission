import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay,
                             confusion_matrix, f1_score, precision_score, recall_score)

from utils import RED, GREY, load_model, split_data, show

model, info = load_model()
features = info["features"]
X_train, X_val, X_test, y_train, y_val, y_test = split_data()

st.title("Evaluation")
st.write(
    f"The test set ({len(X_test):,} patients) was used only once, at the very end. "
    "The model, its settings and the threshold were all chosen on the validation set before that."
)

st.header("All models on the test set")
test = pd.read_csv("models/test_results.csv", index_col=0)
st.dataframe(test.round(3))
st.write(
    "The baseline always says \"went home\". It gets 67% accuracy without finding a single admitted patient, "
    "which is why accuracy is not used to compare the models. XGBoost and Random Forest are almost the same here. "
    "XGBoost had been chosen on the validation set, and the choice was not changed after seeing the test results."
)

st.divider()

st.header("The final model with your own threshold")
st.write(
    "The model gives each patient a probability of admission and says \"admitted\" when it is above the threshold. "
    f"The notebook kept {info['threshold']}. Move the slider to see the trade-off."
)

threshold = st.slider("Threshold", 0.10, 0.90, float(info["threshold"]), 0.01)
probability = model.predict_proba(X_test[features])[:, 1]
predicted = (probability >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
recall = recall_score(y_test, predicted)
precision = precision_score(y_test, predicted, zero_division=0)

left, right = st.columns([1, 1.3])
with left:
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay.from_predictions(y_test, predicted, display_labels=["home", "admitted"],
                                            cmap="Reds", colorbar=False, ax=ax)
    show(fig)

with right:
    st.metric("Recall (admitted patients found)", f"{recall * 100:.1f}%")
    st.metric("Precision (\"admitted\" predictions that were right)", f"{precision * 100:.1f}%")
    st.metric("F1", f"{f1_score(y_test, predicted):.3f}")
    st.write(
        f"Out of {tp + fn:,} patients who were admitted, the model finds **{tp:,}** and misses **{fn:,}**. "
        f"It also gives **{fp:,}** false alarms among the {tn + fp:,} patients who went home."
    )

st.caption("The black dot on both curves shows where the chosen threshold is.")
c1, c2 = st.columns(2)
with c1:
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(model, X_test[features], y_test, name="XGBoost", ax=ax)
    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", label="random guess")
    ax.scatter(fp / (fp + tn), recall, color="black", zorder=3, label=f"threshold {threshold:.2f}")
    ax.set_title("ROC curve")
    ax.legend(frameon=False, loc="lower right")
    show(fig)
with c2:
    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_estimator(model, X_test[features], y_test, name="XGBoost", ax=ax)
    ax.axhline(y_test.mean(), color=GREY, linestyle="--", label="random guess")
    ax.scatter(recall, precision, color="black", zorder=3, label=f"threshold {threshold:.2f}")
    ax.set_title("Precision-recall curve")
    ax.legend(frameon=False)
    show(fig)

st.divider()

st.header("What the model relies on")
importance = pd.read_csv("models/permutation_importance.csv", index_col=0).sort_values("mean F1 drop")
colors = [RED if f in features else GREY for f in importance.index]

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(importance.index, importance["mean F1 drop"], xerr=importance["std"], color=colors)
ax.set_xlabel("How much F1 drops when the column is shuffled (validation set)")
show(fig)
st.write(
    "Shuffling the diagnosis costs the most F1, then the body part and the product. "
    "The grey features changed F1 by less than 0.003, so they were removed from the final model. "
    "This also means the final model does not use race or ethnicity."
)

st.header("Does it work equally well for everyone?")
group = st.radio("Compare by", ["sex_label", "race_label"], horizontal=True)
check = pd.DataFrame({group: X_test[group].fillna("Unknown"), "actual": y_test, "predicted": predicted})

rows = []
for value, part in check.groupby(group):
    rows.append({
        group: value,
        "patients": len(part),
        "recall": recall_score(part["actual"], part["predicted"], zero_division=0),
        "precision": precision_score(part["actual"], part["predicted"], zero_division=0),
        "F1": f1_score(part["actual"], part["predicted"], zero_division=0),
    })
st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
st.caption("The numbers follow the threshold slider above. Groups with only a few hundred patients "
           "give unstable results, so small differences there should not be over-read.")