import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

from utils import RED, GREY, load_model, split_data, make_preprocessor, show

_, info = load_model()
features = info["features"]
X_train, X_val, X_test, y_train, y_val, y_test = split_data()

st.title("Training")
st.write(
    "Four models were tuned with `GridSearchCV` on the training set (5-fold stratified cross-validation, "
    "scoring = F1). All of them use class weights, because only a third of the patients were admitted."
)

# results from the notebook, section 8
tuning = pd.DataFrame({
    "model": ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"],
    "grid": ["C: 0.01, 0.1, 1, 10, 100",
             "max_depth: 8, 12, 16, 20 / min_samples_leaf: 20, 50, 100 / ccp_alpha: 0, 0.0001, 0.0003",
             "200 trees / max_depth: 20, None / min_samples_leaf: 3, 5, 10",
             "n_estimators: 300, 600 / max_depth: 4, 6, 8 / learning_rate: 0.05, 0.1"],
    "best": ["C = 100", "max_depth 20, min_samples_leaf 20, ccp_alpha 0.0001",
             "max_depth None, min_samples_leaf 5", "600 trees, max_depth 4, learning_rate 0.1"],
    "CV F1": [0.6008, 0.6038, 0.6155, 0.6199],
})
st.table(tuning.set_index("model"))

st.subheader("Training F1 vs validation F1")
results = pd.read_csv("models/validation_results.csv", index_col=0)
results = results[["train F1", "F1"]].rename(columns={"F1": "validation F1"})

fig, ax = plt.subplots(figsize=(9, 3.4))
results.plot(kind="bar", ax=ax, color=[GREY, RED], rot=0)
ax.set_ylim(0.5, 0.72)
ax.set_xlabel("")
ax.set_ylabel("F1")
ax.legend(frameon=False)
show(fig)

st.write(
    "Before tuning, the tree and the forest had a training F1 of almost 1.0 but only 0.51 and 0.58 on validation, "
    "so they had memorised the training patients. After tuning the gap is much smaller. XGBoost has the best "
    "validation F1 and overfits less than the forest, so it was chosen as the final model."
)
st.write(
    "Permutation importance then showed that six features did not help, so the final XGBoost was trained again "
    f"on {len(features)} features: " + ", ".join(features) + "."
)

st.divider()

st.header("Train a tree yourself")
st.write(
    f"This decision tree is trained right now on the {len(X_train):,} training patients, with the same "
    "features and preprocessing as the final model. Change the settings and compare training and validation F1."
)

c1, c2, c3 = st.columns(3)
depth = c1.slider("max_depth", 1, 15, 3)
leaf = c2.slider("min_samples_leaf", 1, 500, 50)
balanced = c3.checkbox("class_weight = 'balanced'", value=True)

if balanced:
    weights = "balanced"
else:
    weights = None

categorical = [f for f in features if f not in ["Age", "has_second_injury"]]
tree_model = Pipeline([
    ("prep", make_preprocessor(["Age"], ["has_second_injury"], categorical)),
    ("model", DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, class_weight=weights, random_state=42)),
])
tree_model.fit(X_train[features], y_train)

train_f1 = f1_score(y_train, tree_model.predict(X_train[features]))
val_pred = tree_model.predict(X_val[features])
val_f1 = f1_score(y_val, val_pred)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Train F1", f"{train_f1:.3f}")
m2.metric("Validation F1", f"{val_f1:.3f}", f"{val_f1 - train_f1:+.3f} vs train", delta_color="off")
m3.metric("Validation recall", f"{recall_score(y_val, val_pred):.3f}")
m4.metric("Validation precision", f"{precision_score(y_val, val_pred, zero_division=0):.3f}")

if not balanced:
    st.warning("Without class weights the tree prefers 'went home', look at the recall.")

if depth <= 3:
    # "cat__diagnosis_clean_FRACTURE" -> "diagnosis_clean_FRACTURE"
    names = [name.split("__")[1] for name in tree_model.named_steps["prep"].get_feature_names_out()]

    fig, ax = plt.subplots(figsize=(6 + depth * 4, 2 + depth * 2))
    plot_tree(tree_model.named_steps["model"], feature_names=names, class_names=["home", "admitted"],
              filled=True, rounded=True, impurity=False, proportion=True, precision=2, fontsize=9, ax=ax)
    show(fig)
    st.caption(
        "For one-hot columns like `diagnosis_clean_FRACTURE <= 0.5`, True (left) means *not* a fracture. "
        "`value` shows the share of each class in the box. With class weights these shares are weighted, "
        "so the first box is 50/50 although only 33% were admitted. Age is scaled, so its split values are not in years."
    )
else:
    st.caption("The tree is too big to draw, set max_depth to 3 or less to see it.")