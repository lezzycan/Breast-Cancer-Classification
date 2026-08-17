"""
Breast Cancer Classification — Wisconsin Diagnostic dataset
===========================================================
Baseline Logistic Regression vs a tuned StandardScaler → PCA(10) → SVC(C=10)
pipeline (selected by GridSearchCV with recall scoring, 5-fold stratified CV).

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score

# ---------------------------------------------------------------- config
st.set_page_config(page_title="Breast Cancer Classifier — Wisconsin",
                   page_icon="🩺", layout="wide")

CARD, INK, MUTED, GRID = "#FFFFFF", "#1F2937", "#6B7280", "#E5E1DA"
BENIGN, MALIG = "#0D9488", "#E11D48"
BEN_BG, MAL_BG = "#F0FDFA", "#FFF1F2"


def light_fig(w=7.6, h=4.0):
    fig, ax = plt.subplots(figsize=(w, h), dpi=110)
    fig.patch.set_facecolor(CARD)
    ax.set_facecolor(CARD)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)
    return fig, ax


# ---------------------------------------------------------------- data + models
@st.cache_data(show_spinner="Loading dataset…")
def load_data() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).parent / "breast_cancer_dataset.csv")


@st.cache_resource(show_spinner="Training models…")
def train():
    df = load_data().drop(columns=["id"])
    # exactly as the notebook: labels mapped B->0, M->1, 80/20 stratified split
    y = df["diagnosis"].map({"B": 0, "M": 1}).to_numpy(dtype=int)
    Xdf = df.drop(columns=["diagnosis"]).astype("float64")
    feat = list(Xdf.columns)
    X = Xdf.to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = StandardScaler().fit(X_tr)
    lr = LogisticRegression().fit(scaler.transform(X_tr), y_tr)
    svc = Pipeline([("scaler", StandardScaler()),
                    ("pca", PCA(n_components=10)),
                    ("model", SVC(kernel="rbf", C=10, gamma="scale"))]
                   ).fit(X_tr, y_tr)

    def evaluate(predict):
        p_tr, p_te = predict(X_tr), predict(X_te)
        return {
            "acc_tr": accuracy_score(y_tr, p_tr),
            "acc_te": accuracy_score(y_te, p_te),
            "rec_mal": recall_score(y_te, p_te),            # sensitivity
            "rec_ben": recall_score(y_te, p_te, pos_label=0),  # specificity
            "cm": confusion_matrix(y_te, p_te),
        }

    metrics = {
        "lr": evaluate(lambda A: lr.predict(scaler.transform(A))),
        "svc": evaluate(svc.predict),
    }
    return {
        "feat": feat, "X": X, "y": y, "X_te": X_te, "y_te": y_te,
        "scaler": scaler, "lr": lr, "svc": svc, "metrics": metrics,
        "ben_mean": X[y == 0].mean(0), "ben_std": X[y == 0].std(0),
        "mal_mean": X[y == 1].mean(0),
        "n_ben": int((y == 0).sum()), "n_mal": int((y == 1).sum()),
    }


M = train()
MODELS = {"Tuned SVC + PCA (final model)": "svc",
          "Logistic Regression (baseline)": "lr"}


def parse_readings(text: str):
    cleaned = re.sub(r"[\[\]()]", " ", text)
    parts = [p for p in re.split(r"[,\s]+", cleaned.strip()) if p]
    try:
        vals = np.array([float(p) for p in parts], dtype=float)
    except ValueError:
        return None, "Couldn't read those values — numbers only, separated by commas or spaces."
    if len(vals) != 30:
        return None, f"Expected 30 measurements, got {len(vals)}."
    return vals, None


def load_random_sample():
    i = int(np.random.randint(len(M["X_te"])))
    st.session_state.input_txt = ", ".join(f"{v:g}" for v in M["X_te"][i])
    st.session_state.sample_str = st.session_state.input_txt
    st.session_state.sample_label = int(M["y_te"][i])


def verdict_card(malignant: bool, sub: str):
    color = MALIG if malignant else BENIGN
    bg = MAL_BG if malignant else BEN_BG
    label = "Malignant" if malignant else "Benign"
    st.markdown(
        f"""<div style="background:{bg};border:1px solid {color};
        border-radius:14px;padding:18px 22px;margin:6px 0 14px 0;">
        <span style="color:{color};font-size:1.55rem;font-weight:700;">
        Diagnosis — {label}</span><br>
        <span style="color:{MUTED};font-size:0.95rem;">{sub}</span></div>""",
        unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🩺 Breast Cancer Classifier")
    model_name = st.radio("Model", list(MODELS.keys()), key="model_radio")
    mkey = MODELS[model_name]
    mm = M["metrics"][mkey]
    st.markdown(
        f"- Test accuracy: **{mm['acc_te']*100:.2f}%**\n"
        f"- Malignant recall: **{mm['rec_mal']*100:.2f}%**\n"
        f"- Dataset: 569 tumours · 30 features\n"
        f"- Split: 80/20 stratified, `random_state=42`"
    )
    st.markdown(
        "The tuned pipeline was selected with **GridSearchCV** "
        "(5-fold stratified CV, scoring = *recall* — because a missed "
        "malignant tumour costs far more than a false alarm)."
    )
    st.caption("Educational demo on the Wisconsin Diagnostic dataset — "
               "not a medical device or diagnostic tool.")

tab_diag, tab_data, tab_models = st.tabs(
    ["🩺 Diagnose", "🔬 Inside the data", "📈 Baseline vs tuned"])

# ---------------------------------------------------------------- diagnose tab
with tab_diag:
    st.subheader("Run the predictive system")
    with st.expander("The 30 measurements, in order"):
        st.caption(", ".join(M["feat"]))

    ca, cb = st.columns([2.4, 1], gap="medium")
    with ca:
        txt = st.text_area(
            "30 tumour measurements (comma or space separated)",
            key="input_txt", height=130,
            placeholder="17.99, 10.38, 122.8, 1001.0, … (30 values, in the order above)")
    with cb:
        st.button("🎲 Random unseen test sample",
                  key="random_btn", on_click=load_random_sample)
        go = st.button("Classify →", key="predict_btn", type="primary")

    if go and txt.strip():
        vals, err = parse_readings(txt)
        if err:
            st.error(err)
        else:
            if mkey == "svc":
                pred = int(M["svc"].predict(vals.reshape(1, -1))[0])
                margin = float(M["svc"].decision_function(vals.reshape(1, -1))[0])
                sub = (f"{model_name} · decision score {margin:+.2f} "
                       f"(positive → malignant side of the boundary)")
            else:
                xs = M["scaler"].transform(vals.reshape(1, -1))
                pred = int(M["lr"].predict(xs)[0])
                prob = float(M["lr"].predict_proba(xs)[0, 1])
                sub = f"{model_name} · malignant probability {prob*100:.1f}%"
            verdict_card(pred == 1, sub)

            if st.session_state.get("sample_str") == txt:
                actual = st.session_state.sample_label
                name = "Malignant" if actual == 1 else "Benign"
                ok = actual == pred
                st.markdown(f"Actual label from the held-out test set: "
                            f"**{name}** — {'correct ✓' if ok else 'missed ✗'}")

            # what drives this call: top deviations from the benign average
            z = (vals - M["ben_mean"]) / M["ben_std"]
            toward_mal = np.sign(M["mal_mean"] - M["ben_mean"])
            top = np.argsort(-np.abs(z))[:8][::-1]
            colors = [MALIG if z[i] * toward_mal[i] > 0 else BENIGN for i in top]
            fig, ax = light_fig(8.2, 3.6)
            ax.barh([M["feat"][i] for i in top], z[top], color=colors, height=0.62)
            ax.axvline(0, color=INK, lw=0.9)
            ax.grid(axis="x", color=GRID, lw=0.7)
            ax.set_xlabel("standard deviations from the benign average",
                          color=MUTED, fontsize=9.5)
            ax.set_title("What drives this call — largest deviations",
                         color=INK, fontsize=11, loc="left", pad=10)
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Rose bars push toward malignant (deviation in the "
                       "malignant direction); teal bars pull toward benign.")
    elif go:
        st.warning("Paste 30 measurements first, or load a random sample.")
    else:
        st.info("Load a random unseen test sample — or paste 30 measurements — "
                "then hit **Classify** to get a verdict and see which features "
                "drive it.")

# ---------------------------------------------------------------- data tab
with tab_data:
    c1, c2 = st.columns([1.5, 1], gap="large")
    with c1:
        st.subheader("Two populations, mostly separable")
        i1, i2 = M["feat"].index("radius_mean"), M["feat"].index("concave points_mean")
        fig, ax = light_fig(6.6, 4.4)
        for cls, color, name in [(0, BENIGN, f"Benign (n={M['n_ben']})"),
                                 (1, MALIG, f"Malignant (n={M['n_mal']})")]:
            sel = M["y"] == cls
            ax.scatter(M["X"][sel, i1], M["X"][sel, i2], s=26, c=color,
                       alpha=0.65, edgecolors="none", label=name)
        ax.set_xlabel("radius_mean", color=MUTED, fontsize=10)
        ax.set_ylabel("concave points_mean", color=MUTED, fontsize=10)
        ax.grid(color=GRID, lw=0.7)
        leg = ax.legend(frameon=True, fontsize=9)
        leg.get_frame().set_facecolor(CARD)
        leg.get_frame().set_edgecolor(GRID)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Just two of the 30 measurements already separate most "
                   "tumours — the models use all 30.")
    with c2:
        st.subheader("Class balance")
        fig, ax = light_fig(4.6, 1.5)
        ax.barh([0], [M["n_ben"]], color=BENIGN, height=0.55)
        ax.barh([0], [M["n_mal"]], left=[M["n_ben"]], color=MALIG, height=0.55)
        ax.text(M["n_ben"] / 2, 0, f"Benign {M['n_ben']}", ha="center",
                va="center", color="white", fontsize=10, fontweight="bold")
        ax.text(M["n_ben"] + M["n_mal"] / 2, 0, f"Malignant {M['n_mal']}",
                ha="center", va="center", color="white", fontsize=10,
                fontweight="bold")
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)
        st.markdown(
            "569 fine-needle-aspirate samples. The slight imbalance is why "
            "the notebook tracks **recall**, not just accuracy — and why "
            "the grid search optimises for it."
        )

    st.subheader("Where the classes differ most")
    ov_mean, ov_std = M["X"].mean(0), M["X"].std(0)
    zb = (M["ben_mean"] - ov_mean) / ov_std
    zm = (M["mal_mean"] - ov_mean) / ov_std
    order = np.argsort(-np.abs(zm - zb))[:10][::-1]
    fig, ax = light_fig(8.4, 4.2)
    names = [M["feat"][i] for i in order]
    ax.hlines(names, zb[order], zm[order], color=GRID, lw=2.5, zorder=1)
    ax.scatter(zb[order], names, s=52, c=BENIGN, zorder=2, label="Benign mean")
    ax.scatter(zm[order], names, s=52, c=MALIG, zorder=2, label="Malignant mean")
    ax.axvline(0, color=INK, lw=0.9)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_xlabel("standardised class mean (dataset SDs from overall average)",
                  color=MUTED, fontsize=9.5)
    leg = ax.legend(frameon=True, fontsize=9, loc="lower right")
    leg.get_frame().set_facecolor(CARD)
    leg.get_frame().set_edgecolor(GRID)
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------- models tab
with tab_models:
    st.subheader("Same holdout, two models")
    cols = st.columns(2, gap="large")
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("cm", ["#EEF2FF", "#3730A3"])
    for col, (name, key) in zip(cols, MODELS.items()):
        met = M["metrics"][key]
        with col:
            st.markdown(f"#### {name}")
            a, b, c = st.columns(3)
            a.metric("Test accuracy", f"{met['acc_te']*100:.1f}%")
            b.metric("Malignant recall", f"{met['rec_mal']*100:.1f}%")
            c.metric("Benign recall", f"{met['rec_ben']*100:.1f}%")
            cm = met["cm"]
            fig, ax = plt.subplots(figsize=(3.9, 3.2), dpi=110)
            fig.patch.set_facecolor(CARD)
            ax.imshow(cm, cmap=cmap, vmin=0, vmax=cm.max())
            for i in range(2):
                for j in range(2):
                    tcol = "white" if cm[i, j] > cm.max() / 2 else INK
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            fontsize=15, fontweight="bold", color=tcol)
            ax.set_xticks([0, 1], ["Benign", "Malignant"])
            ax.set_yticks([0, 1], ["Benign", "Malignant"])
            ax.set_xlabel("Predicted", color=MUTED, fontsize=9.5)
            ax.set_ylabel("Actual", color=MUTED, fontsize=9.5)
            ax.tick_params(colors=MUTED, labelsize=9, length=0)
            for s in ax.spines.values():
                s.set_color(GRID)
            st.pyplot(fig)
            plt.close(fig)
    st.caption(
        "Grid search over C, gamma and PCA components (5-fold stratified CV, "
        "scoring = recall) selected C=10, gamma='scale', n_components=10. "
        "On this holdout the tuned pipeline matches the strong baseline — "
        "an honest result worth reporting as-is."
    )
