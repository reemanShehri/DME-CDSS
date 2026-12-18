# -*- coding: utf-8 -*-
import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

import config
from model_loader import load_models
from inference import predict_structured, predict_oct, predict_multimodal
from explain import explain_eye, contribution_chart

BASE_DIR = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(BASE_DIR, "results")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
EXPLANATIONS_DIR = os.path.join(RESULTS_DIR, "explanations")

DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
MANIFEST_PATH = os.path.join(PROCESSED_DIR, "baseline_oct_manifest.csv")
SPLIT_PATH = os.path.join(PROCESSED_DIR, "eye_split_manifest.csv")

# Replace these with the real meaning of the codes in your dataset.
GENDER_LABELS = {1: "Code 1", 2: "Code 2"}
ANTIVEGF_LABELS = {1: "Category 1", 2: "Category 2", 3: "Category 3"}
PRESENCE_LABELS = {0: "Absent", 1: "Present"}

st.set_page_config(
    page_title="DME Clinical Decision Support",
    page_icon=":material/ophthalmology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Appearance (Light / Dark). The choice lives in the sidebar radio (key="appearance").
# On rerun the widget value is already in session_state, so the CSS below uses it.
# ---------------------------------------------------------------------------
try:
    _system_theme = st.context.theme.type  # "light" / "dark" on recent Streamlit
except Exception:
    _system_theme = "light"
_default_mode = "Dark" if _system_theme == "dark" else "Light"
MODE = st.session_state.get("appearance", _default_mode)

PALETTES = {
    "Light": dict(bg="#F6F8FA", surface="#E8EEF3", text="#17212B", muted="#5B6B78",
                  border="#CBD5DD", accent="#1F6F8B", on_accent="#FFFFFF", chart_filter="none", dark=False),
    "Dark": dict(bg="#0F171E", surface="#17232D", text="#E3EAF0", muted="#9FB0BD",
                 border="#2B3A46", accent="#6BBBD6", on_accent="#0F171E",
                 chart_filter="invert(0.9) hue-rotate(180deg)", dark=True),
}
P = PALETTES.get(MODE, PALETTES["Light"])

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');

/* Font: applied to text elements only, never to icon spans (that broke the Material icons). */
html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp button, .stApp input, .stApp textarea {
    font-family: 'IBM Plex Sans', system-ui, sans-serif;
}
h1 { font-weight: 600; letter-spacing: -0.01em; }
h2, h3 { font-weight: 600; }
.block-container { padding-top: 2rem; max-width: 1280px; }

/* Surfaces */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"] {
    background-color: %(bg)s; color: %(text)s;
}
[data-testid="stSidebar"], [data-testid="stSidebar"] > div { background-color: %(surface)s; }

/* Text */
.stApp :is(p, h1, h2, h3, h4, h5, h6, label, li, td, th, summary),
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] { color: %(text)s; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: %(muted)s; }

/* Inputs */
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {
    background-color: %(surface)s; border-color: %(border)s;
}
[data-baseweb="input"] input, [data-baseweb="select"] div, [data-baseweb="select"] span {
    color: %(text)s; -webkit-text-fill-color: %(text)s;
}
[data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul { background-color: %(surface)s; }
[data-baseweb="popover"] li { color: %(text)s; }
[data-testid="stNumberInput"] button { background-color: %(surface)s; color: %(text)s; }
[data-testid="stFileUploaderDropzone"] { background-color: %(surface)s; }
[data-testid="stFileUploaderDropzone"] * { color: %(text)s; }
button[kind="secondary"] { background-color: %(surface)s; color: %(text)s; border-color: %(border)s; }

/* Containers */
[data-testid="stExpander"] details { background-color: %(surface)s; border-color: %(border)s; }
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stForm"] { border-color: %(border)s; }
[data-testid="stSidebar"] hr, hr { border-color: %(border)s; }

/* Tables (HTML tables, so they follow the palette) */
[data-testid="stTable"] table { background-color: transparent; color: %(text)s; width: 100%%; }
[data-testid="stTable"] th { background-color: %(surface)s; font-weight: 600; }
[data-testid="stTable"] th, [data-testid="stTable"] td { border-color: %(border)s !important; }
[data-testid="stTable"] { overflow-x: auto; }

/* Charts */
[data-testid="stVegaLiteChart"] { filter: %(chart_filter)s; }

/* Accent */
[data-baseweb="tab-list"] { gap: 4px; }
button[data-baseweb="tab"] { padding: 8px 16px; }
button[data-baseweb="tab"][aria-selected="true"] { color: %(accent)s; }
button[data-baseweb="tab"]:focus-visible { outline: 2px solid %(accent)s; outline-offset: -2px; box-shadow: none; }
[data-baseweb="tab-highlight"] { background-color: %(accent)s !important; }
button[kind="primary"], button[kind="primaryFormSubmit"] {
    background-color: %(accent)s; border-color: %(accent)s; color: %(on_accent)s;
}
[data-testid="stProgress"] [role="progressbar"] > div > div { background-color: %(accent)s; }

/* Custom pieces */
.notice {
    border-left: 3px solid %(accent)s; background: rgba(128, 128, 128, 0.12);
    padding: 10px 14px; border-radius: 4px; font-size: 0.92rem; margin: 6px 0 14px 0;
}
.notice.caution { border-left-color: #B7791F; background: rgba(183, 121, 31, 0.14); }
.result-class { font-size: 1.6rem; font-weight: 600; margin: 2px 0 8px 0; }
.result-note { font-size: 0.85rem; opacity: 0.75; }
</style>
""" % {k: v for k, v in P.items() if k != "dark"}

st.markdown(CSS, unsafe_allow_html=True)


def notice(text: str, caution: bool = False):
    cls = "notice caution" if caution else "notice"
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


def show_df(df: pd.DataFrame, index: bool = False):
    """Render a table as HTML so it follows the Light/Dark palette."""
    df = df.copy()
    if index:
        st.table(df)
        return
    try:
        st.table(df.style.hide(axis="index"))
    except Exception:
        st.table(df.reset_index(drop=True))


@st.cache_resource
def get_models():
    return load_models()


try:
    models = get_models()
    model_error = None
except Exception as e:
    models = None
    model_error = str(e)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### DME Clinical Decision Support")
    if models is not None:
        st.success("Models loaded", icon=":material/check_circle:")
    else:
        st.error(f"Models not available: {model_error}", icon=":material/error:")

    st.markdown("**Task**")
    st.caption("Eye-level classification of the dataset-defined Continue Injection (CI) label from baseline data.")
    st.markdown("**Models**")
    st.caption("Structured clinical variables, OCT image, and a multimodal model that combines both.")
    st.divider()
    st.radio(
        "Appearance",
        ["Light", "Dark"],
        index=0 if _default_mode == "Light" else 1,
        horizontal=True,
        key="appearance",
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("DME Clinical Decision Support")
st.caption("Research prototype for predicting the Continue Injection (CI) label per eye, with saved explanations.")
notice(
    "<b>Research use only.</b> This prototype is not a medical device and must not be used to make clinical decisions.",
    caution=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    ":material/dashboard: Cohort overview",
    ":material/stethoscope: New eye prediction",
    ":material/compare_arrows: Model comparison",
    ":material/psychology: Explainability",
])

# ============ TAB 1: Cohort overview ============
with tab1:
    st.subheader("Cohort overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Eyes", config.STATS_EYES, border=True)
    c2.metric("Patients", config.STATS_PATIENTS, border=True)
    c3.metric("CI = 1", config.STATS_CI_1, border=True)
    c4.metric("CI = 0", config.STATS_CI_0, border=True)

    manifest_df = pd.read_csv(MANIFEST_PATH) if os.path.exists(MANIFEST_PATH) else None
    split_df = pd.read_csv(SPLIT_PATH) if os.path.exists(SPLIT_PATH) else None

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.markdown("**CI label distribution (eyes)**")
            ci_df = pd.DataFrame({"Class": ["CI = 0", "CI = 1"], "Eyes": [config.STATS_CI_0, config.STATS_CI_1]})
            st.bar_chart(ci_df, x="Class", y="Eyes")
    with col_b:
        with st.container(border=True):
            st.markdown("**Train / validation / test split (eyes)**")
            if split_df is not None and "split" in split_df.columns:
                st.bar_chart(split_df["split"].value_counts())
            else:
                st.info("Split file not found: data/processed/eye_split_manifest.csv")

    if manifest_df is not None:
        st.markdown("#### Image data quality")
        x, y, z = st.columns(3)
        x.metric("Patients in manifest",
                 manifest_df["patient_id"].nunique() if "patient_id" in manifest_df.columns else "-", border=True)
        y.metric("Readable images",
                 int(manifest_df["readable"].sum()) if "readable" in manifest_df.columns else "-", border=True)
        z.metric("Missing images",
                 int((manifest_df["matching_file_count"] == 0).sum()) if "matching_file_count" in manifest_df.columns else "-",
                 border=True)

        if "width" in manifest_df.columns and "height" in manifest_df.columns:
            dims = manifest_df[["width", "height"]].dropna().value_counts().head(5).reset_index(name="Images")
            st.markdown("**Most common image sizes (pixels)**")
            show_df(dims)

    comp_path = os.path.join(METRICS_DIR, "final_test_model_comparison.csv")
    if os.path.exists(comp_path):
        st.markdown("#### Test-set performance")
        show_df(pd.read_csv(comp_path))

# ============ TAB 2: Prediction ============
def render_result(col, title, res, threshold, note):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.markdown(f'<div class="result-class">CI = {res["class"]}</div>', unsafe_allow_html=True)
            prob = float(res["probability"])
            st.progress(min(max(prob, 0.0), 1.0), text=f"Estimated P(CI = 1): {prob:.3f}")
            st.markdown(f'<div class="result-note">Decision threshold {threshold}<br>{note}</div>',
                        unsafe_allow_html=True)


with tab2:
    st.subheader("New eye prediction")
    st.caption("Enter the clinical variables and upload the baseline OCT image of the same eye.")

    with st.form("prediction_form"):
        st.markdown("#### 1. Clinical variables")
        c1, c2, c3 = st.columns(3)
        with c1:
            age_avail = st.checkbox("Age available", value=True, key="age_avail")
            age = st.number_input("Age (years)", 0.0, 120.0, 60.0, key="age", disabled=not age_avail)
        with c2:
            preva_avail = st.checkbox("PreVA available", value=True, key="preva_avail")
            preva = st.number_input("Pre-treatment VA (PreVA)", 0.0, 2.0, 0.5, key="preva", disabled=not preva_avail)
        with c3:
            precst_avail = st.checkbox("PreCST available", value=True, key="precst_avail")
            precst = st.number_input("Pre-treatment CST (PreCST)", 0.0, 2000.0, 350.0, key="precst",
                                     disabled=not precst_avail)

        c4, c5 = st.columns(2)
        with c4:
            gender = st.selectbox("Gender", list(GENDER_LABELS), format_func=GENDER_LABELS.get, key="gender")
        with c5:
            anti_vegf = st.selectbox("Recorded anti-VEGF category", list(ANTIVEGF_LABELS),
                                     format_func=ANTIVEGF_LABELS.get, key="antivegf")

        st.markdown("#### 2. Baseline OCT biomarkers")
        c6, c7, c8, c9 = st.columns(4)
        with c6:
            preirf = st.radio("Intraretinal fluid (PreIRF)", list(PRESENCE_LABELS),
                              format_func=PRESENCE_LABELS.get, horizontal=True, key="preirf")
        with c7:
            presrf = st.radio("Subretinal fluid (PreSRF)", list(PRESENCE_LABELS),
                              format_func=PRESENCE_LABELS.get, horizontal=True, key="presrf")
        with c8:
            preped = st.radio("Pigment epithelial detachment (PrePED)", list(PRESENCE_LABELS),
                              format_func=PRESENCE_LABELS.get, horizontal=True, key="preped")
        with c9:
            prehrf = st.radio("Hyperreflective foci (PreHRF)", list(PRESENCE_LABELS),
                              format_func=PRESENCE_LABELS.get, horizontal=True, key="prehrf")

        st.markdown("#### 3. Baseline OCT image")
        uploaded_file = st.file_uploader("Upload a PNG or JPG image", type=["png", "jpg", "jpeg"], key="oct_upload")

        submit = st.form_submit_button("Run prediction", icon=":material/play_arrow:", type="primary")

    if submit:
        if models is None:
            st.error("Models are not available. Check the sidebar for details.", icon=":material/error:")
        elif uploaded_file is None:
            st.warning("Upload an OCT image to run the prediction.", icon=":material/upload_file:")
        else:
            try:
                image = Image.open(uploaded_file)
                image.load()
                values = {
                    "age": age if age_avail else float("nan"),
                    "preva": preva if preva_avail else float("nan"),
                    "precst": precst if precst_avail else float("nan"),
                    "gender": gender, "anti-vegf": anti_vegf,
                    "preirf": preirf, "presrf": presrf,
                    "preped": preped, "prehrf": prehrf,
                }
                with st.spinner("Running models and generating explanations for this eye..."):
                    res_struct = predict_structured(models["rf"], models["preprocessor"], values)
                    res_oct = predict_oct(models["oct"], image)
                    res_mm = predict_multimodal(models["multimodal"], models["preprocessor"], image, values)
                    explanations = explain_eye(models, image, values)
                # Kept in session_state so the results survive reruns (e.g. switching Light/Dark).
                st.session_state["pred"] = {
                    "image": image, "values": values,
                    "structured": res_struct, "oct": res_oct, "multimodal": res_mm,
                    "explain": explanations,
                }
            except Exception as e:
                st.error(f"Prediction failed: {e}", icon=":material/error:")

    pred = st.session_state.get("pred")
    if pred:
        st.divider()
        st.markdown("#### Results")
        res_struct, res_oct, res_mm = pred["structured"], pred["oct"], pred["multimodal"]

        classes = {res_struct["class"], res_oct["class"], res_mm["class"]}
        if len(classes) == 1:
            st.success(f"All three models predict CI = {next(iter(classes))}.", icon=":material/check_circle:")
        else:
            st.warning("The models disagree. Interpret this case with extra caution.", icon=":material/warning:")

        r1, r2, r3 = st.columns(3)
        render_result(r1, "Structured model", res_struct, config.THRESHOLD_STRUCTURED, "Uses clinical variables only.")
        render_result(r2, "OCT model", res_oct, config.THRESHOLD_OCT, "Uses the uploaded image only.")
        render_result(r3, "Multimodal model", res_mm, config.THRESHOLD_MULTIMODAL, "Combines the image and clinical variables.")

        img_col, sum_col = st.columns([1, 2])
        with img_col:
            st.image(pred["image"], caption="Uploaded OCT image", width="stretch")
        with sum_col:
            st.markdown("**Inputs used**")
            show_df(pd.DataFrame([pred["values"]]).T.rename(columns={0: "Value"}), index=True)
        st.caption("Open the Explainability tab to see why the models gave these predictions for this eye.")

# ============ TAB 3: Model comparison ============
with tab3:
    st.subheader("Model comparison on the test set")
    comparison_path = os.path.join(METRICS_DIR, "final_test_model_comparison.csv")
    if os.path.exists(comparison_path):
        comp_df = pd.read_csv(comparison_path)
        show_df(comp_df)

        metrics = [m for m in ["ROC-AUC", "Balanced Accuracy", "Sensitivity", "Specificity"] if m in comp_df.columns]
        if metrics and "Model" in comp_df.columns:
            cols = st.columns(2)
            for i, metric in enumerate(metrics):
                with cols[i % 2]:
                    with st.container(border=True):
                        st.markdown(f"**{metric}**")
                        st.bar_chart(comp_df[["Model", metric]].set_index("Model"))
    else:
        st.warning("Model comparison file not found.")

    st.subheader("Paired patient-level bootstrap comparisons")
    bootstrap_path = os.path.join(METRICS_DIR, "patient_cluster_bootstrap_paired_comparisons.csv")
    if os.path.exists(bootstrap_path):
        show_df(pd.read_csv(bootstrap_path))
    else:
        st.warning("Bootstrap comparison file not found.")

# ============ TAB 4: Explainability ============
CASE_LABELS = {
    "TP": "True positive",
    "TN": "True negative",
    "FP": "False positive",
    "FN": "False negative",
}


def gradcam_caption(fname: str) -> str:
    parts = os.path.splitext(fname)[0].split("_")
    if len(parts) >= 3:
        return f"{CASE_LABELS.get(parts[1], parts[1])}, eye {parts[2]}"
    return fname


def safe_image(path, caption, max_width=1200):
    try:
        img = Image.open(path)
        if max(img.size) > max_width:
            img.thumbnail((max_width, max_width))
        st.image(img, caption=caption, width="stretch")
    except Exception as e:
        st.warning(f"Could not load image: {caption} ({e})")


def show_table(path, title):
    with st.expander(title):
        if os.path.exists(path):
            show_df(pd.read_csv(path))
        else:
            st.warning("File not found.")


def render_eye_explanations(pred):
    ex = pred["explain"]
    values = pred["values"]
    notice("Computed for the eye you just entered and its uploaded image. "
           "These explain how the models behave on this input. They do not establish clinical causation.")

    e_struct, e_oct, e_mm = st.tabs(["Structured model (SHAP)", "OCT model (Grad-CAM)", "Multimodal model"])

    with e_struct:
        d = ex["shap"]
        if "error" in d:
            st.warning(d["error"], icon=":material/warning:")
        else:
            st.markdown("**How each variable moved the structured model's prediction**")
            st.caption("SHAP values in probability units. Orange pushes towards CI = 1, blue towards CI = 0. "
                       f"Starting from the average prediction ({d['base']:.3f}), the contributions add up to "
                       f"P(CI = 1) = {d['probability']:.3f}.")
            fig = contribution_chart(d["labels"], d["contrib"], P, "Contribution to P(CI = 1)")
            st.pyplot(fig)
            plt.close(fig)
            with st.expander("Show all values"):
                tbl = pd.DataFrame({"Feature": d["labels"], "SHAP": [round(c, 4) for c in d["contrib"]]})
                tbl = tbl.reindex(tbl["SHAP"].abs().sort_values(ascending=False).index)
                show_df(tbl)

    with e_oct:
        d = ex["gradcam_oct"]
        if "error" in d:
            st.warning(d["error"], icon=":material/warning:")
        else:
            c1, c2 = st.columns(2)
            c1.image(pred["image"], caption="Uploaded OCT image", width="stretch")
            c2.image(d["overlay"], caption="Grad-CAM for CI = 1", width="stretch")
            st.caption("Warmer colors mark regions that raised the OCT model's CI = 1 score. "
                       "Grad-CAM is a coarse localization (about a 7 x 7 grid), not a segmentation of lesions.")

    with e_mm:
        d1, d2 = ex["gradcam_mm"], ex["ablation"]
        left, right = st.columns(2)
        with left:
            st.markdown("**Image branch (Grad-CAM)**")
            if "error" in d1:
                st.warning(d1["error"], icon=":material/warning:")
            else:
                st.image(d1["overlay"], caption="Grad-CAM for CI = 1 (multimodal model)", width="stretch")
        with right:
            st.markdown("**Clinical branch (feature ablation)**")
            if "error" in d2:
                st.warning(d2["error"], icon=":material/warning:")
            else:
                st.caption("Change in P(CI = 1) when a variable is replaced by a neutral reference value. "
                           "This is an approximation, not SHAP. "
                           f"Multimodal P(CI = 1) = {d2['probability']:.3f}.")
                fig = contribution_chart(d2["labels"], d2["contrib"], P, "Change in P(CI = 1)")
                st.pyplot(fig)
                plt.close(fig)


with tab4:
    sec_eye, sec_saved = st.tabs(["This eye", "Study-level (saved)"])

    with sec_eye:
        st.subheader("Explanations for the current eye")
        _pred = st.session_state.get("pred")
        if _pred and "explain" in _pred:
            render_eye_explanations(_pred)
        else:
            st.info("Run a prediction in the New eye prediction tab first. The explanations for that eye will appear here.",
                    icon=":material/info:")

    with sec_saved:
        st.subheader("Saved study explanations")
        notice("These are research explanations saved from the study. They are not generated for a newly uploaded eye.",
               caution=True)

        t_gc, t_shap, t_tables, t_mm = st.tabs(["Grad-CAM (OCT)", "SHAP plots", "SHAP tables", "Multimodal"])

        with t_gc:
            st.caption("Regions of the OCT image that most influenced the OCT model, for one example of each outcome type.")
            gradcam_files = [
                "gradcam_TP_0000-0107R.png",
                "gradcam_TN_0000-0661R.png",
                "gradcam_FP_0000-0567L.png",
                "gradcam_FN_0000-0431L.png",
            ]
            cols = st.columns(2)
            for idx, fname in enumerate(gradcam_files):
                fpath = os.path.join(FIGURES_DIR, fname)
                if os.path.exists(fpath):
                    with cols[idx % 2]:
                        safe_image(fpath, gradcam_caption(fname))

        with t_shap:
            st.caption("How each clinical variable pushes the structured model's prediction.")
            shap_figs = {
                "shap_structured_summary.png": "Summary",
                "shap_structured_beeswarm.png": "Beeswarm",
                "shap_structured_importance_bar.png": "Feature importance",
                "shap_dependence_numeric_preva.png": "Dependence: PreVA",
                "shap_dependence_numeric_precst.png": "Dependence: PreCST",
                "shap_dependence_binary_prehrf.png": "Dependence: PreHRF",
            }
            cols = st.columns(2)
            i = 0
            for fname, caption in shap_figs.items():
                fpath = os.path.join(FIGURES_DIR, fname)
                if os.path.exists(fpath):
                    with cols[i % 2]:
                        safe_image(fpath, caption)
                    i += 1

        with t_tables:
            show_table(os.path.join(EXPLANATIONS_DIR, "shap_structured_feature_importance.csv"),
                       "Structured model: SHAP feature importance")
            show_table(os.path.join(EXPLANATIONS_DIR, "multimodal_clinical_shap_summary.csv"),
                       "Multimodal model: clinical SHAP summary")
            show_table(os.path.join(EXPLANATIONS_DIR, "shap_selected_features_dependence_data.csv"),
                       "SHAP selected feature dependence data")

        with t_mm:
            mm_dir = os.path.join(FIGURES_DIR, "gradcam_multimodal")
            if os.path.isdir(mm_dir):
                files = [f for f in sorted(os.listdir(mm_dir)) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
                cols = st.columns(2)
                for i, fname in enumerate(files):
                    with cols[i % 2]:
                        safe_image(os.path.join(mm_dir, fname), os.path.splitext(fname)[0])
            else:
                st.info("No multimodal Grad-CAM artifacts found.")
