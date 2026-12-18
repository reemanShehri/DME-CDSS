# -*- coding: utf-8 -*-
import os
import pandas as pd
import streamlit as st
from PIL import Image

# === حل مشكلة الصور الكبيرة ===
Image.MAX_IMAGE_PIXELS = None

import config
from model_loader import load_models
from inference import predict_structured, predict_oct, predict_multimodal

BASE_DIR = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(BASE_DIR, "results")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
EXPLANATIONS_DIR = os.path.join(RESULTS_DIR, "explanations")

st.set_page_config(
    page_title="DME Explainable AI CDSS",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ===== CSS داكن احترافي =====
st.markdown(
    """
    <style>
    .stApp { background-color: #0b0f14; color: #e6edf3; }
    section[data-testid="stSidebar"] { background-color: #0f1720; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #111827; border-radius: 10px 10px 0 0;
        padding: 8px 18px; color: #9ca3af;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f2937; color: #60a5fa; font-weight: 600;
    }
    div[data-testid="stMetric"] {
        background-color: #111827; border: 1px solid #1f2937;
        border-radius: 14px; padding: 14px;
    }
    .big-title {
        font-size: 34px; font-weight: 700; color: #e6edf3; margin-bottom: 0;
    }
    .subtitle { color: #9ca3af; font-size: 14px; }
    .warn-box {
        background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.35);
        color: #fbbf24; padding: 12px 16px; border-radius: 10px; font-size: 14px;
    }
    .info-box {
        background: rgba(59, 130, 246, 0.12); border: 1px solid rgba(59, 130, 246, 0.35);
        color: #93c5fd; padding: 12px 16px; border-radius: 10px; font-size: 14px;
    }
    .metric-label { color: #9ca3af; font-size: 13px; }
    .metric-value { color: #e6edf3; font-size: 30px; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="big-title">DME Explainable AI – Clinical Decision Support Prototype</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Research prototype for eye-level classification of the dataset-defined Continue Injection (CI) label.</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="warn-box">Research use only. This prototype is not a medical device and must not be used to make clinical decisions.</div>',
    unsafe_allow_html=True,
)

@st.cache_resource
def get_models():
    return load_models()

try:
    models = get_models()
    st.sidebar.success("✅ Models loaded successfully")
except Exception as e:
    models = None
    st.sidebar.error(f"❌ Could not load models: {e}")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Research Dashboard",
    "🔬 New Eye Prediction",
    "📈 Model Comparison",
    "🧠 Explainability",
])

# ============ TAB 1: Research Dashboard ============
with tab1:
    st.markdown("### Research Overview")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-label">Eyes</div><div class="metric-value">{config.STATS_EYES}</div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-label">Patients</div><div class="metric-value">{config.STATS_PATIENTS}</div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-label">CI = 1</div><div class="metric-value">{config.STATS_CI_1}</div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-label">CI = 0</div><div class="metric-value">{config.STATS_CI_0}</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="info-box">This dashboard summarizes the baseline OCT cohort used in the study. The prediction tab uses the saved model artifacts.</div>',
        unsafe_allow_html=True,
    )

# ============ TAB 2: New Eye Prediction ============
with tab2:
    st.markdown("## New Eye Prediction")
    st.markdown('<div class="subtitle">Enter the structured variables and upload the corresponding baseline OCT image.</div>', unsafe_allow_html=True)

    with st.form("prediction_form"):
        st.markdown("### A. Structured Clinical Variables")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.checkbox("Age is available", value=True, key="age_avail")
            age = st.number_input("Age", 0.0, 120.0, 60.0, key="age")
        with c2:
            st.checkbox("Pre-treatment VA (PreVA) is available", value=True, key="preva_avail")
            preva = st.number_input("Pre-treatment VA (PreVA)", 0.0, 2.0, 0.5, key="preva")
        with c3:
            st.checkbox("Pre-treatment CST (PreCST) is available", value=True, key="precst_avail")
            precst = st.number_input("Pre-treatment CST (PreCST)", 0.0, 2000.0, 350.0, key="precst")

        st.markdown("### Categorical Variables")
        c4, c5 = st.columns(2)
        with c4:
            gender = st.selectbox("Gender", [1, 2], key="gender")
        with c5:
            anti_vegf = st.selectbox("Recorded Anti-VEGF category", [1, 2, 3], key="antivegf")

        st.markdown("### Baseline OCT Biomarkers")
        c6, c7, c8, c9 = st.columns(4)
        with c6:
            preirf = st.selectbox("PreIRF", [0, 1], key="preirf")
        with c7:
            presrf = st.selectbox("PreSRF", [0, 1], key="presrf")
        with c8:
            preped = st.selectbox("PrePED", [0, 1], key="preped")
        with c9:
            prehrf = st.selectbox("PreHRF", [0, 1], key="prehrf")

        st.markdown("### B. Baseline OCT Image")
        uploaded_file = st.file_uploader(
            "Upload baseline OCT image",
            type=["png", "jpg", "jpeg"],
            key="oct_upload",
        )

        submit = st.form_submit_button("🚀 Run Original Models", use_container_width=True)

    if submit:
        if models is None:
            st.error("Models are not available. Check the sidebar.")
        elif uploaded_file is None:
            st.warning("Please upload an OCT image before running predictions.")
        else:
            try:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded OCT image", width=380)

                values = {
                    "age": age, "preva": preva, "precst": precst,
                    "gender": gender, "anti-vegf": anti_vegf,
                    "preirf": preirf, "presrf": presrf,
                    "preped": preped, "prehrf": prehrf,
                }

                with st.spinner("Running predictions..."):
                    res_struct = predict_structured(models["rf"], models["preprocessor"], values)
                    res_oct = predict_oct(models["oct"], image)
                    res_mm = predict_multimodal(models["multimodal"], models["preprocessor"], image, values)

                st.divider()
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("### Structured-only")
                    st.metric("Estimated P(CI=1)", f'{res_struct["probability"]:.4f}')
                    st.caption(f"Fixed threshold: {config.THRESHOLD_STRUCTURED}")
                    st.info(f"Predicted class: CI = {res_struct['class']}")
                with c2:
                    st.markdown("### OCT-only")
                    st.metric("Estimated P(CI=1)", f'{res_oct["probability"]:.4f}')
                    st.caption(f"Fixed threshold: {config.THRESHOLD_OCT}")
                    st.info(f"Predicted class: CI = {res_oct['class']}")
                with c3:
                    st.markdown("### Multimodal")
                    st.metric("Estimated P(CI=1)", f'{res_mm["probability"]:.4f}')
                    st.caption(f"Fixed threshold: {config.THRESHOLD_MULTIMODAL}")
                    st.info(f"Predicted class: CI = {res_mm['class']}")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

# ============ TAB 3: Model Comparison ============
with tab3:
    st.markdown("## Original Research Model Comparison")
    comparison_path = os.path.join(METRICS_DIR, "final_test_model_comparison.csv")
    if os.path.exists(comparison_path):
        st.dataframe(pd.read_csv(comparison_path), use_container_width=True)
    else:
        st.warning("Model comparison file not found.")

    st.markdown("## Paired Patient-Level Bootstrap Comparisons")
    bootstrap_path = os.path.join(METRICS_DIR, "patient_cluster_bootstrap_paired_comparisons.csv")
    if os.path.exists(bootstrap_path):
        st.dataframe(pd.read_csv(bootstrap_path), use_container_width=True)
    else:
        st.warning("Bootstrap comparisons file not found.")

# ============ TAB 4: Explainability ============
with tab4:
    st.markdown("## Saved Explainability Artifacts")
    st.markdown(
        '<div class="warn-box">The following are previously saved research explanations. They are not explanations generated for a newly uploaded eye.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Structured-Only SHAP Feature Importance")
    shap_path = os.path.join(EXPLANATIONS_DIR, "shap_structured_feature_importance.csv")
    if os.path.exists(shap_path):
        st.dataframe(pd.read_csv(shap_path), use_container_width=True)
    else:
        st.warning("SHAP feature importance file not found.")

    st.markdown("### Multimodal Clinical SHAP Summary")
    mm_shap_path = os.path.join(EXPLANATIONS_DIR, "multimodal_clinical_shap_summary.csv")
    if os.path.exists(mm_shap_path):
        st.dataframe(pd.read_csv(mm_shap_path), use_container_width=True)
    else:
        st.warning("Multimodal SHAP summary file not found.")

    st.markdown("### Grad-CAM Visualizations")

    def safe_image(path, caption, max_width=1200):
        """عرض صورة مع تصغير تلقائي لتجنب الأخطاء."""
        try:
            img = Image.open(path)
            if max(img.size) > max_width:
                img.thumbnail((max_width, max_width))
            st.image(img, caption=caption, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not load image {caption}: {e}")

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
                safe_image(fpath, fname)

    st.markdown("### SHAP Plots")
    shap_figs = [
        "shap_structured_summary.png",
        "shap_structured_beeswarm.png",
        "shap_structured_importance_bar.png",
        "shap_dependence_numeric_preva.png",
        "shap_dependence_numeric_precst.png",
        "shap_dependence_binary_prehrf.png",
    ]
    for fname in shap_figs:
        fpath = os.path.join(FIGURES_DIR, fname)
        if os.path.exists(fpath):
            safe_image(fpath, fname)

    # Grad-CAM multimodal folder
    mm_dir = os.path.join(FIGURES_DIR, "gradcam_multimodal")
    if os.path.isdir(mm_dir):
        st.markdown("### Multimodal Grad-CAM Artifacts")
        for fname in sorted(os.listdir(mm_dir)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                safe_image(os.path.join(mm_dir, fname), fname)