# -*- coding: utf-8 -*-
import streamlit as st
from PIL import Image

import config
from model_loader import load_models
from inference import predict_structured, predict_oct, predict_multimodal

st.set_page_config(
    page_title="DME Explainable AI CDSS",
    page_icon="👁️",
    layout="wide"
)

st.title("DME Explainable AI – Clinical Decision Support Prototype")
st.caption("Research prototype for eye-level classification of the dataset-defined Continue Injection (CI) label.")

st.warning(
    "Research use only. This prototype is not a medical device and must not be used "
    "to make clinical decisions."
)

# --- تحميل المودلات (مرة واحدة) ---
@st.cache_resource
def get_models():
    return load_models()

try:
    models = get_models()
    st.sidebar.success("✅ Models loaded successfully")
except Exception as e:
    models = None
    st.sidebar.error(f"❌ Could not load models: {e}")

# --- التبويبات ---
tab1, tab2 = st.tabs(["📊 Research Dashboard", "🔬 New Eye Prediction"])

# ============ Tab 1: Research Dashboard ============
with tab1:
    st.header("Research Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Eyes", config.STATS_EYES)
    c2.metric("Patients", config.STATS_PATIENTS)
    c3.metric("CI = 1", config.STATS_CI_1)
    c4.metric("CI = 0", config.STATS_CI_0)

    st.info(
        "This dashboard summarizes the baseline OCT cohort used in the study. "
        "The prediction tab uses the saved model artifacts."
    )

# ============ Tab 2: New Eye Prediction ============
with tab2:
    st.header("New Eye Prediction")
    st.write("Enter the structured variables and upload the corresponding baseline OCT image.")

    with st.form("prediction_form"):
        st.subheader("A. Structured Clinical Variables")

        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=0.0, max_value=120.0, value=60.0)
        with col2:
            preva = st.number_input("Pre-treatment VA (PreVA)", value=0.5)
        with col3:
            precst = st.number_input("Pre-treatment CST (PreCST)", value=350.0)

        col4, col5 = st.columns(2)
        with col4:
            gender = st.selectbox("Gender", [1, 2])
        with col5:
            anti_vegf = st.selectbox("Recorded Anti-VEGF category", [1, 2, 3])

        st.subheader("Baseline OCT Biomarkers")
        col6, col7, col8, col9 = st.columns(4)
        with col6:
            preirf = st.selectbox("PreIRF", [0, 1])
        with col7:
            presrf = st.selectbox("PreSRF", [0, 1])
        with col8:
            preped = st.selectbox("PrePED", [0, 1])
        with col9:
            prehrf = st.selectbox("PreHRF", [0, 1])

        st.subheader("B. Baseline OCT Image")
        uploaded_file = st.file_uploader(
            "Upload baseline OCT image",
            type=["png", "jpg", "jpeg"]
        )

        submit = st.form_submit_button("🚀 Run Original Models", use_container_width=True)

    # --- التنبؤ ---
    if submit:
        if models is None:
            st.error("Models are not available. Check the sidebar.")
        elif uploaded_file is None:
            st.warning("Please upload an OCT image before running predictions.")
        else:
            try:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded OCT image", width=400)

                values = {
                    "age": age, "preva": preva, "precst": precst,
                    "gender": gender, "anti-vegf": anti_vegf,
                    "preirf": preirf, "presrf": presrf,
                    "preped": preped, "prehrf": prehrf
                }

                with st.spinner("Running predictions..."):
                    res_struct = predict_structured(models["rf"], models["preprocessor"], values)
                    res_oct = predict_oct(models["oct"], image)
                    res_mm = predict_multimodal(models["multimodal"], models["preprocessor"], image, values)

                st.divider()
                c1, c2, c3 = st.columns(3)

                with c1:
                    st.subheader("Structured-only")
                    st.metric("Estimated P(CI=1)", f'{res_struct["probability"]:.4f}')
                    st.caption(f"Fixed threshold: {config.THRESHOLD_STRUCTURED}")
                    color = "🔵" if res_struct["class"] == 0 else "🟡"
                    st.info(f"{color} Predicted class: CI = {res_struct['class']}")

                with c2:
                    st.subheader("OCT-only")
                    st.metric("Estimated P(CI=1)", f'{res_oct["probability"]:.4f}')
                    st.caption(f"Fixed threshold: {config.THRESHOLD_OCT}")
                    color = "🔵" if res_oct["class"] == 0 else "🟡"
                    st.info(f"{color} Predicted class: CI = {res_oct['class']}")

                with c3:
                    st.subheader("Multimodal")
                    st.metric("Estimated P(CI=1)", f'{res_mm["probability"]:.4f}')
                    st.caption(f"Fixed threshold: {config.THRESHOLD_MULTIMODAL}")
                    color = "🔵" if res_mm["class"] == 0 else "🟡"
                    st.info(f"{color} Predicted class: CI = {res_mm['class']}")

            except Exception as e:
                st.error(f"Prediction failed: {e}")