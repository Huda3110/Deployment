import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="PERM Employment Analytics",
    page_icon="📊",
    layout="wide"
)




# =========================================
# 1. PAGE CONFIGURATION
# =========================================



BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =========================================
# 2. LOAD TRAINED ARTIFACTS
# =========================================

@st.cache_resource
def load_artifacts():
    model = joblib.load(
        os.path.join(BASE_DIR, "models", "minibatch_kmeans.pkl")
    )
    pipeline = joblib.load(
        os.path.join(BASE_DIR, "models", "preprocessing_pipeline.pkl")
    )
    return model, pipeline

try:
    model, pipeline = load_artifacts()
except Exception as error:
    st.error("The trained model or preprocessing pipeline could not be loaded.")
    st.exception(error)
    st.info(
        "If the error mentions _RemainderColsList, the saved preprocessing "
        "pipeline is incompatible with the scikit-learn version installed "
        "on Streamlit Cloud. Match the package versions used in Google Colab."
    )
    st.stop()

# =========================================
# 3. CATEGORY OPTIONS
# =========================================

encoder = pipeline.named_transformers_["categorical"].named_steps["encoder"]

categorical_features = [
    "EMPLOYER_STATE",
    "JOB_INFO_WORK_STATE",
    "PW_SOC_TITLE",
    "JOB_INFO_EDUCATION",
    "JOB_INFO_TRAINING",
    "JOB_INFO_FOREIGN_LANG_REQ",
    "FW_OWNERSHIP_INTEREST",
    "LOCATION_MATCH"
]

category_options = {
    feature: sorted(
        [str(value) for value in categories if str(value) != "nan"]
    )
    for feature, categories in zip(
        categorical_features, encoder.categories_
    )
}

# =========================================
# 4. CLUSTER PROFILES
# =========================================

cluster_profiles = {
    0: {
        "name": "Bachelor's-Level Professional Roles",
        "records": 123833,
        "percentage": 23.13,
        "median_wage": 88691,
        "median_days": 170,
        "education": "Bachelor's (86.63%)",
        "occupation": "Software Developers, Applications (36.24%)",
        "geography": "Texas, New Jersey, and New York",
        "description": (
            "Primarily associated with Bachelor's-level requirements "
            "and professional technology occupations."
        )
    }},
    1: {
        "name": "Lower-Wage and Diverse Occupational Roles",}
