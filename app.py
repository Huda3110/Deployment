from pathlib import Path
import joblib
import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="PERM Employment Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent


def artifact_path(name):
    original = Path(name)
    downloaded_name = f"{original.stem} (1){original.suffix}"
    for folder in (BASE_DIR / "models", BASE_DIR):
        for filename in (name, downloaded_name):
            candidate = folder / filename
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"Place {name} in models/ or next to app.py.")


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
.stApp {background:linear-gradient(180deg,#F3F7FB 0%,#F8FAFC 55%,#F3F7FB 100%);color:#172B4D;font-family:'DM Sans',sans-serif;}
.block-container {max-width:1380px;padding-top:2rem;padding-bottom:3rem;}
h1,h2,h3,h4 {font-family:'Manrope',sans-serif !important;color:#172B4D;letter-spacing:-.025em;}
.hero {position:relative;overflow:hidden;background:linear-gradient(118deg,#12243D 0%,#164B60 58%,#087F78 100%);padding:2rem 2.2rem;border-radius:22px;color:white;margin:0 0 1.6rem 0;box-shadow:0 14px 34px rgba(20,52,78,.14);}
.hero:after {content:"";position:absolute;width:230px;height:230px;right:-55px;top:-105px;border:1px solid rgba(255,255,255,.18);border-radius:50%;box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025);}
.hero h1 {color:white !important;font-size:clamp(1.8rem,3vw,2.55rem);font-weight:800;margin:0 0 .45rem 0;}
.hero p {color:#D8E9EF !important;font-size:1.02rem;margin:0;max-width:780px;}
div[data-testid="stMetric"] {background:#fff;border:1px solid #E5EAF1;border-radius:17px;padding:1.05rem 1.15rem;box-shadow:0 5px 18px rgba(25,45,70,.045);transition:transform .18s ease,box-shadow .18s ease;}
div[data-testid="stMetric"]:hover {transform:translateY(-2px);box-shadow:0 10px 24px rgba(25,45,70,.09);}
div[data-testid="stMetricLabel"] {color:#64748B;font-weight:600;}
div[data-testid="stMetricValue"] {color:#17324D;font-family:'Manrope',sans-serif;font-weight:800;}
.stButton>button,.stFormSubmitButton>button {border-radius:11px;font-weight:700;transition:all .18s ease;}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primary"] {background:linear-gradient(110deg,#087F78,#13A89B);color:#fff;border:0;}
.stButton>button:hover,.stFormSubmitButton>button:hover {transform:translateY(-1px);box-shadow:0 7px 18px rgba(8,127,120,.18);}
section[data-testid="stSidebar"] {background:#12243D;border-right:1px solid rgba(255,255,255,.08);}
section[data-testid="stSidebar"] * {color:#E8F0F5;}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {border-radius:9px;padding:.35rem .5rem;}
div[data-testid="stAlert"] {border-radius:13px;}
div[data-testid="stDataFrame"] {border:1px solid #E5EAF1;border-radius:13px;overflow:hidden;}
hr {border-color:#E5EAF1;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    model_path = artifact_path("minibatch_kmeans.pkl")
    pipeline_path = artifact_path("preprocessing_pipeline.pkl")
    return joblib.load(model_path), joblib.load(pipeline_path)

try:
    model, pipeline = load_artifacts()
except Exception as exc:
    st.error("The trained model or preprocessing pipeline could not be loaded.")
    st.exception(exc)
    st.info(
        "Check the model file locations and ensure Python, scikit-learn, NumPy, "
        "SciPy and joblib versions are compatible with the environment used "
        "to save the pickle files."
    )
    st.stop()

NUMERIC_FEATURES = ["ANNUALIZED_WAGE", "PROCESSING_DAYS_LOG"]
CATEGORICAL_FEATURES = [
    "EMPLOYER_STATE", "JOB_INFO_WORK_STATE", "PW_SOC_TITLE",
    "JOB_INFO_EDUCATION", "JOB_INFO_TRAINING",
    "JOB_INFO_FOREIGN_LANG_REQ", "FW_OWNERSHIP_INTEREST", "LOCATION_MATCH"
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

try:
    encoder = pipeline.named_transformers_["categorical"].named_steps["encoder"]
    category_options = {
        feature: sorted([str(v) for v in values if pd.notna(v)])
        for feature, values in zip(CATEGORICAL_FEATURES, encoder.categories_)
    }
except Exception as exc:
    st.error("Could not read the fitted categorical encoder.")
    st.exception(exc)
    st.stop()

CLUSTERS = {
    0: {
        "name": "Bachelor's-Level Professional Roles", "records": 123833, "share": 23.13,
        "mean_wage": 89597.49, "median_wage": 88691, "mean_days": 277.61, "median_days": 170,
        "education": "Bachelor's (86.63%)",
        "occupation": "Software Developers, Applications (36.24%); Computer Systems Analysts (15.03%)",}}
