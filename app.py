# Add the remaining cluster descriptions here when their verified
# statistics are available. No statistics are invented for other clusters.
CLUSTERS = {
    0: {
        "name": "Bachelor's-Level Professional Roles",
        "records": 123833,
        "share": 23.13,
        "mean_wage": 89597.49,
        "median_wage": 88691,
        "mean_days": 277.61,
        "median_days": 170,
        "education": "Bachelor's (86.63%)",
        "occupation": (
            "Software Developers, Applications (36.24%); "
            "Computer Systems Analysts (15.03%)"
        ),
    }
}


# ------------------------------------------------------------
# FILE DISCOVERY AND MODEL LOADING
# ------------------------------------------------------------
def artifact_path(name: str) -> Path:
    """Find model artifacts in models/ or beside app.py."""
    original = Path(name)
    downloaded_name = f"{original.stem} (1){original.suffix}"

    for folder in (BASE_DIR / "models", BASE_DIR):
        for filename in (name, downloaded_name):
            candidate = folder / filename
            if candidate.is_file():
                return candidate

    raise FileNotFoundError(
        f"Missing {name}. Place it in the 'models' folder "
        "or in the same folder as app.py."
    )


@st.cache_resource(show_spinner="Loading the trained model and preprocessing pipeline...")
def load_artifacts():
    model_file = artifact_path("minibatch_kmeans.pkl")
    pipeline_file = artifact_path("preprocessing_pipeline.pkl")
    loaded_model = joblib.load(model_file)
    loaded_pipeline = joblib.load(pipeline_file)
    return loaded_model, loaded_pipeline


# ------------------------------------------------------------
# CUSTOM DESIGN
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    .stApp {
        background: linear-gradient(180deg, #F3F7FB 0%, #F8FAFC 55%, #F3F7FB 100%);
        color: #172B4D;
        font-family: 'DM Sans', sans-serif;
    }
    .block-container {
        max-width: 1380px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif !important;
        color: #172B4D;
        letter-spacing: -.025em;
    }
    .hero {
        background: linear-gradient(118deg, #12243D 0%, #164B60 58%, #087F78 100%);
        padding: 2rem 2.2rem;
        border-radius: 22px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 14px 34px rgba(20,52,78,.14);
    }
    .hero h1 {
        color: white !important;
        font-size: clamp(1.8rem, 3vw, 2.55rem);
        font-weight: 800;
        margin: 0 0 .45rem 0;
    }
    .hero p {
        color: #D8E9EF !important;
        font-size: 1.02rem;
        margin: 0;
        max-width: 800px;
    }
    .eyebrow {
        color: #8DE0D5;
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin-bottom: .65rem;
    }
    div[data-testid="stMetric"] {
        background: #fff;
        border: 1px solid #E5EAF1;
        border-radius: 17px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 5px 18px rgba(25,45,70,.045);
    }
    div[data-testid="stMetricLabel"] {
        color: #64748B;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        color: #17324D;
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
    }
    section[data-testid="stSidebar"] {
        background: #12243D;
        border-right: 1px solid rgba(255,255,255,.08);
    }
    section[data-testid="stSidebar"] * {
        color: #E8F0F5;
    }
    .info-card {
        background: white;
        border: 1px solid #E5EAF1;
        border-radius: 16px;
        padding: 1.1rem 1.25rem;
        height: 100%;
        box-shadow: 0 5px 18px rgba(25,45,70,.035);
    }
