from pathlib import Path
import joblib
import streamlit as st
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------
st.set_page_config(
    page_title="PERM Employment Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

NUMERIC_FEATURES = ["ANNUALIZED_WAGE", "PROCESSING_DAYS_LOG"]
CATEGORICAL_FEATURES = [
    "EMPLOYER_STATE",
    "JOB_INFO_WORK_STATE",
    "PW_SOC_TITLE",
    "JOB_INFO_EDUCATION",
    "JOB_INFO_TRAINING",
    "JOB_INFO_FOREIGN_LANG_REQ",
    "FW_OWNERSHIP_INTEREST",
    "LOCATION_MATCH",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# The supplied code only contained details for Cluster 0.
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
    .info-label {
        color: #64748B;
        font-size: .78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: .06em;
    }
    .info-value {
        color: #17324D;
        font-size: 1.12rem;
        font-weight: 700;
        margin-top: .35rem;
    }
    .stButton > button, .stFormSubmitButton > button {
        border-radius: 11px;
        font-weight: 700;
    }
    div[data-testid="stAlert"] { border-radius: 13px; }
    div[data-testid="stDataFrame"] {
        border: 1px solid #E5EAF1;
        border-radius: 13px;
        overflow: hidden;
    }
    hr { border-color: #E5EAF1; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# LOAD MODEL AND READ THE FITTED ENCODER
# ------------------------------------------------------------
try:
    model, pipeline = load_artifacts()
except Exception as exc:
    st.error("The trained model or preprocessing pipeline could not be loaded.")
    st.exception(exc)
    st.info(
        "Confirm that both .pkl files are in the models/ folder and that the "
        "deployment dependencies are compatible with the versions used when "
        "the files were saved."
    )
    st.stop()

try:
    categorical_transformer = pipeline.named_transformers_["categorical"]
    encoder = categorical_transformer.named_steps["encoder"]

    # Use the categories stored in the fitted encoder so that the app
    # only offers values the model has seen during training.
    category_options = {}
    for feature, values in zip(CATEGORICAL_FEATURES, encoder.categories_):
        cleaned = sorted(
            {
                str(value)
                for value in values
                if pd.notna(value)
            }
        )
        category_options[feature] = cleaned

except Exception as exc:
    st.error("The fitted categorical encoder could not be read.")
    st.exception(exc)
    st.info(
        "The code expects a preprocessing pipeline with a transformer named "
        "'categorical' and a pipeline step named 'encoder'. If your saved "
        "pipeline uses different names, those references must match."
    )
    st.stop()


# ------------------------------------------------------------
# HELPER FUNCTIONS
# ------------------------------------------------------------
def money(value):
    return f"${value:,.0f}"


def get_cluster_name(cluster_id):
    details = CLUSTERS.get(int(cluster_id))
    if details:
        return details["name"]
    return f"Cluster {int(cluster_id)}"


def build_input_row(
    annualized_wage,
    processing_days_log,
    selected_categories,
):
    row = {
        "ANNUALIZED_WAGE": float(annualized_wage),
        "PROCESSING_DAYS_LOG": float(processing_days_log),
    }
    row.update(selected_categories)
    return pd.DataFrame([row], columns=MODEL_FEATURES)


def predict_cluster(input_df):
    transformed = pipeline.transform(input_df)
    prediction = model.predict(transformed)
    return int(np.asarray(prediction).reshape(-1)[0])


# ------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📊 PERM Analytics")
    st.caption("Employment & labor certification intelligence")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Overview", "Cluster Explorer", "Analyze a Profile", "About the Model"],
        label_visibility="visible",
    )

    st.divider()
    st.caption("MODEL STATUS")
    st.success("Model and preprocessing pipeline loaded")
    st.caption("MiniBatch K-Means clustering")


# ------------------------------------------------------------
# SHARED HEADER
# ------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">PERM employment intelligence</div>
        <h1>Employment Analytics Dashboard</h1>
        <p>
            Explore employment patterns, understand professional role segments,
            and classify a job profile using the trained clustering model.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# PAGE 1: OVERVIEW
# ------------------------------------------------------------
if page == "Overview":
    st.subheader("Executive overview")
    st.write(
        "A high-level view of the employment segment information currently "
        "available in the dashboard."
    )

    known_records = sum(item["records"] for item in CLUSTERS.values())
    known_segments = len(CLUSTERS)
    weighted_wage = (
        sum(item["mean_wage"] * item["records"] for item in CLUSTERS.values())
        / known_records
        if known_records
        else 0
    )
    weighted_days = (
        sum(item["mean_days"] * item["records"] for item in CLUSTERS.values())
        / known_records
        if known_records
        else 0
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documented records", f"{known_records:,}")
    c2.metric("Documented segments", f"{known_segments}")
    c3.metric("Weighted mean wage", money(weighted_wage))
    c4.metric("Weighted processing time", f"{weighted_days:,.0f} days")

    st.caption(
        "These overview metrics are calculated only from the cluster descriptions "
        "provided in the current app code. They are not necessarily totals for "
        "the full training dataset."
    )

    st.divider()
    st.subheader("Documented employment segment")

    for cluster_id, details in CLUSTERS.items():
        left, right = st.columns([1.25, 1])

        with left:
            st.markdown(f"### {details['name']}")
            st.write(
                "This segment is characterized by the education and occupation "
                "patterns listed in the supplied cluster summary."
            )
            st.markdown(
                f"""
                <div class="info-card">
                    <div class="info-label">Dominant education profile</div>
                    <div class="info-value">{details['education']}</div>
                    <br>
                    <div class="info-label">Leading occupations</div>
                    <div class="info-value">{details['occupation']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with right:
            st.metric("Records in this segment", f"{details['records']:,}")
            st.metric("Segment share", f"{details['share']:.2f}%")
            st.metric("Median annualized wage", money(details["median_wage"]))
            st.metric("Median processing time", f"{details['median_days']:,} days")

    st.divider()
    st.info(
        "Only Cluster 0 details were included in the code you shared. The app "
        "is structured to support additional clusters, but their statistics "
        "should be added from your actual analysis rather than estimated."
    )


# ------------------------------------------------------------
# PAGE 2: CLUSTER EXPLORER
# ------------------------------------------------------------
elif page == "Cluster Explorer":
    st.subheader("Cluster explorer")
    st.write(
        "Review the documented cluster profile and its main employment indicators."
    )

    cluster_ids = sorted(CLUSTERS.keys())
    selected_cluster = st.selectbox(
        "Select an available documented cluster",
        cluster_ids,
        format_func=lambda x: f"Cluster {x}: {CLUSTERS[x]['name']}",
    )
    details = CLUSTERS[selected_cluster]

    a, b, c = st.columns(3)
    a.metric("Records", f"{details['records']:,}")
    b.metric("Share of records", f"{details['share']:.2f}%")
    c.metric("Median annualized wage", money(details["median_wage"]))

    st.divider()
    left, right = st.columns(2)

    with left:
        st.markdown("#### Wage indicators")
        wage_df = pd.DataFrame(
            {
                "Measure": ["Mean annualized wage", "Median annualized wage"],
                "Annualized wage ($)": [
                    details["mean_wage"],
                    details["median_wage"],
                ],
            }
        ).set_index("Measure")
        st.bar_chart(wage_df, use_container_width=True)
        st.caption("Values are taken from the supplied cluster summary.")

    with right:
        st.markdown("#### Processing-time indicators")
        days_df = pd.DataFrame(
            {
                "Measure": ["Mean processing days", "Median processing days"],
                "Days": [details["mean_days"], details["median_days"]],
            }
        ).set_index("Measure")
        st.bar_chart(days_df, use_container_width=True)
        st.caption("Values are taken from the supplied cluster summary.")

    st.divider()
    st.markdown("#### Cluster profile")
    profile = pd.DataFrame(
        [
            ["Cluster name", details["name"]],
            ["Records", f"{details['records']:,}"],
            ["Share", f"{details['share']:.2f}%"],
            ["Mean annualized wage", money(details["mean_wage"])],
            ["Median annualized wage", money(details["median_wage"])],
            ["Mean processing time", f"{details['mean_days']:.2f} days"],
            ["Median processing time", f"{details['median_days']:.0f} days"],
            ["Dominant education", details["education"]],
            ["Leading occupations", details["occupation"]],
        ],
        columns=["Indicator", "Value"],
    )
    st.dataframe(profile, use_container_width=True, hide_index=True)


# ------------------------------------------------------------
# PAGE 3: ANALYZE A PROFILE
# ------------------------------------------------------------
elif page == "Analyze a Profile":
    st.subheader("Analyze an employment profile")
    st.write(
        "Enter job and employer characteristics. The trained preprocessing "
        "pipeline will transform the inputs before the clustering model "
        "assigns a cluster."
    )

    with st.form("profile_form"):
        st.markdown("#### 1. Numeric information")
        n1, n2 = st.columns(2)

        with n1:
            annualized_wage = st.number_input(
                "Annualized wage (USD)",
                min_value=0.0,
                max_value=2_000_000.0,
                value=88691.0,
                step=1000.0,
                help="Enter the annualized wage used by the model.",
            )

        with n2:
            processing_days_log = st.number_input(
                "Processing days (log-transformed value)",
                min_value=0.0,
                max_value=15.0,
                value=5.0,
                step=0.1,
                help=(
                    "Enter the value on the same log scale used during model "
                    "training. Do not enter raw processing days here."
                ),
            )

        st.divider()
        st.markdown("#### 2. Categorical information")

        selected_categories = {}
        left_features = CATEGORICAL_FEATURES[:4]
        right_features = CATEGORICAL_FEATURES[4:]

        col_left, col_right = st.columns(2)

        for column, features in [
            (col_left, left_features),
            (col_right, right_features),
        ]:
            with column:
                for feature in features:
                    options = category_options.get(feature, [])
                    if options:
                        selected_categories[feature] = st.selectbox(
                            feature.replace("_", " ").title(),
                            options,
                            key=f"select_{feature}",
                        )
                    else:
                        selected_categories[feature] = st.text_input(
                            feature.replace("_", " ").title(),
                            value="",
                            key=f"text_{feature}",
                            help="No fitted categories were found for this field.",
                        )

        submitted = st.form_submit_button(
            "Analyze employment profile",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if any(
            value is None or str(value).strip() == ""
            for value in selected_categories.values()
        ):
            st.warning("Please complete all categorical fields before analyzing.")
        else:
            try:
                input_df = build_input_row(
                    annualized_wage,
                    processing_days_log,
                    selected_categories,
                )
                predicted_cluster = predict_cluster(input_df)
                cluster_details = CLUSTERS.get(predicted_cluster)

                st.success("Profile successfully analyzed.")
                st.markdown("### Model result")

                r1, r2 = st.columns(2)
                r1.metric("Predicted cluster", f"Cluster {predicted_cluster}")
                r2.metric("Cluster profile", get_cluster_name(predicted_cluster))

                if cluster_details:
                    st.info(
                        f"**{cluster_details['name']}**: "
                        f"{cluster_details['education']} "
                        f"Leading occupations: {cluster_details['occupation']}"
                    )
                else:
                    st.warning(
                        "The model returned a valid cluster ID, but the code "
                        "you supplied does not include a descriptive profile "
                        "for this cluster yet. Add its verified statistics "
                        "to the CLUSTERS dictionary."
                    )

                with st.expander("View submitted model inputs"):
                    st.dataframe(input_df, use_container_width=True, hide_index=True)

            except Exception as exc:
                st.error("The profile could not be analyzed.")
                st.exception(exc)
                st.info(
                    "Check that the entered values match the feature names, "
                    "data types, and preprocessing steps used during training."
                )


# ------------------------------------------------------------
# PAGE 4: MODEL INFORMATION
# ------------------------------------------------------------
elif page == "About the Model":
    st.subheader("About the analytical model")

    st.markdown(
        """
        The application uses a **MiniBatch K-Means clustering model** to group
        employment profiles with similar characteristics.

        The preprocessing pipeline prepares the numeric and categorical
        variables before they are passed to the clustering model.
        """
    )

    st.markdown("#### Model input features")
    feature_table = pd.DataFrame(
        {
            "Feature": MODEL_FEATURES,
            "Feature type": (
                ["Numeric"] * len(NUMERIC_FEATURES)
                + ["Categorical"] * len(CATEGORICAL_FEATURES)
            ),
        }
    )
    st.dataframe(feature_table, use_container_width=True, hide_index=True)

    st.markdown("#### How profile analysis works")
    st.markdown(
        """
        1. The user enters the employment and employer characteristics.
        2. The input is organized using the feature names expected by the model.
        3. The saved preprocessing pipeline transforms numeric and categorical data.
        4. The trained MiniBatch K-Means model predicts the closest cluster.
        5. The application displays the predicted cluster and its available description.
        """
    )

    st.markdown("#### Loaded artifacts")
    model_path = artifact_path("minibatch_kmeans.pkl")
    pipeline_path = artifact_path("preprocessing_pipeline.pkl")

    st.write(f"**Clustering model:** `{model_path.name}`")
    st.write(f"**Preprocessing pipeline:** `{pipeline_path.name}`")

    st.caption(
        "Cluster descriptions and summary statistics are maintained separately "
        "from the trained model. Only descriptions supplied in the app code "
        "are displayed as documented profiles."
    )


# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------
st.divider()
st.caption(
    "PERM Employment Analytics | Machine-learning-assisted employment pattern exploration"
)
