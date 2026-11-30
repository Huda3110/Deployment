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
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --navy: #14243A;
    --blue: #1D4962;
    --teal: #159A9C;
    --ink: #172B45;
    --muted: #65758B;
    --line: #E3EAF2;
    --surface: #FFFFFF;
}

.stApp {
    background:
        radial-gradient(circle at 90% 0%, rgba(21,154,156,.08), transparent 25rem),
        #F4F7FB;
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.block-container {
    max-width: 1320px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
h1, h2, h3, h4 {
    color: var(--navy);
    font-family: 'Manrope', sans-serif;
    letter-spacing: -0.035em;
}
h2 { margin-top: .5rem; }
h3 { margin-top: 1.1rem; font-size: 1.15rem; }
p, li { color: #42546B; line-height: 1.65; }

/* Page banner */
.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(118deg, #12243B 0%, #1D4962 62%, #167F86 100%);
    padding: 2rem 2.2rem;
    border-radius: 22px;
    color: white;
    margin: .25rem 0 1.6rem 0;
    box-shadow: 0 14px 34px rgba(20,36,58,.16);
}
.hero:after {
    content: "";
    position: absolute;
    width: 230px;
    height: 230px;
    right: -55px;
    top: -105px;
    border: 1px solid rgba(255,255,255,.18);
    border-radius: 50%;
    box-shadow: 0 0 0 28px rgba(255,255,255,.035), 0 0 0 58px rgba(255,255,255,.025);
}
.hero h1 {
    color: #FFFFFF !important;
    font-size: clamp(1.8rem, 3vw, 2.45rem);
    font-weight: 800;
    margin: 0 0 .55rem 0;
    position: relative;
    z-index: 1;
}
.hero p {
    color: #D8E8F0 !important;
    margin: 0;
    font-size: 1rem;
    max-width: 760px;
    position: relative;
    z-index: 1;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #14243A 0%, #1B3C53 100%);
    border-right: 1px solid rgba(255,255,255,.08);
}
section[data-testid="stSidebar"] * {
    color: #EAF2F7;
}
section[data-testid="stSidebar"] h2 {
    color: white;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 10px;
}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #B8C9D6;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 1.05rem 1.15rem;
    box-shadow: 0 5px 18px rgba(28,48,73,.045);
    transition: transform .18s ease, box-shadow .18s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(28,48,73,.09);
}
div[data-testid="stMetricLabel"] p {
    color: var(--muted);
    font-size: .82rem;
    font-weight: 600;
}
div[data-testid="stMetricValue"] {
    color: var(--navy);
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

/* Forms and controls */
div[data-testid="stForm"] {
    background: white;
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 1.4rem 1.5rem 1.1rem 1.5rem;
    box-shadow: 0 8px 26px rgba(28,48,73,.045);
}
div[data-testid="stSelectbox"], div[data-testid="stNumberInput"] {
    margin-bottom: .45rem;
}
div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label {
    color: #344A63;
    font-weight: 600;
}
.stButton button, div[data-testid="stFormSubmitButton"] button {
    border: 0;
    border-radius: 11px;
    background: linear-gradient(105deg, #167F86, #1D6E83);
    color: white;
    font-weight: 700;
    padding: .62rem 1.1rem;
    box-shadow: 0 6px 14px rgba(22,127,134,.18);
    transition: transform .15s ease, box-shadow .15s ease;
}
.stButton button:hover, div[data-testid="stFormSubmitButton"] button:hover {
    color: white;
    border: 0;
    transform: translateY(-1px);
    box-shadow: 0 9px 18px rgba(22,127,134,.25);
}

/* Tables, charts and messages */
div[data-testid="stDataFrame"], div[data-testid="stTable"] {
    background: white;
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
}
div[data-testid="stAlert"] {
    border-radius: 13px;
    border-width: 1px;
}
div[data-testid="stVerticalBlock"] > div:has(> div[data-testid="stPlotlyChart"]),
div[data-testid="stVerticalBlock"] > div:has(> div[data-testid="stVegaLiteChart"]) {
    background: white;
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: .8rem;
}
hr {
    border-color: var(--line);
    margin: 1.4rem 0;
}
.stCaption, [data-testid="stCaptionContainer"] p {
    color: #748398;
}
footer { visibility: hidden; }

@media (max-width: 768px) {
    .block-container { padding: 1rem 1rem 2rem 1rem; }
    .hero { padding: 1.45rem; border-radius: 16px; }
}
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
        "occupation": "Software Developers, Applications (36.24%); Computer Systems Analysts (15.03%)",
        "employer_states": "Texas, New Jersey, New York",
        "work_states": "Texas, New Jersey, New York",
        "description": "Primarily associated with Bachelor's-level requirements and professional technology occupations. Its average processing duration is higher than its median, suggesting that some long-duration records influence the average."
    },
    1: {
        "name": "Lower-Wage and Diverse Occupational Roles", "records": 87720, "share": 16.39,
        "mean_wage": 34331.33, "median_wage": 31907.20, "mean_days": 217.68, "median_days": 168,
        "education": "Unknown (57.77%); High School (10.30%)",
        "occupation": "Meat, Poultry, and Fish Cutters and Trimmers (10.92%); Cooks, Restaurant (4.48%)",
        "employer_states": "California, Texas, Georgia",
        "work_states": "California, Texas, New York",
        "description": "Has the lowest median wage and a diverse occupational profile. Education information is frequently unspecified, so this characteristic should be interpreted cautiously."
    },
    2: {
        "name": "Higher-Wage, Advanced-Education Roles", "records": 105713, "share": 19.75,
        "mean_wage": 129757.27, "median_wage": 114774, "mean_days": 139.08, "median_days": 119,
        "education": "Master's (61.00%); Bachelor's (29.12%)",
        "occupation": "Software Developers, Applications (29.27%); Software Developers, Systems Software (20.29%)",
        "employer_states": "California (88.13%), New York, Washington",
        "work_states": "California (89.68%), New York, Texas",
        "description": "Has the highest median wage and is strongly associated with Master's-level requirements. Employer and work locations are highly concentrated in California."
    },
    3: {
        "name": "Master's-Level Professional Roles", "records": 143948, "share": 26.89,
        "mean_wage": 90820.43, "median_wage": 89814, "mean_days": 125.63, "median_days": 113,
        "education": "Master's (97.02%)",
        "occupation": "Software Developers, Applications (41.64%); Computer Systems Analysts (9.87%)",
        "employer_states": "Texas, Washington, New Jersey",
        "work_states": "Texas, New Jersey, Washington",
        "description": "The largest segment, strongly dominated by Master's-level education requirements and professional technology occupations."
    },
    4: {
        "name": "Bachelor's-Level Roles with Shorter Processing Times", "records": 74114, "share": 13.84,
        "mean_wage": 89789.08, "median_wage": 89378, "mean_days": 55.84, "median_days": 62,
        "education": "Bachelor's (83.04%)",
        "occupation": "Software Developers, Applications (33.89%); Computer Systems Analysts (11.35%)",
        "employer_states": "Texas, California, New York",
        "work_states": "Texas, New York, California",
        "description": "Primarily associated with Bachelor's-level requirements and has the shortest median processing duration among the five clusters."
    },
}

def money(value):
    return f"${value:,.0f}"

def make_input_frame(wage, days, employer, work, occupation, education, training, language, ownership):
    # Derive location match to prevent contradictory user entries.
    location_match = "Same State" if employer == work else "Different State"
    return pd.DataFrame([{
        "ANNUALIZED_WAGE": float(wage),
        "PROCESSING_DAYS_LOG": float(np.log1p(days)),
        "EMPLOYER_STATE": employer,
        "JOB_INFO_WORK_STATE": work,
        "PW_SOC_TITLE": occupation,
        "JOB_INFO_EDUCATION": education,
        "JOB_INFO_TRAINING": training,
        "JOB_INFO_FOREIGN_LANG_REQ": language,
        "FW_OWNERSHIP_INTEREST": ownership,
        "LOCATION_MATCH": location_match,
    }], columns=MODEL_FEATURES)

def predict_cluster(frame):
    transformed = pipeline.transform(frame)
    if transformed.shape[1] != model.n_features_in_:
        raise ValueError(
            f"Preprocessing produced {transformed.shape[1]} features; "
            f"the model expects {model.n_features_in_}."
        )
    return int(model.predict(transformed)[0])

def header(title, subtitle):
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True
    )

with st.sidebar:
    st.markdown("## 📊 PERM Analytics")
    st.caption("Employment Intelligence Platform")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Cluster Assignment", "Cluster Explorer", "Business Insights", "About the Model"]
    )
    st.divider()
    st.caption("MiniBatch K-Means · 5 clusters")
    st.caption("535,328 cleaned records")

if page == "Overview":
    header("PERM Employment Analytics", "Explore employment-related patterns through unsupervised machine learning.")
    st.subheader("Dataset Overview")
    a, b, c, d = st.columns(4)
    a.metric("Cleaned records", "535,328")
    b.metric("Identified clusters", "5")
    c.metric("Input features", "10")
    d.metric("Silhouette score", "0.0991")

    dist = pd.DataFrame({
        "Cluster": [f"Cluster {i}" for i in range(5)],
        "Records": [CLUSTERS[i]["records"] for i in range(5)],
        "Share (%)": [CLUSTERS[i]["share"] for i in range(5)],
    })
    left, right = st.columns([1.4, 1])
    with left:
        st.markdown("### Employment Segment Distribution")
        st.bar_chart(dist.set_index("Cluster")["Records"])
    with right:
        st.markdown("### Cluster Summary")
        st.dataframe(dist, hide_index=True, use_container_width=True)

    a, b, c = st.columns(3)
    a.metric("Highest median wage", money(CLUSTERS[2]["median_wage"]), "Cluster 2")
    b.metric("Lowest median wage", money(CLUSTERS[1]["median_wage"]), "Cluster 1")
    c.metric("Shortest median duration", "62 days", "Cluster 4")
    st.info("The Silhouette Score of 0.0991 indicates substantial overlap. Treat these groups as exploratory segments, not perfectly separated categories.")

elif page == "Cluster Assignment":
    header("Cluster Assignment", "Enter employment details to find the most similar learned segment.")
    st.write("The model assigns the record to a cluster based on its employment characteristics. It does not predict case approval or denial.")

    with st.form("perm_assignment_form"):
        st.markdown("#### Compensation and Processing")
        a, b = st.columns(2)
        with a:
            wage = st.number_input("Annualized wage (USD)", min_value=208.0, max_value=10_000_000.0, value=90_000.0, step=1000.0)
        with b:
            days = st.number_input("Processing duration (days)", min_value=0, max_value=10_000, value=120, step=1)

        st.markdown("#### Employer and Work Location")
        a, b = st.columns(2)
        with a:
            employer = st.selectbox("Employer state", category_options["EMPLOYER_STATE"])
        with b:
            work = st.selectbox("Work state", category_options["JOB_INFO_WORK_STATE"])

        st.markdown("#### Job and Education Characteristics")
        a, b = st.columns(2)
        with a:
            occupation = st.selectbox("Occupation / SOC title", category_options["PW_SOC_TITLE"])
            education = st.selectbox("Education requirement", category_options["JOB_INFO_EDUCATION"])
        with b:
            training = st.selectbox("Training requirement", category_options["JOB_INFO_TRAINING"])
            language = st.selectbox("Foreign language requirement", category_options["JOB_INFO_FOREIGN_LANG_REQ"])

        ownership = st.selectbox("Foreign ownership interest", category_options["FW_OWNERSHIP_INTEREST"])
        st.caption("Employer/work location relationship is calculated automatically from the selected states.")
        submitted = st.form_submit_button("Analyze Employment Record", type="primary", use_container_width=True)

    if submitted:
        if wage <= 0:
            st.error("Annualized wage must be greater than zero.")
        else:
            try:
                frame = make_input_frame(wage, days, employer, work, occupation, education, training, language, ownership)
                cluster = predict_cluster(frame)
                p = CLUSTERS[cluster]
                st.divider()
                st.success(f"Assigned to Cluster {cluster} · {p['name']}")
                a, b, c = st.columns(3)
                a.metric("Cluster share", f"{p['share']:.2f}%")
                b.metric("Cluster median wage", money(p["median_wage"]))
                c.metric("Cluster median duration", f"{p['median_days']} days")
                st.markdown("### Cluster explanation")
                st.write(p["description"])
                a, b = st.columns(2)
                with a:
                    st.markdown("**Typical education**")
                    st.write(p["education"])
                    st.markdown("**Leading occupations**")
                    st.write(p["occupation"])
                with b:
                    st.markdown("**Employer-state pattern**")
                    st.write(p["employer_states"])
                    st.markdown("**Work-state pattern**")
                    st.write(p["work_states"])
                comparison = pd.DataFrame({
                    "Measure": ["Annualized wage", "Processing duration"],
                    "Submitted record": [money(wage), f"{days:,} days"],
                    "Cluster median": [money(p["median_wage"]), f"{p['median_days']:,} days"],
                })
                st.markdown("### Submitted record vs. cluster median")
                st.dataframe(comparison, hide_index=True, use_container_width=True)
                st.caption("Cluster medians describe the group as a whole. They are not individual predictions.")
            except Exception as exc:
                st.error("The record could not be processed.")
                st.exception(exc)

elif page == "Cluster Explorer":
    header("Cluster Explorer", "Compare the five segments using their observed profiles.")
    selected = st.selectbox("Choose a cluster", list(CLUSTERS.keys()), format_func=lambda x: f"Cluster {x} — {CLUSTERS[x]['name']}")
    p = CLUSTERS[selected]
    a, b, c, d = st.columns(4)
    a.metric("Records", f"{p['records']:,}")
    b.metric("Dataset share", f"{p['share']:.2f}%")
    c.metric("Median wage", money(p["median_wage"]))
    d.metric("Median processing", f"{p['median_days']} days")
    st.markdown("### Segment characteristics")
    st.write(p["description"])
    a, b = st.columns(2)
    with a:
        st.markdown("**Education requirements**")
        st.write(p["education"])
        st.markdown("**Occupational patterns**")
        st.write(p["occupation"])
    with b:
        st.markdown("**Employer states**")
        st.write(p["employer_states"])
        st.markdown("**Work states**")
        st.write(p["work_states"])
    comparison = pd.DataFrame([{
        "Cluster": f"Cluster {i}", "Records": CLUSTERS[i]["records"],
        "Share (%)": CLUSTERS[i]["share"], "Median wage (USD)": CLUSTERS[i]["median_wage"],
        "Median processing (days)": CLUSTERS[i]["median_days"]
    } for i in range(5)])
    st.markdown("### Compare all clusters")
    st.dataframe(comparison, hide_index=True, use_container_width=True)

elif page == "Business Insights":
    header("Business Insights", "Translate the discovered patterns into practical exploratory insights.")
    st.markdown("""
    ### Key Findings

    **Wage differences:** Cluster 2 has the highest median wage (USD 114,774), while Cluster 1 has the lowest (USD 31,907.20).

    **Education patterns:** Clusters 0 and 4 are predominantly Bachelor's-level groups, while Cluster 3 is strongly dominated by Master's-level requirements (97.02%).

    **Geographical concentration:** Cluster 2 has a strong California concentration, representing 88.13% of employer locations and 89.68% of work locations within that cluster.

    **Processing duration:** Cluster 4 has the shortest median processing duration (62 days). Cluster 0 has the longest median (170 days), while its higher average suggests that some long-duration records influence the mean.
    """)
    a, b = st.columns(2)
    with a:
        st.markdown("**Employment profile comparison**")
        st.write("Compare groups with different wage, occupation and education patterns.")
        st.markdown("**Geographical analysis**")
        st.write("Explore where employer and work-location patterns are concentrated.")
    with b:
        st.markdown("**Compensation analysis**")
        st.write("Examine how wage distributions differ across the identified segments.")
        st.markdown("**Processing analysis**")
        st.write("Explore differences in recorded processing durations.")
    st.warning("These are descriptive associations in the analysed dataset. They do not establish causation or represent all U.S. employment applications.")

elif page == "About the Model":
    header("About the Model", "Methodology, configuration, evaluation and limitations.")
    details = pd.DataFrame({
        "Item": ["Algorithm", "Number of clusters", "Batch size", "Random state", "Training records", "Original input features", "Transformed features"],
        "Value": ["MiniBatch K-Means", "5", "256", "42", "535,328", "10", str(model.n_features_in_)]
    })
    st.markdown("### Model configuration")
    st.dataframe(details, hide_index=True, use_container_width=True)
    a, b, c = st.columns(3)
    a.metric("Silhouette score", "0.0991")
    b.metric("Clusters", "5")
    c.metric("Smallest cluster", "13.84%")
    st.markdown("### How it works")
    st.write("The user provides employment-related input features. The fitted preprocessing pipeline imputes and scales numerical variables and encodes categorical variables. The transformed record is then passed to the trained MiniBatch K-Means model, which assigns it to one of five learned clusters.")
    st.markdown("### Limitations")
    st.markdown("""
    - The Silhouette Score of 0.0991 indicates substantial overlap between clusters.
    - Cluster assignment represents similarity to learned groups, not an outcome prediction.
    - The model does not predict certification, denial or withdrawal.
    - Cluster profiles are descriptive summaries of the analysed dataset.
    - The model is intended for exploratory segmentation and business understanding.
    """)

st.divider()
st.caption("PERM Employment Analytics | Academic project — Data Science for Business Applications | HCT")
