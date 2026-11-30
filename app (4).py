from pathlib import Path
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# PAGE SETUP
# ============================================================
st.set_page_config(
    page_title="PERM | Employment Intelligence",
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

# Only the Cluster 0 information supplied by the user is included.
# Add verified statistics for other clusters when available.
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


# ============================================================
# ARTIFACT LOADING
# ============================================================
def artifact_path(filename):
    original = Path(filename)
    downloaded_name = f"{original.stem} (1){original.suffix}"
    for folder in (BASE_DIR / "models", BASE_DIR):
        for candidate_name in (filename, downloaded_name):
            candidate = folder / candidate_name
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        f"Cannot find {filename}. Put it inside the models/ folder "
        "or beside app.py."
    )


@st.cache_resource(show_spinner="Preparing the analytics workspace...")
def load_artifacts():
    model_file = artifact_path("minibatch_kmeans.pkl")
    pipeline_file = artifact_path("preprocessing_pipeline.pkl")
    return joblib.load(model_file), joblib.load(pipeline_file)


# ============================================================
# VISUAL SYSTEM
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --ink: #15263D;
        --muted: #68788D;
        --teal: #0C8B83;
        --teal-light: #E7F5F3;
        --line: #E5EBF2;
        --surface: #FFFFFF;
    }
    .stApp {
        background:
          radial-gradient(circle at 90% 0%, rgba(12,139,131,.07), transparent 26rem),
          #F4F7FB;
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }
    .block-container {
        max-width: 1450px;
        padding-top: 1.35rem;
        padding-bottom: 3.2rem;
    }
    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--ink);
        letter-spacing: -.035em;
    }
    h2 { font-weight: 800 !important; }
    p, label, .stMarkdown { color: #31445C; }
    section[data-testid="stSidebar"] {
        background: #14263D;
        border-right: 1px solid rgba(255,255,255,.08);
    }
    /* Keep ordinary sidebar text light, but do not force alert text to white. */
    section[data-testid="stSidebar"] * { color: #EAF1F7; }
    section[data-testid="stSidebar"] div[data-testid="stAlert"],
    section[data-testid="stSidebar"] div[data-testid="stAlert"] *,
    section[data-testid="stSidebar"] [data-testid="stNotification"],
    section[data-testid="stSidebar"] [data-testid="stNotification"] * {
        color: #14532D !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stAlert"] {
        background: #EAF7EF !important;
        border: 1px solid #B9E4C8 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 10px;
        padding: .38rem .55rem;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,.08);
    }
    .brand-mark {
        display: flex; align-items: center; gap: 10px;
        padding: .25rem 0 .8rem 0;
    }
    .brand-icon {
        width: 42px; height: 42px; display:flex; align-items:center;
        justify-content:center; border-radius: 13px;
        background: linear-gradient(135deg,#13A89B,#08756F);
        color: white; font-size: 21px; font-weight: 800;
        box-shadow: 0 8px 20px rgba(12,139,131,.25);
    }
    .brand-name { color:#fff; font-weight:800; font-size:1.02rem; }
    .brand-sub { color:#9FB2C5; font-size:.72rem; margin-top:1px; }
    .hero {
        position:relative; overflow:hidden;
        background: linear-gradient(112deg,#14263D 0%,#1B4B60 57%,#087F78 100%);
        padding: 1.85rem 2rem;
        border-radius: 23px;
        margin: .1rem 0 1.45rem 0;
        box-shadow: 0 16px 38px rgba(21,48,72,.14);
    }
    .hero:after {
        content:""; position:absolute; width:260px; height:260px;
        right:-72px; top:-130px; border:1px solid rgba(255,255,255,.2);
        border-radius:50%;
        box-shadow:0 0 0 28px rgba(255,255,255,.035),
                   0 0 0 58px rgba(255,255,255,.025);
    }
    .hero-kicker {
        color:#9AE5DC; font-size:.72rem; font-weight:800;
        letter-spacing:.16em; text-transform:uppercase; margin-bottom:.7rem;
    }
    .hero-title {
        color:#fff; font-family:'Manrope',sans-serif;
        font-size:clamp(1.8rem,3vw,2.55rem); font-weight:800;
        letter-spacing:-.045em; line-height:1.12; margin:0 0 .6rem 0;
    }
    .hero-copy {
        color:#D6E7ED; font-size:.98rem; line-height:1.55;
        max-width:780px; margin:0;
    }
    .hero-tag {
        display:inline-block; margin-top:1rem; padding:.35rem .7rem;
        border-radius:99px; color:#DDF8F4;
        border:1px solid rgba(221,248,244,.28);
        background:rgba(255,255,255,.08); font-size:.72rem;
        font-weight:700; letter-spacing:.04em;
    }
    .section-kicker {
        color:#0B8B83; font-size:.7rem; font-weight:800;
        letter-spacing:.14em; text-transform:uppercase; margin-bottom:.25rem;
    }
    .section-intro { color:#718096; font-size:.9rem; margin-top:-.25rem; }
    div[data-testid="stMetric"] {
        background:#fff; border:1px solid var(--line);
        border-radius:17px; padding:1rem 1.1rem;
        box-shadow:0 5px 18px rgba(25,45,70,.035);
        transition:transform .18s ease, box-shadow .18s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform:translateY(-2px);
        box-shadow:0 10px 25px rgba(25,45,70,.075);
    }
    div[data-testid="stMetricLabel"] {
        color:#728196; font-size:.78rem; font-weight:700;
    }
    div[data-testid="stMetricValue"] {
        color:#172D46; font-family:'Manrope',sans-serif; font-weight:800;
    }
    .panel {
        background:#fff; border:1px solid var(--line);
        border-radius:18px; padding:1.1rem 1.25rem;
        box-shadow:0 5px 18px rgba(25,45,70,.035);
        height:100%;
    }
    .panel-title { color:#172D46; font-weight:800; font-size:1rem; }
    .panel-caption { color:#718096; font-size:.8rem; margin-top:.25rem; }
    .big-number {
        color:#0B817A; font-family:'Manrope',sans-serif;
        font-size:1.65rem; font-weight:800; margin:.45rem 0 .1rem 0;
    }
    .small-label {
        color:#728196; font-size:.72rem; font-weight:800;
        letter-spacing:.08em; text-transform:uppercase;
    }
    .pill {
        display:inline-block; padding:.28rem .62rem; border-radius:99px;
        background:#E7F5F3; color:#087A73; font-size:.72rem; font-weight:800;
    }
    .note {
        background:#EEF5FA; border:1px solid #DFEAF2;
        border-radius:13px; padding:.85rem 1rem;
        color:#4D6279; font-size:.84rem;
    }
    .stButton > button, .stFormSubmitButton > button,
    .stDownloadButton > button {
        border-radius:11px; font-weight:700; min-height:2.7rem;
    }
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"] {
        background:linear-gradient(110deg,#087F78,#13A89B);
        color:white; border:0;
    }
    div[data-testid="stDataFrame"] {
        border:1px solid var(--line); border-radius:13px; overflow:hidden;
    }
    div[data-testid="stAlert"] { border-radius:13px; }
    section[data-testid="stSidebar"] div[data-testid="stAlert"] p,
    section[data-testid="stSidebar"] div[data-testid="stAlert"] span {
        color: #14532D !important;
    }
    div[data-testid="stTabs"] button { font-weight:700; }
    hr { border-color:#E5EBF2; }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD MODEL AND ENCODER
# ============================================================
try:
    model, pipeline = load_artifacts()
except Exception as exc:
    st.error("The trained model or preprocessing pipeline could not be loaded.")
    st.exception(exc)
    st.info(
        "Verify the two .pkl files and check that the deployment versions of "
        "scikit-learn, NumPy, SciPy and joblib are compatible with training."
    )
    st.stop()

try:
    encoder = pipeline.named_transformers_["categorical"].named_steps["encoder"]
    category_options = {
        feature: sorted(
            {str(value) for value in values if pd.notna(value)}
        )
        for feature, values in zip(CATEGORICAL_FEATURES, encoder.categories_)
    }
except Exception as exc:
    st.error("The fitted categorical encoder could not be read.")
    st.exception(exc)
    st.info(
        "This app expects pipeline.named_transformers_['categorical'] "
        "and a pipeline step called 'encoder'."
    )
    st.stop()


# ============================================================
# UTILITIES
# ============================================================
def money(value):
    return f"${value:,.0f}"


def cluster_label(cluster_id):
    info = CLUSTERS.get(int(cluster_id))
    return info["name"] if info else f"Cluster {int(cluster_id)}"


def make_input_frame(wage, processing_days_log, categories):
    values = {
        "ANNUALIZED_WAGE": float(wage),
        "PROCESSING_DAYS_LOG": float(processing_days_log),
    }
    values.update(categories)
    return pd.DataFrame([values], columns=MODEL_FEATURES)


def run_prediction(frame):
    transformed = pipeline.transform(frame)
    result = model.predict(transformed)
    return int(np.asarray(result).reshape(-1)[0])


def safe_html(value):
    return html.escape(str(value))


def section_heading(kicker, title, description=None):
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.markdown(f"## {title}")
    if description:
        st.markdown(f'<div class="section-intro">{description}</div>', unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand-mark">
          <div class="brand-icon">P</div>
          <div>
            <div class="brand-name">PERM INTELLIGENCE</div>
            <div class="brand-sub">Employment analytics suite</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    page = st.radio(
        "WORKSPACE",
        [
            "Executive Overview",
            "Cluster Intelligence",
            "Profile Lab",
            "Model & Methodology",
        ],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**SYSTEM STATUS**")
    st.success("Models loaded")
    st.caption("MiniBatch K-Means")
    st.caption("Preprocessing pipeline active")
    st.markdown("---")
    st.caption("PERM Employment Analytics")
    st.caption("Interactive analytical workspace")


# ============================================================
# HERO
# ============================================================
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Labor certification • Data intelligence</div>
      <div class="hero-title">PERM Employment<br>Analytics</div>
      <p class="hero-copy">
        Discover patterns across employment profiles, explore segment
        characteristics, and evaluate a new job profile through the trained
        machine-learning pipeline.
      </p>
      <span class="hero-tag">● &nbsp; ANALYTICS WORKSPACE</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================
if page == "Executive Overview":
    section_heading(
        "01 / Overview",
        "Executive snapshot",
        "A concise view of the verified cluster information currently configured in the application.",
    )

    known_records = sum(v["records"] for v in CLUSTERS.values())
    known_share = sum(v["share"] for v in CLUSTERS.values())
    weighted_mean_wage = (
        sum(v["mean_wage"] * v["records"] for v in CLUSTERS.values()) / known_records
        if known_records else 0
    )
    weighted_mean_days = (
        sum(v["mean_days"] * v["records"] for v in CLUSTERS.values()) / known_records
        if known_records else 0
    )
    number_of_model_clusters = getattr(model, "n_clusters", "—")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Model clusters", str(number_of_model_clusters))
    k2.metric("Profiles documented", f"{known_records:,}")
    k3.metric("Documented share", f"{known_share:.2f}%")
    k4.metric("Mean annualized wage", money(weighted_mean_wage))

    st.markdown("")
    left, right = st.columns([1.25, .85], gap="large")

    with left:
        st.markdown(
            """
            <div class="panel">
              <div class="panel-title">Featured segment</div>
              <div class="panel-caption">Verified segment summary supplied with the project code</div>
            """,
            unsafe_allow_html=True,
        )
        for cid, item in CLUSTERS.items():
            st.markdown(f"### {safe_html(item['name'])}")
            st.markdown(
                f'<span class="pill">Cluster {cid}</span>',
                unsafe_allow_html=True,
            )
            st.markdown("")
            st.progress(min(max(item["share"] / 100, 0), 1))
            st.caption(f"{item['share']:.2f}% of the dataset, as recorded in the supplied summary")
            st.markdown(
                f"**Leading education:** {safe_html(item['education'])}"
            )
            st.markdown(
                f"**Leading occupations:** {safe_html(item['occupation'])}"
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown(
            """
            <div class="panel">
              <div class="panel-title">Segment indicators</div>
              <div class="panel-caption">Wage and processing-time benchmarks</div>
            """,
            unsafe_allow_html=True,
        )
        if CLUSTERS:
            first = next(iter(CLUSTERS.values()))
            st.markdown('<div class="small-label">Median annualized wage</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="big-number">{money(first["median_wage"])}</div>', unsafe_allow_html=True)
            st.markdown('<div class="small-label">Median processing time</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="big-number">{first["median_days"]:,} days</div>', unsafe_allow_html=True)
            st.markdown('<div class="small-label">Mean processing time</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="big-number">{first["mean_days"]:,.1f} days</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    st.markdown("### Explore the indicators")
    if CLUSTERS:
        selected_id = st.selectbox(
            "Choose a documented cluster",
            list(CLUSTERS.keys()),
            format_func=lambda x: f"Cluster {x} · {CLUSTERS[x]['name']}",
            key="overview_cluster",
        )
        d = CLUSTERS[selected_id]
        tab_wage, tab_time, tab_profile = st.tabs(
            ["Wage analysis", "Processing time", "Profile details"]
        )
        with tab_wage:
            wage_chart = pd.DataFrame(
                {"Annualized wage (USD)": [d["mean_wage"], d["median_wage"]]},
                index=["Mean", "Median"],
            )
            st.bar_chart(wage_chart, color="#0C8B83")
            st.caption("Mean and median annualized wage for the selected documented cluster.")
        with tab_time:
            time_chart = pd.DataFrame(
                {"Processing days": [d["mean_days"], d["median_days"]]},
                index=["Mean", "Median"],
            )
            st.bar_chart(time_chart, color="#2876A8")
            st.caption("Mean and median processing time for the selected documented cluster.")
        with tab_profile:
            st.dataframe(
                pd.DataFrame(
                    [
                        ["Cluster", selected_id],
                        ["Segment", d["name"]],
                        ["Records", f"{d['records']:,}"],
                        ["Share", f"{d['share']:.2f}%"],
                        ["Mean wage", money(d["mean_wage"])],
                        ["Median wage", money(d["median_wage"])],
                        ["Mean processing days", f"{d['mean_days']:.2f}"],
                        ["Median processing days", f"{d['median_days']:.0f}"],
                        ["Education", d["education"]],
                        ["Leading occupations", d["occupation"]],
                    ],
                    columns=["Indicator", "Value"],
                ),
                use_container_width=True,
                hide_index=True,
            )

    st.markdown(
        """
        <div class="note">
          <strong>Data transparency:</strong> the code provided for this revision
          contains a verified descriptive summary for Cluster 0 only. The model's
          total cluster count comes from the loaded model, but the other cluster
          profiles and dataset-wide totals are not inferred or fabricated.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# CLUSTER INTELLIGENCE
# ============================================================
elif page == "Cluster Intelligence":
    section_heading(
        "02 / Segmentation",
        "Cluster intelligence",
        "Inspect the characteristics and descriptive indicators available for each documented segment.",
    )

    cluster_ids = sorted(CLUSTERS.keys())
    chosen = st.selectbox(
        "Select segment",
        cluster_ids,
        format_func=lambda x: f"Cluster {x} — {CLUSTERS[x]['name']}",
    )
    d = CLUSTERS[chosen]

    a, b, c, e = st.columns(4)
    a.metric("Records", f"{d['records']:,}")
    b.metric("Segment share", f"{d['share']:.2f}%")
    c.metric("Mean wage", money(d["mean_wage"]))
    e.metric("Median processing", f"{d['median_days']:,} days")

    st.markdown("")
    t1, t2, t3 = st.tabs(["Compensation", "Processing", "Segment composition"])

    with t1:
        st.markdown("### Compensation benchmarks")
        chart_df = pd.DataFrame(
            {"Annualized wage (USD)": [d["mean_wage"], d["median_wage"]]},
            index=["Mean annualized wage", "Median annualized wage"],
        )
        st.bar_chart(chart_df, color="#0C8B83")
        gap = d["mean_wage"] - d["median_wage"]
        st.info(
            f"The mean is {money(abs(gap))} "
            f"{'above' if gap >= 0 else 'below'} the median in this documented profile."
        )

    with t2:
        st.markdown("### Processing-time benchmarks")
        chart_df = pd.DataFrame(
            {"Processing days": [d["mean_days"], d["median_days"]]},
            index=["Mean processing time", "Median processing time"],
        )
        st.bar_chart(chart_df, color="#2876A8")
        st.caption(
            "The supplied summary reports the mean and median processing time. "
            "No distribution-level records were included in the code."
        )

    with t3:
        st.markdown("### Education and occupation signals")
        st.markdown(
            f"""
            <div class="panel">
              <div class="small-label">Education profile</div>
              <div class="big-number">{safe_html(d['education'])}</div>
              <hr>
              <div class="small-label">Leading occupations</div>
              <p>{safe_html(d['occupation'])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Download this segment summary")
    export_df = pd.DataFrame([{"Cluster ID": chosen, **d}])
    st.download_button(
        "Download cluster summary (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name=f"perm_cluster_{chosen}_summary.csv",
        mime="text/csv",
        use_container_width=False,
    )


# ============================================================
# PROFILE LAB
# ============================================================
elif page == "Profile Lab":
    section_heading(
        "03 / Interactive analysis",
        "Employment profile lab",
        "Submit a profile to the same fitted preprocessing pipeline and clustering model used by the application.",
    )

    st.markdown(
        """
        <div class="note">
          <strong>Before you begin:</strong> enter the processing-days value on
          the exact log-transformed scale used during model training. The app
          does not convert raw days automatically because the original
          transformation formula was not included in the supplied code.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("")

    with st.form("profile_analysis_form", clear_on_submit=False):
        st.markdown("#### Step 1 · Numeric characteristics")
        wage_col, days_col = st.columns(2)
        with wage_col:
            wage = st.number_input(
                "Annualized wage (USD)",
                min_value=0.0,
                max_value=2_000_000.0,
                value=88691.0,
                step=1000.0,
                help="Annualized wage in USD, as used in model training.",
            )
        with days_col:
            processing_log = st.number_input(
                "Processing days (log scale)",
                min_value=0.0,
                max_value=20.0,
                value=0.0,
                step=0.1,
                help="Enter PROCESSING_DAYS_LOG, not raw processing days.",
            )

        st.markdown("---")
        st.markdown("#### Step 2 · Employment and employer characteristics")
        selected = {}
        left_features = CATEGORICAL_FEATURES[:4]
        right_features = CATEGORICAL_FEATURES[4:]
        left_col, right_col = st.columns(2)

        for col, features in ((left_col, left_features), (right_col, right_features)):
            with col:
                for feature in features:
                    options = category_options.get(feature, [])
                    label = feature.replace("_", " ").title()
                    if options:
                        selected[feature] = st.selectbox(
                            label,
                            options,
                            key=f"profile_{feature}",
                        )
                    else:
                        selected[feature] = st.text_input(
                            label,
                            key=f"profile_text_{feature}",
                        )

        st.markdown("---")
        run = st.form_submit_button(
            "Run cluster analysis  →",
            type="primary",
            use_container_width=True,
        )

    if run:
        missing = [
            key.replace("_", " ").title()
            for key, value in selected.items()
            if value is None or str(value).strip() == ""
        ]
        if missing:
            st.warning("Please complete these fields: " + ", ".join(missing))
        else:
            try:
                frame = make_input_frame(wage, processing_log, selected)
                cluster_id = run_prediction(frame)
                detail = CLUSTERS.get(cluster_id)

                st.markdown("")
                st.success("Analysis completed successfully.")
                st.markdown("### Classification result")
                result_col, detail_col = st.columns([.8, 1.2], gap="large")
                with result_col:
                    st.markdown(
                        f"""
                        <div class="panel">
                          <div class="small-label">Predicted cluster</div>
                          <div class="big-number">Cluster {cluster_id}</div>
                          <p><strong>{safe_html(cluster_label(cluster_id))}</strong></p>
                          <span class="pill">MiniBatch K-Means result</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with detail_col:
                    if detail:
                        st.markdown(
                            f"""
                            <div class="panel">
                              <div class="panel-title">Known segment description</div>
                              <p><strong>Education:</strong> {safe_html(detail['education'])}</p>
                              <p><strong>Leading occupations:</strong> {safe_html(detail['occupation'])}</p>
                              <p><strong>Median annualized wage:</strong> {money(detail['median_wage'])}</p>
                              <p><strong>Median processing time:</strong> {detail['median_days']:,} days</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.warning(
                            "The model returned this cluster ID, but no verified "
                            "descriptive profile for it has been added to the app."
                        )

                with st.expander("Review the exact model input", expanded=False):
                    st.dataframe(frame, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download submitted profile",
                        data=frame.to_csv(index=False).encode("utf-8"),
                        file_name="perm_profile_input.csv",
                        mime="text/csv",
                    )

            except Exception as exc:
                st.error("The model could not classify this profile.")
                st.exception(exc)
                st.info(
                    "The input columns, categories and data types must match "
                    "the fitted preprocessing pipeline exactly."
                )


# ============================================================
# MODEL & METHODOLOGY
# ============================================================
elif page == "Model & Methodology":
    section_heading(
        "04 / Model transparency",
        "Model & methodology",
        "Understand the analytical workflow, feature set, and model artifacts powering the application.",
    )

    n_clusters = getattr(model, "n_clusters", None)
    m1, m2, m3 = st.columns(3)
    m1.metric("Algorithm", "MiniBatch K-Means")
    m2.metric("Configured clusters", str(n_clusters) if n_clusters is not None else "Not exposed")
    m3.metric("Input features", str(len(MODEL_FEATURES)))

    st.markdown("### Analytical workflow")
    stages = [
        ("01", "Profile input", "Collect wage, processing and categorical characteristics."),
        ("02", "Preprocessing", "Apply the saved transformation pipeline."),
        ("03", "Clustering", "Assign the profile using the trained MiniBatch K-Means model."),
        ("04", "Interpretation", "Display the cluster ID and any available verified description."),
    ]
    cols = st.columns(4)
    for col, (num, title, description) in zip(cols, stages):
        with col:
            st.markdown(
                f"""
                <div class="panel">
                  <div class="big-number">{num}</div>
                  <div class="panel-title">{title}</div>
                  <div class="panel-caption">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")
    st.markdown("### Features used by the model")
    feature_df = pd.DataFrame(
        {
            "Feature": MODEL_FEATURES,
            "Type": ["Numeric"] * len(NUMERIC_FEATURES)
                    + ["Categorical"] * len(CATEGORICAL_FEATURES),
            "Input role": [
                "Annualized wage",
                "Log-transformed processing time",
                "Employer state",
                "Work state",
                "Prevailing wage SOC title",
                "Education requirement",
                "Training requirement",
                "Foreign language requirement",
                "Foreign worker ownership interest",
                "Location match",
            ],
        }
    )
    selected_type = st.multiselect(
        "Filter feature types",
        ["Numeric", "Categorical"],
        default=["Numeric", "Categorical"],
    )
    st.dataframe(
        feature_df[feature_df["Type"].isin(selected_type)],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Loaded model artifacts")
    model_file = artifact_path("minibatch_kmeans.pkl")
    pipeline_file = artifact_path("preprocessing_pipeline.pkl")
    st.markdown(
        f"""
        <div class="panel">
          <p><strong>Clustering model</strong><br>{safe_html(model_file.name)}</p>
          <hr>
          <p><strong>Preprocessing pipeline</strong><br>{safe_html(pipeline_file.name)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Show fitted categorical values"):
        for feature in CATEGORICAL_FEATURES:
            values = category_options.get(feature, [])
            st.markdown(f"**{feature.replace('_', ' ').title()}**")
            st.caption(f"{len(values):,} fitted categories")
            st.write(", ".join(values[:40]) if values else "No categories found.")
            if len(values) > 40:
                st.caption("Showing the first 40 categories.")


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
foot_left, foot_right = st.columns([2, 1])
with foot_left:
    st.caption("PERM EMPLOYMENT ANALYTICS  •  MACHINE-LEARNING DASHBOARD")
with foot_right:
    st.caption("Exploratory analytics, not legal advice")
