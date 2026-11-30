import sys
import sklearn
import numpy
import scipy
import joblib
import pandas
import streamlit as st
import os
import sys
import joblib
import sklearn
import scipy
import streamlit as st
import pandas as pd
import numpy as np

print("Python:", sys.version)
print("Scikit-learn:", sklearn.__version__)
print("NumPy:", numpy.__version__)
print("SciPy:", scipy.__version__)
print("Joblib:", joblib.__version__)
print("Pandas:", pandas.__version__)


st.set_page_config(
    page_title="PERM Employment Analytics",
    page_icon="📊",
    layout="wide"
)
# =========================================
# 1. PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="PERM Employment Analytics",
    page_icon="📊",
    layout="wide"
)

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

model, pipeline = load_artifacts()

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
    },
    1: {
        "name": "Lower-Wage and Diverse Occupational Roles",
        "records": 87720,
        "percentage": 16.39,
        "median_wage": 31907.20,
        "median_days": 168,
        "education": "Unknown (57.77%)",
        "occupation": "Meat, Poultry, and Fish Cutters (10.92%)",
        "geography": "California, Texas, and Georgia",
        "description": (
            "Characterised by lower median wages and a diverse "
            "occupational profile. Education information is frequently unspecified."
        )
    },
    2: {
        "name": "Higher-Wage, Advanced-Education Roles",
        "records": 105713,
        "percentage": 19.75,
        "median_wage": 114774,
        "median_days": 119,
        "education": "Master's (61.00%)",
        "occupation": "Software Developers, Applications (29.27%)",
        "geography": "Strong concentration in California",
        "description": (
            "Associated with higher wages, advanced education requirements, "
            "and a strong concentration in California."
        )
    },
    3: {
        "name": "Master's-Level Professional Roles",
        "records": 143948,
        "percentage": 26.89,
        "median_wage": 89814,
        "median_days": 113,
        "education": "Master's (97.02%)",
        "occupation": "Software Developers, Applications (41.64%)",
        "geography": "Texas, Washington, and New Jersey",
        "description": (
            "The largest segment, strongly dominated by Master's-level "
            "education requirements and professional technology occupations."
        )
    },
    4: {
        "name": "Bachelor's-Level Roles with Shorter Processing Times",
        "records": 74114,
        "percentage": 13.84,
        "median_wage": 89378,
        "median_days": 62,
        "education": "Bachelor's (83.04%)",
        "occupation": "Software Developers, Applications (33.89%)",
        "geography": "Texas, California, and New York",
        "description": (
            "Primarily associated with Bachelor's-level requirements "
            "and the shortest median processing duration among the five clusters."
        )
    }
}

# =========================================
# 5. APPLICATION HEADER
# =========================================

st.title("📊 PERM Employment Analytics")
st.markdown(
    "### Intelligent Employment Application Segmentation"
)

st.write(
    "Explore employment-related records through an unsupervised "
    "machine learning model that identifies five segments based on "
    "wages, occupations, education, geography, and processing duration."
)

st.divider()

# =========================================
# 6. OVERVIEW DASHBOARD
# =========================================

st.subheader("Dataset Segmentation Overview")

m1, m2, m3 = st.columns(3)

m1.metric("Total Records", "535,328")
m2.metric("Identified Segments", "5")
m3.metric("Selected Model", "MiniBatch K-Means")

distribution = pd.DataFrame({
    "Cluster": [f"Cluster {i}" for i in range(5)],
    "Records": [
        cluster_profiles[i]["records"] for i in range(5)
    ],
    "Percentage": [
        cluster_profiles[i]["percentage"] for i in range(5)
    ]
})

st.write("**Distribution of Employment Segments**")
st.bar_chart(
    distribution.set_index("Cluster")["Records"]
)

st.caption(
    "The chart displays the number of records assigned to each cluster."
)

st.divider()

# =========================================
# 7. USER INPUT FORM
# =========================================

st.subheader("Explore an Employment Record")

st.write(
    "Enter the employment-related details below to identify "
    "the cluster most similar to your submitted record."
)

with st.form("perm_input_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Compensation and Processing**")

        annual_wage = st.number_input(
            "Annualized Wage (USD)",
            min_value=208.0,
            max_value=10000000.0,
            value=90000.0,
            step=1000.0
        )

        processing_days = st.number_input(
            "Processing Duration (Days)",
            min_value=0,
            max_value=10000,
            value=120,
            step=1
        )

        employer_state = st.selectbox(
            "Employer State",
            category_options["EMPLOYER_STATE"]
        )

        work_state = st.selectbox(
            "Work State",
            category_options["JOB_INFO_WORK_STATE"]
        )

    with col2:
        st.markdown("**Job and Education Information**")

        occupation = st.selectbox(
            "Occupation / SOC Title",
            category_options["PW_SOC_TITLE"]
        )

        education = st.selectbox(
            "Education Requirement",
            category_options["JOB_INFO_EDUCATION"]
        )

        training = st.selectbox(
            "Training Requirement",
            category_options["JOB_INFO_TRAINING"]
        )

        foreign_language = st.selectbox(
            "Foreign Language Requirement",
            category_options["JOB_INFO_FOREIGN_LANG_REQ"]
        )

    col3, col4 = st.columns(2)

    with col3:
        ownership = st.selectbox(
            "Foreign Ownership Interest",
            category_options["FW_OWNERSHIP_INTEREST"]
        )

    with col4:
        location_match = st.selectbox(
            "Employer and Work Location Relationship",
            category_options["LOCATION_MATCH"]
        )

    submitted = st.form_submit_button(
        "Analyze Employment Record",
        use_container_width=True
    )

# =========================================
# 8. VALIDATION AND CLUSTER ASSIGNMENT
# =========================================

if submitted:

    if annual_wage <= 0:
        st.error("Please enter a valid positive annual wage.")

    elif processing_days < 0:
        st.error("Processing duration cannot be negative.")

    else:

        input_data = pd.DataFrame([{
            "ANNUALIZED_WAGE": annual_wage,
            "PROCESSING_DAYS_LOG": np.log1p(processing_days),
            "EMPLOYER_STATE": employer_state,
            "JOB_INFO_WORK_STATE": work_state,
            "PW_SOC_TITLE": occupation,
            "JOB_INFO_EDUCATION": education,
            "JOB_INFO_TRAINING": training,
            "JOB_INFO_FOREIGN_LANG_REQ": foreign_language,
            "FW_OWNERSHIP_INTEREST": ownership,
            "LOCATION_MATCH": location_match
        }])

        try:
            transformed_data = pipeline.transform(input_data)

            assigned_cluster = int(
                model.predict(transformed_data)[0]
            )

            profile = cluster_profiles[assigned_cluster]

            st.divider()
            st.subheader("Analysis Results")

            st.success(
                f"Your employment record belongs to Cluster {assigned_cluster}"
            )

            st.markdown(f"## {profile['name']}")

            r1, r2, r3 = st.columns(3)

            r1.metric(
                "Cluster Size",
                f"{profile['records']:,}"
            )

            r2.metric(
                "Cluster Share",
                f"{profile['percentage']:.2f}%"
            )

            r3.metric(
                "Cluster Median Wage",
                f"${profile['median_wage']:,.0f}"
            )

            st.subheader("Understanding Your Cluster")

            st.write(profile["description"])

            p1, p2 = st.columns(2)

            with p1:
                st.markdown("**Typical Education Requirement**")
                st.write(profile["education"])

                st.markdown("**Leading Occupational Category**")
                st.write(profile["occupation"])

            with p2:
                st.markdown("**Main Geographical Patterns**")
                st.write(profile["geography"])

                st.markdown("**Median Processing Duration**")
                st.write(f"{profile['median_days']} days")

            st.subheader("Input Compared with Cluster Profile")

            comparison = pd.DataFrame({
                "Measure": ["Annualized Wage", "Processing Duration"],
                "Submitted Record": [annual_wage, processing_days],
                "Cluster Median": [
                    profile["median_wage"],
                    profile["median_days"]
                ]
            })

            display_comparison = comparison.copy()
            display_comparison["Submitted Record"] = (
                display_comparison["Submitted Record"].map(
                    lambda x: f"${x:,.2f}" if x == annual_wage
                    else f"{x:,.0f} days"
                )
            )
            display_comparison["Cluster Median"] = [
                f"${profile['median_wage']:,.2f}",
                f"{profile['median_days']} days"
            ]

            st.dataframe(
                display_comparison,
                hide_index=True,
                use_container_width=True
            )

            st.info(
                "The assigned cluster describes the group most similar "
                "to the submitted record according to the trained model. "
                "Cluster characteristics are group-level statistics, "
                "not individual predictions."
            )

        except Exception as error:
            st.error(
                f"Unable to process the submitted information: {error}"
            )

# =========================================
# 9. BUSINESS VALUE
# =========================================

st.divider()

st.subheader("Business Value")

b1, b2 = st.columns(2)

with b1:
    st.markdown("**Employment Segmentation**")
    st.write(
        "Groups records with similar employment-related characteristics."
    )

    st.markdown("**Wage Analysis**")
    st.write(
        "Supports comparisons of wage patterns across identified segments."
    )

with b2:
    st.markdown("**Workforce Insights**")
    st.write(
        "Highlights differences in occupations, education, and geography."
    )

    st.markdown("**Processing Analysis**")
    st.write(
        "Helps explore differences in recorded processing durations."
    )

st.warning(
    "This application performs unsupervised clustering. "
    "It does not predict whether a PERM application will be certified, "
    "denied, or withdrawn."
)

st.caption(
    "Academic project | Data Science for Business Applications | HCT"
)
