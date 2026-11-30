# PERM Employment Application Segmentation Using Unsupervised Machine Learning

## Project Overview

This project applies unsupervised machine learning techniques to segment PERM employment application records into meaningful groups based on their employment-related characteristics.

The objective is to identify patterns and similarities across records using features such as wages, occupations, education requirements, geographical information, and processing duration.

The project uses clustering algorithms to discover employment-related segments and develops an interactive web application using Streamlit to demonstrate the practical use of the selected model.

## Project Objectives

- Explore and understand the PERM dataset.
- Clean and preprocess the data to ensure its suitability for machine learning.
- Perform Exploratory Data Analysis (EDA) to identify important patterns and trends.
- Apply feature engineering to prepare meaningful clustering features.
- Develop and compare multiple unsupervised machine learning models.
- Tune model hyperparameters and evaluate clustering performance.
- Deploy the selected clustering model through an interactive Streamlit web application.

## Dataset

**Dataset:** PERM Cases Dataset  
**Source:** Kaggle  
**Original size:** 535,476 records and 26 columns.

The dataset contains PERM-related employment application information, including employer details, job characteristics, wage information, education requirements, geographical information, and case outcomes.

After data cleaning, the final dataset contained **535,328 records**.

## Machine Learning Approach

Three clustering algorithms were explored and compared:

1. K-Means
2. MiniBatch K-Means
3. Bisecting K-Means

**Final selected model:** MiniBatch K-Means

The selected configuration uses:
- Number of clusters: 5
- Batch size: 256
- Silhouette Score: 0.0991

The model identifies five employment-related segments based on the selected input features.

## Technologies and Tools

- Python
- Google Colab
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- GitHub
- Streamlit Community Cloud

## Repository Structure

```text
PERM-Employment-Application-Segmentation/
│
├── PERM_Clustering_Analysis.ipynb
├── app.py
├── requirements.txt
├── models/
│   ├── minibatch_kmeans.pkl
│   └── preprocessing_pipeline.pkl
│
└── README.md
```

## Streamlit Web Application

The Streamlit application allows users to enter employment-related information and receive an assigned cluster based on the trained MiniBatch K-Means model.

The application aims to provide:
- Interactive input fields.
- Automated cluster assignment.
- Explanations of the assigned cluster's characteristics.
- Visualisations of cluster profiles.
- Business insights to support exploratory analysis.

**Live Application:** To be added after deployment.

## Important Note

This project uses unsupervised learning for exploratory segmentation. The resulting clusters represent similarities between employment-related records. They do not predict whether an application will be approved, denied, or withdrawn.

## Academic Project

Developed as part of the Data Science for Business Applications course at Higher Colleges of Technology (HCT).
