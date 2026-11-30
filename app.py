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
