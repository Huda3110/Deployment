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
