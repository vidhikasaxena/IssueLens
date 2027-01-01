
import sys
from pathlib import Path

import streamlit as st
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from predict import predict_issue, model
from explain import explain_prediction
from similarity import find_similar_issues, df


st.set_page_config(
    page_title="IssueLens",
    page_icon="🔍",
    layout="wide"
)


st.title("🔍 IssueLens")
st.subheader("Intelligent GitHub Issue Analyzer")

st.write(
    "Analyze GitHub issues using Machine Learning. "
    "Predict issue categories and discover similar historical issues."
)

st.divider()



analyze_tab, statistics_tab = st.tabs(
    ["🔍 Analyze Issue", "📊 Statistics Dashboard"]
)

with analyze_tab:

    st.header("Analyze an Issue")

    repo_options = sorted(
        df["repo"].dropna().unique().tolist()
    )

    with st.form("issue_form"):

        title = st.text_input(
            "Issue Title",
            placeholder="Enter the issue title..."
        )

        body = st.text_area(
            "Issue Description",
            placeholder="Describe the issue here...",
            height=200
        )

        repo = st.selectbox(
            "Select GitHub Repository",
            repo_options
        )

        submitted = st.form_submit_button(
            "Analyze Issue",
            type="primary"
        )

    if submitted:

        if not title.strip():
            st.error("Please enter an issue title.")

        else:

            st.divider()

            st.header("1. Issue Classification")

            prediction, confidence, probabilities = predict_issue(
                title,
                body
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Category",
                    prediction.capitalize()
                )

            with col2:
                st.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

            if confidence < 50:
                st.warning(
                    "The model has relatively low confidence "
                    "in this prediction."
                )

            st.subheader("Category Probabilities")

            probability_df = pd.DataFrame({
                "Category": model.classes_,
                "Probability": probabilities * 100
            })

            st.bar_chart(
                probability_df.set_index("Category")
            )

            st.divider()
            st.header("2. Prediction Explanation")

            explanation_prediction, explanations = explain_prediction(
                title,
                body
            )

            if explanations:

                st.write(
                    "Words and phrases supporting the predicted category:"
                )

                explanation_df = pd.DataFrame(
                    explanations,
                    columns=["Word / Phrase", "Contribution"]
                )

                st.dataframe(
                    explanation_df,
                    hide_index=True,
                    use_container_width=True
                )

            else:
                st.info(
                    "No strong positive word contributions found."
                )

            st.divider()
            st.header("3. Similar Historical Issues")

            results = find_similar_issues(
                title,
                body,
                repo,
                top_n=5
            )

            if results.empty:

                st.warning(
                    "No historical issues found for this repository."
                )

            else:

                st.write(
                    f"Top {len(results)} similar issues from **{repo}**:"
                )

                display_df = results[
                    [
                        "issue_number",
                        "title",
                        "similarity_score",
                        "url"
                    ]
                ].copy()

                display_df["similarity_score"] = (
                    display_df["similarity_score"] * 100
                ).round(2)

                display_df.rename(
                    columns={
                        "issue_number": "Issue Number",
                        "title": "Issue Title",
                        "similarity_score": "Similarity (%)",
                        "url": "GitHub Link"
                    },
                    inplace=True
                )

                st.dataframe(
                    display_df,
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "GitHub Link": st.column_config.LinkColumn(
                            "GitHub Link",
                            display_text="Open Issue"
                        )
                    }
                )



with statistics_tab:

    st.header("Historical Issue Statistics")

    stats_df = df.copy()

    stats_df["created_at"] = pd.to_datetime(
        stats_df["created_at"],
        errors="coerce",
        utc=True
    )

    total_issues = len(stats_df)

    total_repos = stats_df["repo"].nunique()

    if "state" in stats_df.columns:

        stats_df["state"] = (
            stats_df["state"]
            .fillna("Unknown")
            .str.lower()
            .str.strip()
        )

        open_issues = (stats_df["state"] == "open").sum()
        closed_issues = (stats_df["state"] == "closed").sum()

    else:
        open_issues = 0
        closed_issues = 0

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Issues", total_issues)
    col2.metric("Repositories", total_repos)
    col3.metric("Open Issues", int(open_issues))
    col4.metric("Closed Issues", int(closed_issues))

    st.divider()

    st.subheader("Issues per Repository")

    repo_counts = (
        stats_df["repo"]
        .value_counts()
        .rename_axis("Repository")
        .reset_index(name="Number of Issues")
    )

    st.bar_chart(
        repo_counts.set_index("Repository")
    )

    st.divider()

    st.subheader("Issue Status Distribution")

    if "state" in stats_df.columns:

        status_counts = (
            stats_df["state"]
            .value_counts()
            .rename_axis("Status")
            .reset_index(name="Number of Issues")
        )

        st.bar_chart(
            status_counts.set_index("Status")
        )

    else:
        st.info("Status information is not available.")

    st.divider()

    st.subheader("Issues Collected Over Time")

    date_df = stats_df.dropna(
        subset=["created_at"]
    ).copy()

    if not date_df.empty:

        date_df["Month"] = (
            date_df["created_at"]
            .dt.tz_convert(None)
            .dt.to_period("M")
            .dt.to_timestamp()
        )

        monthly_counts = (
            date_df.groupby("Month")
            .size()
            .reset_index(name="Number of Issues")
        )

        st.line_chart(
            monthly_counts.set_index("Month")
        )

    else:
        st.info("No valid issue creation dates available.")

    st.divider()


    st.subheader("Repository Summary")

    summary = (
        stats_df.groupby("repo")
        .agg(
            Total_Issues=("issue_number", "count"),
        )
        .reset_index()
        .rename(
            columns={
                "repo": "Repository",
                "Total_Issues": "Total Issues"
            }
        )
        .sort_values(
            by="Total Issues",
            ascending=False
        )
    )

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True
    )


st.divider()

