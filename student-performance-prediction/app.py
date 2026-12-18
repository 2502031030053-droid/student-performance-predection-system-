"""Streamlit Application for the Student Performance Prediction System."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

from src.data_pipeline import (
    ALL_FEATURES,
    NUMERIC_FEATURES,
    generate_student_dataset,
    load_or_create_dataset,
    score_to_grade,
    score_to_risk,
)
from src.predictor import StudentPerformancePredictor
from src.train_models import train_all_models

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student_performance.csv"
MODELS_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    """Load or generate the student dataset."""
    return load_or_create_dataset(DATA_PATH)


@st.cache_resource(show_spinner=False)
def get_predictor() -> StudentPerformancePredictor:
    """Ensure models are trained and return cached predictor."""
    report_path = MODELS_DIR / "training_report.json"
    if not report_path.exists():
        train_all_models(BASE_DIR)
    return StudentPerformancePredictor(MODELS_DIR)


def render_sidebar(df: pd.DataFrame, predictor: StudentPerformancePredictor) -> str:
    """Render sidebar navigation, model selector, and quick actions."""
    st.sidebar.title("🎓 Student Performance AI")
    st.sidebar.caption("Scikit-learn + Deep Learning + Streamlit")

    available = predictor.available_models()
    best_model = predictor.report.get("best_model", available[0] if available else "")
    default_idx = available.index(best_model) if best_model in available else 0
    selected_model = st.sidebar.selectbox(
        "Active Prediction Model",
        options=available,
        index=default_idx,
    )

    st.sidebar.divider()
    st.sidebar.subheader("Dataset & Training Controls")
    st.sidebar.metric("Total Records", f"{len(df):,}")
    st.sidebar.metric("Pass Rate (>=50)", f"{(df['pass_status'] == 'Pass').mean() * 100:.1f}%")

    if st.sidebar.button("Retrain All Models", width="stretch"):
        with st.spinner("Training ML & Deep Learning models..."):
            train_all_models(BASE_DIR)
            st.cache_resource.clear()
            st.cache_data.clear()
        st.sidebar.success("Models retrained successfully!")
        st.rerun()

    if st.sidebar.button("Regenerate Synthetic Data", width="stretch"):
        with st.spinner("Generating dataset and retraining..."):
            generate_student_dataset(n_samples=1500, save_path=DATA_PATH)
            train_all_models(BASE_DIR)
            st.cache_resource.clear()
            st.cache_data.clear()
        st.sidebar.success("Dataset regenerated & models updated!")
        st.rerun()

    st.sidebar.divider()
    st.sidebar.markdown(
        "**Tech Stack**\n"
        "- Python, Pandas, NumPy\n"
        "- Scikit-learn, TensorFlow / Keras\n"
        "- Matplotlib, Seaborn, Plotly\n"
        "- Streamlit"
    )
    return selected_model


def render_eda_tab(df: pd.DataFrame) -> None:
    """Exploratory Data Analysis tab using Plotly, Seaborn, and Matplotlib."""
    st.subheader("Exploratory Data Analysis (EDA)")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Average Score", f"{df['final_score'].mean():.1f}")
    col2.metric("Median Score", f"{df['final_score'].median():.1f}")
    col3.metric("Avg Study Hours/Wk", f"{df['study_hours_per_week'].mean():.1f} hrs")
    col4.metric("Avg Attendance", f"{df['attendance_rate'].mean():.1f}%")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        fig_hist = px.histogram(
            df,
            x="final_score",
            color="pass_status",
            nbins=30,
            title="Distribution of Final Scores (Plotly)",
            color_discrete_map={"Pass": "#10b981", "Fail": "#ef4444"},
            marginal="box",
        )
        fig_hist.update_layout(height=400, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_hist, width="stretch")

    with chart_col2:
        fig_scatter = px.scatter(
            df,
            x="study_hours_per_week",
            y="final_score",
            color="grade",
            hover_data=["previous_score", "attendance_rate", "assignments_completed"],
            title="Study Hours vs Final Score by Grade (Plotly)",
            opacity=0.72,
        )
        fig_scatter.update_layout(height=400, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_scatter, width="stretch")

    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        st.markdown("**Feature Correlation Heatmap (Seaborn / Matplotlib)**")
        fig_corr, ax = plt.subplots(figsize=(7, 5))
        corr = df[NUMERIC_FEATURES + ["final_score"]].corr()
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_title("Numeric Feature Correlations")
        plt.tight_layout()
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    with chart_col4:
        st.markdown("**Score by Parental Education & Internet Access (Seaborn)**")
        fig_box, ax = plt.subplots(figsize=(7, 5))
        sns.boxplot(
            data=df,
            x="parental_education",
            y="final_score",
            hue="internet_access",
            palette="Set2",
            ax=ax,
        )
        ax.set_title("Impact of Parental Education & Internet Access")
        ax.set_xlabel("Parental Education")
        ax.set_ylabel("Final Score")
        plt.tight_layout()
        st.pyplot(fig_box)
        plt.close(fig_box)

    with st.expander("Preview Student Dataset (Top 50 rows)"):
        st.dataframe(df.head(50), width="stretch")


def render_model_comparison_tab(predictor: StudentPerformancePredictor) -> None:
    """Display Scikit-learn & Deep Learning evaluation metrics and diagnostics."""
    st.subheader("ML & Deep Learning Model Benchmarks")
    report = predictor.report
    if not report:
        st.warning("No training report found. Click 'Retrain All Models' in the sidebar.")
        return

    metrics = report.get("metrics", {})
    rows = []
    for name, vals in metrics.items():
        rows.append(
            {
                "Model": name,
                "Framework": vals["backend"],
                "MAE": vals["mae"],
                "RMSE": vals["rmse"],
                "R2 Score": vals["r2"],
                "Grade Accuracy (%)": vals["grade_accuracy"],
                "Pass/Fail Accuracy (%)": vals["pass_fail_accuracy"],
            }
        )
    metrics_df = pd.DataFrame(rows).sort_values(by="R2 Score", ascending=False)

    st.success(
        f"Best Model: **{report.get('best_model')}** | "
        f"Train Rows: **{report.get('train_rows')}** | Test Rows: **{report.get('test_rows')}**"
    )
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_r2 = px.bar(
            metrics_df,
            x="Model",
            y=["MAE", "RMSE"],
            barmode="group",
            title="Error Comparison (Lower is Better)",
        )
        fig_r2.update_layout(height=380)
        st.plotly_chart(fig_r2, width="stretch")

    with c2:
        feat_imp = pd.DataFrame(report.get("feature_importance", []))
        if not feat_imp.empty:
            fig_imp = px.bar(
                feat_imp.head(10).sort_values("importance", ascending=True),
                x="importance",
                y="feature",
                orientation="h",
                title="Top 10 Predictive Features (Gradient Boosting)",
                color="importance",
                color_continuous_scale="Tealgrn",
            )
            fig_imp.update_layout(height=380)
            st.plotly_chart(fig_imp, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        test_preds = report.get("test_predictions", {})
        actual = test_preds.get("actual", [])
        chosen = st.selectbox(
            "Inspect Actual vs Predicted on Test Set",
            options=[k for k in test_preds.keys() if k != "actual"],
        )
        if actual and chosen in test_preds:
            pred_vals = test_preds[chosen]
            fig_avp = px.scatter(
                x=actual,
                y=pred_vals,
                labels={"x": "Actual Score", "y": f"Predicted Score ({chosen})"},
                title=f"Actual vs Predicted — {chosen}",
                opacity=0.65,
            )
            fig_avp.add_shape(
                type="line",
                x0=0,
                y0=0,
                x1=100,
                y1=100,
                line=dict(color="red", dash="dash"),
            )
            fig_avp.update_layout(height=380)
            st.plotly_chart(fig_avp, width="stretch")

    with c4:
        nn_hist = report.get("nn_history", {})
        losses = nn_hist.get("loss", [])
        val_losses = nn_hist.get("val_loss", [])
        if losses:
            fig_loss = go.Figure()
            fig_loss.add_trace(
                go.Scatter(y=losses, mode="lines", name="Training Loss")
            )
            if val_losses:
                fig_loss.add_trace(
                    go.Scatter(y=val_losses, mode="lines", name="Validation Loss")
                )
            fig_loss.update_layout(
                title="Neural Network Training Curve",
                xaxis_title="Epoch / Iteration",
                yaxis_title="Loss (MSE)",
                height=380,
            )
            st.plotly_chart(fig_loss, width="stretch")


def _student_input_form() -> Dict[str, Any]:
    """Render student profile input widgets and return feature dict."""
    c1, c2, c3 = st.columns(3)
    with c1:
        previous_score = st.slider("Previous Exam Score (%)", 30.0, 100.0, 72.0, 0.5)
        study_hours = st.slider("Study Hours / Week", 1.0, 40.0, 16.0, 0.5)
        attendance = st.slider("Attendance Rate (%)", 45.0, 100.0, 84.0, 0.5)
        assignments = st.slider("Assignments Completed (%)", 20.0, 100.0, 80.0, 1.0)
    with c2:
        sleep_hours = st.slider("Average Sleep (hrs/night)", 4.0, 10.0, 7.2, 0.1)
        tutoring = st.slider("Tutoring Sessions / Month", 0, 8, 2, 1)
        practice_tests = st.slider("Practice Tests Taken", 0, 10, 4, 1)
    with c3:
        gender = st.selectbox("Gender", ["Female", "Male"])
        parental_edu = st.selectbox(
            "Parental Education",
            ["High School", "Associate", "Bachelor", "Master"],
            index=2,
        )
        internet_access = st.radio("Home Internet Access", ["Yes", "No"], horizontal=True)
        extracurricular = st.radio("Extracurricular Activities", ["Yes", "No"], horizontal=True)

    return {
        "gender": gender,
        "parental_education": parental_edu,
        "internet_access": internet_access,
        "extracurricular": extracurricular,
        "study_hours_per_week": float(study_hours),
        "attendance_rate": float(attendance),
        "previous_score": float(previous_score),
        "assignments_completed": float(assignments),
        "sleep_hours": float(sleep_hours),
        "tutoring_sessions": int(tutoring),
        "practice_tests_taken": int(practice_tests),
    }


def render_predictor_tab(
    predictor: StudentPerformancePredictor, selected_model: str
) -> None:
    """Single-student interactive prediction & What-If simulator."""
    st.subheader("Predict Individual Student Performance")
    student_record = _student_input_form()

    all_preds = predictor.predict_all_models(student_record)
    primary_score = all_preds[selected_model]
    summary = predictor.summarize_prediction(primary_score)
    tips = predictor.generate_recommendations(student_record, primary_score)

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Predicted Score ({selected_model})", f"{primary_score:.1f} / 100")
    m2.metric("Expected Grade", summary["grade"])
    m3.metric("Pass / Fail Status", summary["pass_status"])
    m4.metric("Academic Risk Level", summary["risk_level"])

    res_col1, res_col2 = st.columns([1.1, 1.4])
    with res_col1:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=primary_score,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Predicted Final Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#2563eb"},
                    "steps": [
                        {"range": [0, 50], "color": "#fee2e2"},
                        {"range": [50, 68], "color": "#fef3c7"},
                        {"range": [68, 100], "color": "#d1fae5"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 3},
                        "thickness": 0.75,
                        "value": 50,
                    },
                },
            )
        )
        fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(fig_gauge, width="stretch")

    with res_col2:
        st.markdown("**Consensus Across All Trained Models**")
        consensus_df = pd.DataFrame(
            [
                {
                    "Model": name,
                    "Predicted Score": val,
                    "Grade": score_to_grade(val),
                    "Risk": score_to_risk(val),
                }
                for name, val in all_preds.items()
            ]
        )
        st.dataframe(consensus_df, width="stretch", hide_index=True)

        st.markdown("**Personalized Recommendations**")
        for tip in tips:
            st.info(tip)

    st.divider()
    st.markdown("**What-If Analysis: Impact of Weekly Study Hours**")
    study_grid = np.linspace(2, 38, 19)
    sim_rows = [{**student_record, "study_hours_per_week": float(h)} for h in study_grid]
    sim_df = pd.DataFrame(sim_rows)
    sim_scores = predictor.predict_dataframe(sim_df, selected_model)
    fig_whatif = px.line(
        x=study_grid,
        y=sim_scores,
        markers=True,
        labels={"x": "Study Hours per Week", "y": "Predicted Final Score"},
        title=f"Projected Score Curve ({selected_model})",
    )
    fig_whatif.add_hline(y=50, line_dash="dash", line_color="red", annotation_text="Pass Line (50)")
    fig_whatif.update_layout(height=330)
    st.plotly_chart(fig_whatif, width="stretch")


def render_batch_tab(
    df: pd.DataFrame, predictor: StudentPerformancePredictor, selected_model: str
) -> None:
    """Batch prediction via CSV upload with downloadable results."""
    st.subheader("Batch Student Prediction (CSV Upload)")
    st.write(
        "Upload a CSV containing student records to predict final scores, grades, and risk levels."
    )

    sample_csv = df[ALL_FEATURES].head(15).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Sample Input CSV",
        data=sample_csv,
        file_name="sample_students.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload Student CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing_cols = [c for c in ALL_FEATURES if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
            return

        preds = predictor.predict_dataframe(batch_df, selected_model)
        result_df = batch_df.copy()
        result_df["predicted_final_score"] = preds
        result_df["predicted_grade"] = [score_to_grade(float(s)) for s in preds]
        result_df["pass_status"] = np.where(preds >= 50.0, "Pass", "Fail")
        result_df["risk_level"] = [score_to_risk(float(s)) for s in preds]

        st.success(f"Generated predictions for {len(result_df)} students using {selected_model}.")
        st.dataframe(result_df, width="stretch")

        out_csv = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions CSV",
            data=out_csv,
            file_name="student_predictions_output.csv",
            mime="text/csv",
        )


def main() -> None:
    """Main Streamlit application entry point."""
    df = get_dataset()
    predictor = get_predictor()
    selected_model = render_sidebar(df, predictor)

    st.title("🎓 Student Performance Prediction System")
    st.caption(
        "End-to-end academic analytics, machine learning & deep learning score prediction, "
        "early risk detection, and what-if simulation."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎯 Predict Student Score",
            "📊 Exploratory Data Analysis",
            "🤖 Model Comparison & Diagnostics",
            "📁 Batch CSV Prediction",
        ]
    )

    with tab1:
        render_predictor_tab(predictor, selected_model)
    with tab2:
        render_eda_tab(df)
    with tab3:
        render_model_comparison_tab(predictor)
    with tab4:
        render_batch_tab(df, predictor, selected_model)


if __name__ == "__main__":
    main()
