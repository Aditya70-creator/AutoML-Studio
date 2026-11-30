import io
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_breast_cancer, load_diabetes
from src.engine.automl import run_automl_pipeline

st.set_page_config(
    page_title="AutoML Studio | No-Code Tabular ML Engine",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Enterprise Dark-Neon CSS ───
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #0f172a 0%, #090d16 55%, #05070e 100%);
        color: #f8fafc;
    }
    .studio-banner {
        background: linear-gradient(135deg, rgba(15,23,42,0.95) 0%, rgba(49,46,129,0.85) 100%);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-left: 5px solid #38bdf8;
        border-radius: 14px;
        padding: 22px 28px;
        margin-bottom: 22px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
    }
    .studio-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0;
        background: linear-gradient(90deg, #38bdf8, #34d399, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .studio-sub {
        color: #94a3b8;
        font-size: 0.92rem;
        margin-top: 6px;
    }
    .kpi-card {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-top: 3px solid #38bdf8;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
        margin-bottom: 12px;
    }
    .kpi-label {
        color: #94a3b8;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
    }
    .kpi-value {
        color: #f8fafc;
        font-size: 1.35rem;
        font-weight: 800;
        margin-top: 4px;
    }
    .neon-table {
        width: 100%;
        border-collapse: collapse;
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 12px;
        overflow: hidden;
        margin-top: 10px;
    }
    .neon-table th {
        background: rgba(30, 41, 59, 0.92);
        color: #38bdf8;
        text-align: left;
        padding: 12px 16px;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        border-bottom: 1px solid rgba(148, 163, 184, 0.2);
    }
    .neon-table td {
        padding: 12px 16px;
        color: #e2e8f0;
        font-size: 0.9rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.1);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Sidebar Configuration ───
with st.sidebar:
    st.markdown("### ⚡ AutoML Studio")
    st.caption("Automated Tabular ML & Leaderboard Engine")
    st.divider()
    data_source = st.radio(
        "📂 Select Dataset Source:",
        ["Sample: Breast Cancer (Classification)", "Sample: Diabetes Progression (Regression)", "Upload Custom CSV"],
    )
    task_override = st.selectbox("🎯 Task Type:", ["auto", "classification", "regression"])
    test_split = st.slider("🧪 Validation Split Ratio:", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
    st.divider()
    st.markdown("**🟢 Pipeline:** `ColumnTransformer + Sklearn`")
    st.caption("Built by Aditya Mitra • KIIT CSE")

# ─── Hero Banner ───
st.markdown(
    """
    <div class="studio-banner">
        <div class="studio-title">⚡ AutoML Studio — Automated Tabular ML & Model Leaderboard</div>
        <div class="studio-sub">
            Zero-Code Feature Preprocessing • Multi-Model Benchmarking • Feature Importance & Exportable Artifacts
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─── Load Dataset ───
df = None
if data_source == "Sample: Breast Cancer (Classification)":
    df = load_breast_cancer(as_frame=True).frame
elif data_source == "Sample: Diabetes Progression (Regression)":
    df = load_diabetes(as_frame=True).frame
else:
    uploaded = st.file_uploader("Upload a tabular CSV file:", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)

if df is None:
    st.info("Upload a CSV dataset from the sidebar or choose one of the built-in benchmark datasets to begin.")
    st.stop()

# ─── Dataset Summary & Target Selection ───
c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="kpi-card"><div class="kpi-label">Total Rows</div><div class="kpi-value">{df.shape[0]}</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="kpi-card" style="border-top-color:#818cf8;"><div class="kpi-label">Total Columns</div><div class="kpi-value">{df.shape[1]}</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="kpi-card" style="border-top-color:#f59e0b;"><div class="kpi-label">Missing Cells</div><div class="kpi-value">{int(df.isna().sum().sum())}</div></div>', unsafe_allow_html=True)
c4.markdown(f'<div class="kpi-card" style="border-top-color:#34d399;"><div class="kpi-label">Validation Split</div><div class="kpi-value">{int(test_split * 100)}%</div></div>', unsafe_allow_html=True)

target_col = st.selectbox("🎯 Choose Target Column to Predict:", options=df.columns.tolist(), index=len(df.columns) - 1)

if st.button("🚀 Run AutoML Training & Benchmark", use_container_width=True):
    with st.spinner("Preprocessing features and benchmarking candidate models..."):
        results = run_automl_pipeline(df=df, target_col=target_col, task_type=task_override, test_size=test_split)

    st.success(f"Training Complete! Winning Model: **{results['best_model']}** ({results['primary_metric']}: **{results['best_score']}**)")

    # ─── Top KPIs ───
    k1, k2, k3 = st.columns(3)
    k1.markdown(f'<div class="kpi-card" style="border-top-color:#34d399;"><div class="kpi-label">Winning Model</div><div class="kpi-value" style="font-size:1.1rem;">{results["best_model"]}</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-card"><div class="kpi-label">Best {results["primary_metric"]}</div><div class="kpi-value">{results["best_score"]}</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-card" style="border-top-color:#818cf8;"><div class="kpi-label">Inferred Task</div><div class="kpi-value">{results["task_type"].title()}</div></div>', unsafe_allow_html=True)

    # ─── Leaderboard Table (HTML, Zero PyArrow Dependency) ───
    st.markdown("#### 🏆 Model Benchmark Leaderboard")
    lb = results["leaderboard"]
    headers = list(lb[0].keys())
    header_html = "".join([f"<th>{h}</th>" for h in headers])
    rows_html = ""
    for idx, row in enumerate(lb):
        badge = "🥇 " if idx == 0 else ("🥈 " if idx == 1 else "🥉 ")
        cells = "".join(
            [f"<td><b>{badge}{row[h]}</b></td>" if h == "Model" else f"<td>{row[h]}</td>" for h in headers]
        )
        rows_html += f"<tr>{cells}</tr>"

    st.markdown(
        f"""
        <table class="neon-table">
            <thead><tr>{header_html}</tr></thead>
            <tbody>{rows_html}</tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )

    # ─── Feature Importance Chart ───
    if results["feature_importances"]:
        st.write("")
        st.markdown("#### 🔍 Top Feature Importances (Winning Model)")
        fi_df = pd.DataFrame(results["feature_importances"]).iloc[::-1]
        fig = go.Figure(
            go.Bar(
                x=fi_df["Importance"],
                y=fi_df["Feature"],
                orientation="h",
                marker=dict(color=fi_df["Importance"], colorscale="Tealgrn"),
            )
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.5)",
            font=dict(color="#f8fafc"),
            height=340,
            margin=dict(l=10, r=10, t=15, b=20),
            xaxis=dict(title="Relative Importance", gridcolor="rgba(148,163,184,0.12)"),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # ─── Download Trained Model Artifact ───
    buffer = io.BytesIO()
    joblib.dump(results["best_pipeline"], buffer)
    buffer.seek(0)
    st.download_button(
        label="📦 Download Trained Model Artifact (.joblib)",
        data=buffer,
        file_name="automl_best_pipeline.joblib",
        mime="application/octet-stream",
        use_container_width=True,
    )