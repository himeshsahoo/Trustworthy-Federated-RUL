import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results_v2"
PREDS_DIR = RESULTS_DIR / "preds"
SEEDS = [42, 101, 202, 303, 404]
OPERATORS = ["FD001", "FD002", "FD003", "FD004"]
METHODS = {
    "pFedAvg": "pfedavg",
    "FedAvg": "fedavg",
    "FedProx": "fedprox",
    "Local-Only": "local_only",
    "Centralized": "centralized",
}

st.set_page_config(
    page_title="Trustworthy Federated RUL",
    page_icon="T",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_raw_results() -> pd.DataFrame:
    path = RESULTS_DIR / "raw_results.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_operator_predictions(method: str, operator: str) -> pd.DataFrame:
    pred_rows = []
    for seed in SEEDS:
        prefix = "cnn_bilstm_attn__huber"
        if method == "fedprox":
            prefix += "__fedprox_mu0.01"
        else:
            prefix += f"__{method}"
        path = PREDS_DIR / f"{prefix}__point__regnorm__seed{seed}__{operator}.npz"
        if not path.exists():
            continue
        with np.load(path) as data:
            pred_rows.append(
                {
                    "y_true": data["y_true"],
                    "y_pred": data["y_pred"],
                    "lower": data["horizon_lower"],
                    "upper": data["horizon_upper"],
                }
            )

    if not pred_rows:
        return pd.DataFrame()

    n = min(len(row["y_true"]) for row in pred_rows)
    y_true = pred_rows[0]["y_true"][:n]
    y_pred = np.mean([row["y_pred"][:n] for row in pred_rows], axis=0)
    lower = np.mean([row["lower"][:n] for row in pred_rows], axis=0)
    upper = np.mean([row["upper"][:n] for row in pred_rows], axis=0)

    frame = pd.DataFrame(
        {
            "Engine": np.arange(1, n + 1),
            "True RUL": y_true,
            "Predicted RUL": y_pred,
            "Lower 90%": np.maximum(lower, 0),
            "Upper 90%": np.maximum(upper, y_pred),
        }
    )
    frame["Error"] = frame["Predicted RUL"] - frame["True RUL"]
    frame["Absolute Error"] = frame["Error"].abs()
    frame["Width"] = frame["Upper 90%"] - frame["Lower 90%"]
    frame["Zone"] = np.select(
        [frame["Predicted RUL"] < 30, frame["Predicted RUL"] < 80],
        ["Critical", "Mid-life"],
        default="Early-life",
    )
    return frame


raw = load_raw_results()

st.title("Trustworthy Federated RUL Demo")
st.caption(
    "Interactive demonstration of federated remaining useful life prediction "
    "and horizon-aware 90% conformal intervals."
)

with st.sidebar:
    st.header("Simulation controls")
    method_label = st.selectbox("Federated method", list(METHODS))
    operator = st.selectbox("C-MAPSS operator", OPERATORS)
    playback_speed = st.slider("Playback delay (seconds)", 0.05, 1.0, 0.25, 0.05)
    st.divider()
    st.markdown(
        """
        **Data source**

        Saved v2 predictions from five seeds in `results_v2/preds/`.
        This demo does not retrain models or share raw engine data.
        """
    )

method_key = METHODS[method_label]
predictions = load_operator_predictions(method_key, operator)

if predictions.empty:
    st.error("No saved predictions are available for this method and operator.")
    st.stop()

point_results = raw[
    (raw["model_type"] == "point")
    & (raw["uq_method"] == "horizon_conformal_local")
    & (raw["regime"] == method_key)
] if not raw.empty else pd.DataFrame()

tab_overview, tab_playback, tab_comparison, tab_uncertainty = st.tabs(
    ["Overview", "Engine Playback", "Method Comparison", "Uncertainty"]
)

with tab_overview:
    mean_rmse = predictions["Absolute Error"].mean()
    nasa_proxy = np.exp(
        np.clip(
            predictions["Error"].clip(lower=-500, upper=500) / 10,
            -500,
            500,
        )
    )
    covered = (
        (predictions["True RUL"] >= predictions["Lower 90%"])
        & (predictions["True RUL"] <= predictions["Upper 90%"])
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean absolute error", f"{mean_rmse:.2f} cycles")
    c2.metric("Interval coverage", f"{covered.mean() * 100:.1f}%")
    c3.metric("Mean interval width", f"{(predictions['Upper 90%'] - predictions['Lower 90%']).mean():.2f}")
    c4.metric("Test engines", f"{len(predictions)}")

    st.subheader("Test-engine RUL estimates")
    sorted_predictions = predictions.sort_values("True RUL", ascending=False).reset_index(drop=True)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sorted_predictions["Engine"],
            y=sorted_predictions["True RUL"],
            mode="markers",
            name="True RUL",
            marker={"size": 7, "color": "#1f2937"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sorted_predictions["Engine"],
            y=sorted_predictions["Predicted RUL"],
            mode="markers",
            name="Predicted RUL",
            marker={"size": 7, "color": "#2563eb"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([sorted_predictions["Engine"], sorted_predictions["Engine"][::-1]]),
            y=np.concatenate(
                [
                    sorted_predictions["Upper 90%"],
                    sorted_predictions["Lower 90%"][::-1],
                ]
            ),
            fill="toself",
            fillcolor="rgba(37, 99, 235, 0.12)",
            line={"color": "rgba(255,255,255,0)"},
            name="90% interval",
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        height=460,
        xaxis_title="Test engine (sorted by true RUL)",
        yaxis_title="Remaining useful life (cycles)",
        legend={"orientation": "h", "y": 1.02},
        margin={"l": 35, "r": 25, "t": 40, "b": 35},
    )
    st.plotly_chart(fig, width="stretch")

with tab_playback:
    st.subheader("Simulate test-engine screening")
    st.caption(
        "Playback sequences through real last-cycle test-engine predictions stored "
        "from the selected federated method."
    )

    display_order = st.radio(
        "Order",
        ["Closest to failure", "Longest remaining life"],
        horizontal=True,
    )
    ascending = display_order == "Closest to failure"
    playback = predictions.sort_values("True RUL", ascending=ascending).reset_index(drop=True)

    if "playback_index" not in st.session_state:
        st.session_state.playback_index = 0

    run_playback = st.button("Run playback", type="primary")
    selected_index = st.slider(
        "Engine position",
        0,
        len(playback) - 1,
        st.session_state.playback_index,
    )
    st.session_state.playback_index = selected_index

    if run_playback:
        for index in range(len(playback)):
            st.session_state.playback_index = index
            placeholder = st.empty()
            row = playback.iloc[index]
            with placeholder.container():
                a, b, c = st.columns(3)
                a.metric("Predicted RUL", f"{row['Predicted RUL']:.1f}")
                b.metric("90% interval", f"[{row['Lower 90%']:.1f}, {row['Upper 90%']:.1f}]")
                c.metric("Risk zone", row["Zone"])
                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=max(row["Predicted RUL"], 0),
                        number={"suffix": " cycles"},
                        gauge={
                            "axis": {"range": [0, 125]},
                            "bar": {"color": "#2563eb"},
                            "steps": [
                                {"range": [0, 30], "color": "#fecaca"},
                                {"range": [30, 80], "color": "#fde68a"},
                                {"range": [80, 125], "color": "#bbf7d0"},
                            ],
                            "threshold": {
                                "line": {"color": "#dc2626", "width": 3},
                                "thickness": 0.75,
                                "value": row["True RUL"],
                            },
                        },
                        title={"text": f"Engine {int(row['Engine'])}"},
                    )
                )
                gauge.update_layout(height=340, margin={"l": 20, "r": 20, "t": 50, "b": 20})
                st.plotly_chart(gauge, width="stretch")
            time.sleep(playback_speed)

    row = playback.iloc[st.session_state.playback_index]
    st.markdown(
        f"""
        **Current engine:** {int(row['Engine'])}<br>
        **True RUL:** {row['True RUL']:.1f} cycles<br>
        **Predicted RUL:** {row['Predicted RUL']:.1f} cycles<br>
        **Absolute error:** {row['Absolute Error']:.1f} cycles
        """
    )

with tab_comparison:
    st.subheader("Federated method comparison")
    if point_results.empty:
        st.info("Detailed raw-result aggregation is unavailable.")
    else:
        operator_comparison = (
            point_results.groupby("regime", as_index=False)
            .agg(
                mean_rmse=("rmse_uncapped", "mean"),
                mean_nasa=("nasa_uncapped", "mean"),
                mean_coverage=("picp90_capped", "mean"),
                communication=("comm_mb_total", "mean"),
            )
        )
        operator_comparison["Method"] = operator_comparison["regime"].map(
            {value: label for label, value in METHODS.items()}
        )

        c1, c2 = st.columns(2)
        fig_rmse = go.Figure(
            go.Bar(
                x=operator_comparison["Method"],
                y=operator_comparison["mean_rmse"],
                marker_color="#2563eb",
                text=operator_comparison["mean_rmse"].round(2),
                textposition="outside",
            )
        )
        fig_rmse.update_layout(
            title="Mean uncapped RMSE",
            yaxis_title="RMSE",
            height=380,
            margin={"l": 35, "r": 20, "t": 50, "b": 35},
        )
        c1.plotly_chart(fig_rmse, width="stretch")

        fig_comm = go.Figure(
            go.Bar(
                x=operator_comparison["Method"],
                y=operator_comparison["communication"],
                marker_color="#0f766e",
                text=operator_comparison["communication"].round(1),
                textposition="outside",
            )
        )
        fig_comm.update_layout(
            title="Communication",
            yaxis_title="MB",
            height=380,
            margin={"l": 35, "r": 20, "t": 50, "b": 35},
        )
        c2.plotly_chart(fig_comm, width="stretch")

    comparison_frame = raw[
        (raw["model_type"] == "point")
        & (raw["uq_method"] == "horizon_conformal_local")
    ] if not raw.empty else pd.DataFrame()
    if not comparison_frame.empty:
        st.dataframe(
            comparison_frame[
                [
                    "regime",
                    "operator",
                    "rmse_uncapped",
                    "rmse_capped",
                    "nasa_uncapped",
                    "nasa_capped",
                    "picp90_capped",
                    "mpiw",
                ]
            ].sort_values(["regime", "operator"]),
            width="stretch",
            hide_index=True,
        )

with tab_uncertainty:
    st.subheader("Horizon-aware prediction intervals")
    zone_summary = (
        predictions.groupby("Zone", as_index=False)
        .agg(
            Engines=("Engine", "count"),
            Mean_Prediction=("Predicted RUL", "mean"),
            Mean_Width=("Width", "mean"),
        )
    )
    zone_summary["Coverage"] = [
        predictions[predictions["Zone"] == zone]
        .assign(
            Covered=lambda frame: (
                (frame["True RUL"] >= frame["Lower 90%"])
                & (frame["True RUL"] <= frame["Upper 90%"])
            )
        )["Covered"]
        .mean()
        * 100
        for zone in zone_summary["Zone"]
    ]
    st.dataframe(zone_summary, width="stretch", hide_index=True)

    fig = go.Figure(
        go.Bar(
            x=zone_summary["Zone"],
            y=zone_summary["Coverage"],
            marker_color=["#dc2626", "#d97706", "#16a34a"],
            text=zone_summary["Coverage"].round(1).astype(str) + "%",
            textposition="outside",
        )
    )
    fig.add_hline(y=90, line_dash="dash", line_color="#334155", annotation_text="90% target")
    fig.update_layout(
        yaxis={"title": "Coverage (%)", "range": [0, 105]},
        height=400,
        margin={"l": 35, "r": 20, "t": 40, "b": 35},
    )
    st.plotly_chart(fig, width="stretch")
