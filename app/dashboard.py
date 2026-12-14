import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.config import BASIN_SUBBASINS, GFED_LABELS, MODEL_PATH, THRESHOLD
from src.data import load_afghan_lakes
from src.predict import get_feature_importances, load_model, predict


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


@st.cache_data
def get_lakes_data():
    return load_afghan_lakes()


def build_spatial_map(lakes_df, lon, lat):
    bedrock = lakes_df[lakes_df["target"] == 0]
    hazard = lakes_df[lakes_df["target"] == 1]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=bedrock["longitude"],
        y=bedrock["latitude"],
        mode="markers",
        name="Bedrock (Low Hazard)",
        marker=dict(size=5, color="#0284c7", opacity=0.55),
    ))
    fig.add_trace(go.Scatter(
        x=hazard["longitude"],
        y=hazard["latitude"],
        mode="markers",
        name="Moraine / Ice (High Hazard)",
        marker=dict(size=6, color="#ea580c", opacity=0.7),
    ))
    fig.add_trace(go.Scatter(
        x=[lon],
        y=[lat],
        mode="markers",
        name="Selected Lake",
        marker=dict(size=14, color="#dc2626", symbol="star", line=dict(width=1.5, color="white")),
    ))
    fig.update_layout(
        title="Afghanistan Glacial Lakes Spatial Distribution (2010)",
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        height=440,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def main():
    st.set_page_config(page_title="GLOF Hazard Screening", layout="wide")
    st.title("Afghanistan Glacial Lake Outburst Flood (GLOF) Hazard Screening")

    if not MODEL_PATH.exists():
        st.error(f"Model file not found at `{MODEL_PATH}`. Run `python -m src.train` first.")
        return

    model = get_model()
    lakes_df = get_lakes_data()

    st.sidebar.header("Lake Parameters")
    preset = st.sidebar.selectbox(
        "Scenario Preset",
        ["Custom", "Low Hazard (Bedrock)", "High Hazard (Moraine/Ice)"],
    )

    presets = {
        "Custom": (36.00, 70.84, "Panj Amo", "Kokcha", 0.020, 4500, "1", 500),
        "Low Hazard (Bedrock)": (36.87, 71.37, "Panj Amo", "Kokcha", 0.046, 4607, "0", 421),
        "High Hazard (Moraine/Ice)": (35.76, 70.97, "Panj Amo", "Kokcha", 0.004, 4868, "2", 28),
    }[preset]

    basins = list(BASIN_SUBBASINS.keys())
    basin = st.sidebar.selectbox("Basin", basins, index=basins.index(presets[2]))
    sub_basins = BASIN_SUBBASINS[basin]
    default_sub = presets[3] if presets[3] in sub_basins else sub_basins[0]
    sub_basin = st.sidebar.selectbox("Sub-Basin", sub_basins, index=sub_basins.index(default_sub))

    gfed_keys = list(GFED_LABELS.keys())
    gfed = st.sidebar.selectbox(
        "Glacier Connectivity (GFed)",
        gfed_keys,
        index=gfed_keys.index(presets[6]),
        format_func=lambda k: GFED_LABELS[k],
    )

    latitude = st.sidebar.slider("Latitude", 34.50, 38.35, float(presets[0]), 0.01)
    longitude = st.sidebar.slider("Longitude", 67.60, 74.70, float(presets[1]), 0.01)
    area = st.sidebar.number_input("Lake Area (km²)", 0.001, 15.0, float(presets[4]), 0.005, format="%.3f")
    altitude = st.sidebar.slider("Altitude (m)", 2950, 5350, int(presets[5]), 10)
    gdist = st.sidebar.slider("Distance to Glacier (m)", 0, 42000, int(presets[7]), 25)

    input_df = pd.DataFrame([{
        "latitude": latitude,
        "longitude": longitude,
        "area": area,
        "altitude": altitude,
        "gdist": gdist,
        "basin": basin,
        "sub_basin": sub_basin,
        "gfed": gfed,
    }])

    proba, pred = predict(input_df, model=model)
    prob_val = float(proba[0])
    is_high_hazard = int(pred[0]) == 1

    left, right = st.columns([1, 1.5])

    with left:
        st.subheader("Hazard Screening Result")
        if is_high_hazard:
            st.error(f"HIGH HAZARD (Moraine / Ice-Dammed) — Probability: {prob_val:.1%}")
        else:
            st.success(f"LOW HAZARD (Bedrock-Dammed) — Probability: {prob_val:.1%}")

        st.progress(min(max(prob_val, 0.0), 1.0))
        st.caption(f"Classification threshold: {THRESHOLD:.2f} | Model: Tuned Random Forest")

        st.subheader("Entered Lake Features")
        st.dataframe(input_df.T.rename(columns={0: "Value"}).astype(str), width="stretch")

        imp_df = get_feature_importances(model, top_n=10)
        imp_fig = go.Figure(go.Bar(x=imp_df["importance"], y=imp_df["feature"], orientation="h", marker_color="#0284c7"))
        imp_fig.update_layout(title="Top 10 Feature Importances", height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(imp_fig, width="stretch")

    with right:
        st.subheader("Regional Context")
        map_fig = build_spatial_map(lakes_df, longitude, latitude)
        st.plotly_chart(map_fig, width="stretch")

        c1, c2, c3 = st.columns(3)
        c1.metric("Dataset Lakes", len(lakes_df))
        c2.metric("High Hazard (M/I)", int((lakes_df["target"] == 1).sum()))
        c3.metric("Low Hazard (B)", int((lakes_df["target"] == 0).sum()))


if __name__ == "__main__":
    main()
