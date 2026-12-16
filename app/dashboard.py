import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.config import BASIN_SUBBASINS, MODEL_PATH, THRESHOLD
from src.data import load_afghan_lakes
from src.predict import get_feature_importances, load_model, predict

st.set_page_config(
    page_title="Afghanistan GLOF hazard screening",
    page_icon=":material/landslide:",
    layout="wide",
)

PRESETS = {
    "Custom": {
        "latitude": 36.00,
        "longitude": 70.84,
        "basin": "Panj Amo",
        "sub_basin": "Kokcha",
        "area": 0.020,
        "altitude": 4500,
        "gfed": "1",
        "gdist": 500,
    },
    "Low risk": {
        "latitude": 36.87,
        "longitude": 71.37,
        "basin": "Panj Amo",
        "sub_basin": "Kokcha",
        "area": 0.046,
        "altitude": 4607,
        "gfed": "0",
        "gdist": 421,
    },
    "High risk": {
        "latitude": 35.76,
        "longitude": 70.97,
        "basin": "Panj Amo",
        "sub_basin": "Kokcha",
        "area": 0.004,
        "altitude": 4868,
        "gfed": "2",
        "gdist": 28,
    },
}

GFED_OPTIONS = {
    "0": "0: None",
    "1": "1: Indirect",
    "2": "2: Direct",
}


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


@st.cache_data(ttl="1h")
def get_lakes_data():
    return load_afghan_lakes()


def apply_preset():
    selected = st.session_state.preset
    for key, value in PRESETS[selected].items():
        st.session_state[key] = value


for key, value in PRESETS["Custom"].items():
    st.session_state.setdefault(key, value)


st.title("Afghanistan glacial lake hazard screening", icon=":material/landslide:", anchor=False)
st.caption("Random Forest classifier screening moraine/ice-dammed vs. bedrock glacial lakes using the 2010 Afghanistan inventory.")

if not MODEL_PATH.exists():
    st.error(
        f"Run `python -m src.train` to generate `{MODEL_PATH}`.",
        title="Model file not found",
        icon=":material/error:",
    )
    st.stop()

model = get_model()
lakes_df = get_lakes_data()

with st.sidebar:
    st.header("Lake parameters", icon=":material/tune:")
    st.segmented_control(
        "Scenario preset",
        list(PRESETS.keys()),
        default="Custom",
        required=True,
        key="preset",
        on_change=apply_preset,
    )

    basins = list(BASIN_SUBBASINS.keys())
    basin = st.segmented_control(
        "Basin",
        basins,
        required=True,
        key="basin",
    )
    if basin is None:
        basin = basins[0]

    sub_basins = BASIN_SUBBASINS[basin]
    if st.session_state.sub_basin not in sub_basins:
        st.session_state.sub_basin = sub_basins[0]
    sub_basin = st.selectbox("Sub-basin", sub_basins, key="sub_basin")

    gfed = st.segmented_control(
        "Glacier connectivity (GFed)",
        list(GFED_OPTIONS.keys()),
        required=True,
        key="gfed",
        format_func=lambda k: GFED_OPTIONS[k],
    )
    if gfed is None:
        gfed = "1"

    latitude = st.slider("Latitude", 34.50, 38.35, step=0.01, key="latitude")
    longitude = st.slider("Longitude", 67.60, 74.70, step=0.01, key="longitude")
    area = st.number_input("Lake area (km²)", min_value=0.001, max_value=15.0, step=0.005, format="%.3f", key="area")
    altitude = st.slider("Altitude (m)", 2950, 5350, step=10, key="altitude")
    gdist = st.slider("Distance to glacier (m)", 0, 42000, step=25, key="gdist")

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

total_lakes = len(lakes_df)
high_hazard_count = int((lakes_df["target"] == 1).sum())
bedrock_count = int((lakes_df["target"] == 0).sum())

with st.grid(4, gap="medium"):
    st.metric("Inventory lakes", f"{total_lakes:,}", border=True, height="stretch")
    st.metric("Moraine / ice-dammed", f"{high_hazard_count:,}", border=True, height="stretch")
    st.metric("Bedrock-dammed", f"{bedrock_count:,}", border=True, height="stretch")
    st.metric("5-fold CV ROC AUC", "0.918", border=True, height="stretch")

left, right = st.columns([1, 1.5])

with left:
    with st.container(border=True):
        st.subheader("Hazard screening result", icon=":material/analytics:")
        if is_high_hazard:
            st.error(
                f"Estimated moraine/ice probability: **{prob_val:.1%}** (threshold {THRESHOLD:.0%})",
                title="High hazard (moraine or ice-dammed)",
                icon=":material/warning:",
            )
        else:
            st.success(
                f"Estimated moraine/ice probability: **{prob_val:.1%}** (threshold {THRESHOLD:.0%})",
                title="Low hazard (bedrock-dammed)",
                icon=":material/check_circle:",
            )

        st.progress(min(max(prob_val, 0.0), 1.0), text=f"Hazard probability: {prob_val:.1%}")

    with st.container(border=True):
        st.subheader("Entered lake parameters", icon=":material/table_chart:")
        summary = {
            "Basin": f"{basin} / {sub_basin}",
            "Glacier connectivity": GFED_OPTIONS[gfed],
            "Coordinates": f"{latitude:.2f}° N, {longitude:.2f}° E",
            "Lake area": f"{area:.3f} km²",
            "Altitude": f"{altitude:,} m",
            "Distance to glacier": f"{gdist:,} m",
        }
        st.table(summary, border="horizontal", width="stretch", alt="Summary of entered glacial lake parameters")

with right:
    with st.container(border=True):
        st.subheader("Spatial distribution (2010 inventory)", icon=":material/location_on:")
        map_df = lakes_df[["longitude", "latitude", "sub_basin", "altitude", "area", "gdist", "target"]].copy()
        map_df["group"] = map_df["target"].map({0: "Bedrock (low)", 1: "Moraine / ice (high)"})
        map_df = map_df.drop(columns=["target"])
        selected_row = pd.DataFrame([{
            "longitude": longitude,
            "latitude": latitude,
            "sub_basin": sub_basin,
            "altitude": altitude,
            "area": area,
            "gdist": gdist,
            "group": "Selected lake",
        }])
        combined_map_df = pd.concat([map_df, selected_row], ignore_index=True)

        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "item"},
                "dataZoom": [{"type": "inside"}, {"type": "slider"}],
                "dataset": [
                    {"source": combined_map_df},
                    {"transform": {"type": "filter", "config": {"dimension": "group", "=": "Bedrock (low)"}}},
                    {"transform": {"type": "filter", "config": {"dimension": "group", "=": "Moraine / ice (high)"}}},
                    {"transform": {"type": "filter", "config": {"dimension": "group", "=": "Selected lake"}}},
                ],
                "xAxis": {"type": "value", "name": "Longitude", "scale": True},
                "yAxis": {"type": "value", "name": "Latitude", "scale": True},
                "series": [
                    {
                        "type": "scatter",
                        "name": "Bedrock (low)",
                        "datasetIndex": 1,
                        "symbolSize": 5,
                        "itemStyle": {"opacity": 0.55},
                        "encode": {
                            "x": "longitude",
                            "y": "latitude",
                            "tooltip": ["group", "sub_basin", "altitude", "area", "gdist"],
                        },
                    },
                    {
                        "type": "scatter",
                        "name": "Moraine / ice (high)",
                        "datasetIndex": 2,
                        "symbolSize": 6,
                        "itemStyle": {"opacity": 0.75},
                        "encode": {
                            "x": "longitude",
                            "y": "latitude",
                            "tooltip": ["group", "sub_basin", "altitude", "area", "gdist"],
                        },
                    },
                    {
                        "type": "scatter",
                        "name": "Selected lake",
                        "datasetIndex": 3,
                        "symbol": "diamond",
                        "symbolSize": 16,
                        "encode": {
                            "x": "longitude",
                            "y": "latitude",
                            "tooltip": ["group", "sub_basin", "altitude", "area", "gdist"],
                        },
                    },
                ],
            },
            height=380,
            key="spatial_map",
            alt="Spatial distribution of 1,843 Afghanistan glacial lakes showing moraine and ice-dammed lakes concentrated in northeastern basins, with the selected lake marked.",
        )

    with st.container(border=True):
        st.subheader("Top 10 feature importances", icon=":material/bar_chart:")
        imp_df = get_feature_importances(model, top_n=10)
        imp_df["importance"] = imp_df["importance"].round(4)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": imp_df},
                "grid": {"left": "28%", "right": "6%", "top": 12, "bottom": 28},
                "xAxis": {"type": "value", "name": "Importance"},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "importance", "y": "feature"},
                    }
                ],
            },
            height=60 + 24 * len(imp_df),
            key="feature_importances",
            alt="Top 10 Random Forest feature importances ranked by contribution to dam-type classification.",
        )
