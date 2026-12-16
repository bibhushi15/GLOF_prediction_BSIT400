import pandas as pd
import shapefile

from src.config import DATA_PATH


def load_afghan_lakes(shp_path=DATA_PATH):
    sf = shapefile.Reader(str(shp_path))
    fields = [f[0].lower() for f in sf.fields[1:]]
    df = pd.DataFrame(sf.records(), columns=fields)
    df["type"] = df["type"].str.strip()
    df["dam_type"] = df["type"].str[0]
    df_clean = df[df["dam_type"].isin(["B", "M", "I"])].copy()
    df_clean["target"] = df_clean["dam_type"].isin(["M", "I"]).astype(int)
    df_clean["gfed"] = df_clean["gfed"].astype(str)
    return df_clean.drop(columns=["id", "glims_id", "m_basin", "type", "dam_type"])
