from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import HouseModel, read_csv

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TRAIN_PATH = DATA / "train.csv"
TEST_PATH = DATA / "test.csv"

st.set_page_config(
    page_title="Ames | Real Estate Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- DESIGN SYSTEM -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root { --bg:#080817; --panel:#17172f; --panel2:#20203d; --line:#343456; --muted:#a7a7c2; --cyan:#75e8f4; --blue:#55a9ff; --purple:#9a72ff; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 55% -20%, #29234d 0%, #111127 42%, #080817 78%); color:#f5f4ff; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#17172f,#111126); border-right:1px solid #30304d; }
[data-testid="stSidebar"] > div { padding-top:1.2rem; }
.block-container { padding-top:1.35rem; padding-bottom:2rem; max-width:1600px; }
.hero { padding:25px 29px; border:1px solid #45436d; border-radius:19px; background:linear-gradient(112deg,rgba(48,39,85,.96),rgba(24,39,70,.96) 58%,rgba(20,68,86,.88)); box-shadow:0 15px 45px #0005; margin-bottom:18px; }
.kicker { color:#8cecf4; font-size:11px; font-weight:800; letter-spacing:2.2px; }
.hero h1 { font-size:32px; line-height:1.2; font-weight:800; margin:7px 0 5px; color:#fff; }
.hero p { color:#c2c2dc; margin:0; font-size:13px; }
.section-head { font-size:17px; font-weight:800; color:#f6f4ff; margin:10px 0 12px; }
.panel { background:linear-gradient(145deg,rgba(34,34,63,.96),rgba(22,28,52,.96)); border:1px solid #3a3a60; border-radius:15px; padding:17px 18px; box-shadow:0 8px 25px #0002; }
.panel-label { color:#aaaac5; font-size:11px; font-weight:700; letter-spacing:1px; text-transform:uppercase; }
