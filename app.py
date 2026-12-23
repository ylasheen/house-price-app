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
:root {
  --peach:#ffcc99;
  --lavender:#9494b8;
  --ink:#35354f;
  --muted:#777792;
  --paper:#fffaf5;
  --white:#ffffff;
  --line:#e8dfdc;
}
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp {
  background: radial-gradient(ellipse at 10% 0%, #fff0df 0%, #f8f5fb 43%, #f1f0f8 100%);
  color:var(--ink);
}
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#fff3e7 0%,#f1eff8 100%);
  border-right:1px solid #e5d9d4;
}
[data-testid="stSidebar"] > div { padding-top:1.2rem; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] strong { color:#45455f; }
.block-container { padding-top:1.35rem; padding-bottom:2rem; max-width:1600px; }
.hero {
  padding:27px 30px; border:1px solid #e8c7a8; border-radius:20px;
  background:linear-gradient(112deg,#ffcc99 0%,#f6d9c1 45%,#d9d8e9 100%);
  box-shadow:0 14px 36px rgba(100,83,100,.10); margin-bottom:18px;
}
.kicker { color:#6c6688; font-size:11px; font-weight:800; letter-spacing:2.2px; }
.hero h1 { font-size:32px; line-height:1.2; font-weight:800; margin:7px 0 5px; color:#393951; }
.hero p { color:#625f78; margin:0; font-size:13px; }
.section-head { font-size:17px; font-weight:800; color:#494963; margin:10px 0 12px; }
.panel {
  background:linear-gradient(145deg,#ffffff,#fff7ef);
  border:1px solid #eadfd9; border-radius:16px; padding:17px 18px;
  box-shadow:0 8px 24px rgba(91,78,105,.07);
}
.panel-label { color:#85839e; font-size:11px; font-weight:700; letter-spacing:1px; text-transform:uppercase; }
.panel-value { color:#45455f; font-size:25px; font-weight:800; margin-top:8px; line-height:1.2; }
.panel-note { color:#a16f48; font-size:11px; margin-top:5px; }
/* Opaque, high-contrast page navigation */
.stTabs [data-baseweb="tab-list"] {
  display:flex;
  flex-wrap:wrap;
  gap:8px !important;
  background:#9494b8 !important;
  padding:10px !important;
  border:1px solid #7f7fa7 !important;
  border-radius:16px !important;
  box-shadow:0 6px 18px rgba(67,62,96,.12) !important;
}
.stTabs [data-baseweb="tab"] {
  background:#fffaf5 !important;
  color:#45455f !important;
  border:1px solid #e5d9d1 !important;
  border-radius:11px !important;
  padding:11px 16px !important;
  font-weight:800 !important;
  opacity:1 !important;
  transition:background .18s ease, transform .18s ease, box-shadow .18s ease;
}
.stTabs [data-baseweb="tab"] p,
.stTabs [data-baseweb="tab"] span {
  color:inherit !important;
  font-weight:800 !important;
}
.stTabs [data-baseweb="tab"]:hover {
  background:#ffe3c8 !important;
  color:#393951 !important;
  transform:translateY(-1px);
}
.stTabs [data-baseweb="tab"][aria-selected="true"],
.stTabs [aria-selected="true"] {
  background:#ffcc99 !important;
  color:#393951 !important;
  border:1px solid #dca879 !important;
  box-shadow:0 3px 10px rgba(80,62,75,.16) !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
  background:transparent !important;
}
.stButton>button, .stDownloadButton>button {
  background:linear-gradient(100deg,#ffcc99,#e7b6a0); color:#51445a;
  border:1px solid #e7b993; border-radius:10px; font-weight:800; min-height:40px;
}
.stButton>button:hover, .stDownloadButton>button:hover { border-color:#9494b8; color:#393951; }
.stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] > div,
[data-baseweb="select"] > div { background:#ffffff !important; color:#45455f !important; border-color:#ded9e5 !important; }
[data-testid="stMetric"] { background:linear-gradient(145deg,#ffffff,#fff7ef); border:1px solid #e9dfdc; border-radius:14px; padding:14px 16px; box-shadow:0 5px 18px rgba(91,78,105,.05); }
[data-testid="stMetricLabel"] { color:#85839e; }
[data-testid="stMetricValue"] { color:#45455f; }
[data-testid="stDataFrame"] { border:1px solid #e5dfe7; border-radius:12px; overflow:hidden; }
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] { background:#9494b8; }
hr { border-color:#e5dfe7; }
.small-muted { color:#85839e; font-size:12px; }
.tag { display:inline-block; padding:5px 9px; border:1px solid #c7bfd5; border-radius:20px; color:#625d7d; background:#ffffff75; font-size:10px; font-weight:700; margin-right:5px; }
/* Tabs visibility fix */
.stTabs [role="tablist"] { display:flex !important; flex-wrap:wrap !important; height:auto !important; gap:8px !important; background:#9494b8 !important; padding:10px !important; border-radius:16px !important; }
.stTabs [role="tab"] { background:#fffaf5 !important; border:1px solid #e5d9d1 !important; border-radius:11px !important; padding:8px 16px !important; height:auto !important; opacity:1 !important; }
.stTabs [role="tab"] * { color:#393951 !important; font-weight:800 !important; }
.stTabs [role="tab"]:hover { background:#ffe3c8 !important; }
.stTabs [role="tab"][aria-selected="true"] { background:#ffcc99 !important; border-color:#b47d55 !important; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

# ----------------------------- MODEL LOADING -----------------------------
@st.cache_resource(show_spinner="Training and preparing the Ames valuation engine...")
def load_model():
    return HouseModel(read_csv(TRAIN_PATH), read_csv(TEST_PATH))

m = load_model()
train = m.train
hoods = sorted(train["Neighborhood"].dropna().unique().tolist())
QUAL = ["Po", "Fa", "TA", "Gd", "Ex"]
QUAL_NAMES = dict(zip(QUAL, ["Poor", "Fair", "Typical", "Good", "Excellent"]))

# ----------------------------- SIDEBAR INPUTS -----------------------------
with st.sidebar:
    st.markdown("## 🏙️ Property Studio")
    st.caption("LIVE PROPERTY VALUATION CONTROLS")
    st.divider()
    st.markdown("**01 / LOCATION**")
    hood = st.selectbox("Neighborhood", hoods, index=min(12, len(hoods)-1))
    st.markdown("**02 / PROPERTY PROFILE**")
    qual = st.slider("Overall quality", 1, 10, 6)
    cond = st.slider("Overall condition", 1, 10, 5)
    kitchen = st.select_slider("Kitchen quality", options=QUAL, value="TA", format_func=QUAL_NAMES.get)
    st.markdown("**03 / SIZE & LAYOUT**")
    area = st.slider("Living area (sq ft)", 400, 4500, 1500, 50)
    bsmt = st.slider("Basement area (sq ft)", 0, 3000, 1000, 50)
    lot = st.number_input("Lot area (sq ft)", 1000, 100000, 9500, 500)
    beds = st.slider("Bedrooms", 0, 8, 3)
    full = st.slider("Full bathrooms", 0, 4, 2)
    half = st.slider("Half bathrooms", 0, 2, 0)
    st.markdown("**04 / FEATURES**")
    cars = st.slider("Garage capacity", 0, 4, 2)
    fire = st.slider("Fireplaces", 0, 3, 1)
    air = st.toggle("Central air conditioning", True)
    st.markdown("**05 / PROPERTY AGE**")
    year = st.slider("Year built", 1872, 2010, 1975)
    remod = st.slider("Year remodeled", 1950, 2010, max(1995, year))
    st.divider()
    st.caption("AMES, IOWA · TRAINED ML ENSEMBLE")

# ----------------------------- BUILD RAW ROW -----------------------------
typical = train.drop(columns=["Id", "SalePrice"]).mode().iloc[0]
numeric_cols = train.drop(columns=["Id", "SalePrice"]).select_dtypes("number").columns
typical[numeric_cols] = train[numeric_cols].median().round()
second_floor = int(typical["2ndFlrSF"]) if area < 1200 else int(area * .30)
house = typical.copy()
house.update(pd.Series({
    "Neighborhood": hood, "OverallQual": qual, "OverallCond": cond,
    "GrLivArea": area, "1stFlrSF": max(0, area-second_floor), "2ndFlrSF": second_floor,
    "TotalBsmtSF": bsmt, "BsmtUnfSF": bsmt, "BsmtFinSF1": 0, "BsmtFinSF2": 0,
    "LotArea": lot, "YearBuilt": year, "YearRemodAdd": max(remod, year),
    "GarageYrBlt": year, "BedroomAbvGr": beds, "FullBath": full, "HalfBath": half,
    "GarageCars": cars, "GarageArea": cars*270, "KitchenQual": kitchen,
    "Fireplaces": fire, "CentralAir": "Y" if air else "N",
}))
row = house.to_frame().T.infer_objects()
pred = m.predict(row).iloc[0]
price = float(pred["Blend"])
low, high = price * np.exp(np.quantile(m.log_resid, [0.1, 0.9]))
percentile = float((train.SalePrice < price).mean() * 100)

if "portfolio" not in st.session_state:
    st.session_state.portfolio = []

# ----------------------------- HELPERS -----------------------------
def money(v):
    return f"${float(v):,.0f}"

def chart_theme(fig, height=330):
    fig.update_layout(
        template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.72)",
        font=dict(family="DM Sans", color="#555570", size=11),
        margin=dict(l=15, r=15, t=48, b=18), height=height,
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    fig.update_xaxes(gridcolor="#e9e3eb", zerolinecolor="#d8d1df")
    fig.update_yaxes(gridcolor="#e9e3eb", zerolinecolor="#d8d1df")
    return fig

def show_chart(fig, height=330):
    st.plotly_chart(chart_theme(fig, height), use_container_width=True, config={"displayModeBar": False})

def panel(label, value, note):
    st.markdown(f'<div class="panel"><div class="panel-label">{label}</div><div class="panel-value">{value}</div><div class="panel-note">{note}</div></div>', unsafe_allow_html=True)

# ----------------------------- HEADER -----------------------------
st.markdown(f"""
<div class="hero">
  <div class="kicker">REAL ESTATE · DATA INTELLIGENCE · AMES, IOWA</div>
  <h1>Property Intelligence Dashboard</h1>
  <p>AI-assisted home valuation, neighborhood insights and market analytics in one workspace.</p>
  <div style="margin-top:13px"><span class="tag">4 ML MODELS + BLEND</span><span class="tag">LIVE WHAT-IF SIMULATOR</span><span class="tag">MARKET DATASET</span></div>
</div>
""", unsafe_allow_html=True)

# KPI strip
k1, k2, k3, k4 = st.columns(4)
with k1: panel("ESTIMATED PROPERTY VALUE", money(price), "Ensemble model estimate")
with k2: panel("ESTIMATED VALUE RANGE", f"{money(low)} – {money(high)}", "80% historical residual interval")
with k3: panel("MARKET PERCENTILE", f"{percentile:.0f}th", "Compared with training sales")
with k4: panel("LIVING AREA", f"{area:,} <span style='font-size:13px'>sq ft</span>", f"{beds} bedrooms · {full + half} bathrooms")

st.markdown("<div style='height:13px'></div>", unsafe_allow_html=True)
tabs = st.tabs(["⌂ Overview", "▦ Neighborhood Map", "◎ Valuation Lab", "⌁ Market Intelligence", "✧ Model Center", "▦ Portfolio", "⇧ Batch Studio"])

# ----------------------------- OVERVIEW -----------------------------
with tabs[0]:
    left, right = st.columns([1.75, 1])
    with left:
        st.markdown('<div class="section-head">PRICE DISTRIBUTION / YOUR POSITION</div>', unsafe_allow_html=True)
        fig = px.histogram(train, x="SalePrice", nbins=48, color_discrete_sequence=["#9494b8"])
        fig.add_vline(x=price, line_color="#b47d55", line_width=3, annotation_text="YOUR ESTIMATE", annotation_font_color="#b47d55")
        show_chart(fig, 350)
    with right:
        st.markdown('<div class="section-head">MODEL CONSENSUS</div>', unsafe_allow_html=True)
        model_values = pred.drop("Blend")
        fig = px.bar(x=model_values.index, y=model_values.values, color=model_values.index,
                     color_discrete_sequence=["#9494b8", "#ffcc99", "#b7a8c9", "#d9a98b"],
                     labels={"x":"Model", "y":"Estimated price ($)"})
        fig.update_layout(showlegend=False)
        show_chart(fig, 350)
    st.markdown('<div class="section-head">NEIGHBORHOOD SNAPSHOT</div>', unsafe_allow_html=True)
    ndata = train[train.Neighborhood == hood]
    a,b,c,d = st.columns(4)
    a.metric("Recorded sales", f"{len(ndata):,}")
    b.metric("Median sale price", money(ndata.SalePrice.median()) if len(ndata) else "N/A")
    c.metric("Median living area", f"{ndata.GrLivArea.median():,.0f} sq ft" if len(ndata) else "N/A")
    d.metric("Median quality", f"{ndata.OverallQual.median():.1f}/10" if len(ndata) else "N/A")
    st.markdown('<div class="section-head">MOST SIMILAR SOLD PROPERTIES</div>', unsafe_allow_html=True)
    distance = (((train.GrLivArea-area)/500)**2 + (train.OverallQual-qual)**2 + ((train.YearBuilt-year)/20)**2 + 2*(train.Neighborhood != hood))
    similar = train.loc[distance.nsmallest(8).index, ["Neighborhood","GrLivArea","OverallQual","YearBuilt","SalePrice"]].copy()
    similar["SalePrice"] = similar.SalePrice.map(money)
    st.dataframe(similar, hide_index=True, use_container_width=True)

# ----------------------------- INTERACTIVE NEIGHBORHOOD MAP -----------------------------
with tabs[1]:
    st.markdown('<div class="section-head">AMES NEIGHBORHOOD EXPLORER</div>', unsafe_allow_html=True)
    st.caption("A clean, interactive neighborhood overview. Tile positions are illustrative, not geographic boundaries.")

    neighborhood_stats = (
        train.groupby("Neighborhood")
        .agg(Properties=("SalePrice", "size"), MedianPrice=("SalePrice", "median"),
             MedianArea=("GrLivArea", "median"), MedianQuality=("OverallQual", "median"))
        .reset_index()
        .sort_values("Neighborhood")
        .reset_index(drop=True)
    )

    # Responsive tile grid: smaller markers and consistent spacing avoid overlap.
    grid_cols = 4
    tile_gap = 1.8
    neighborhood_stats["grid_col"] = neighborhood_stats.index % grid_cols
    neighborhood_stats["grid_row"] = neighborhood_stats.index // grid_cols
    neighborhood_stats["map_x"] = neighborhood_stats["grid_col"] * tile_gap
    neighborhood_stats["map_y"] = -neighborhood_stats["grid_row"] * tile_gap
    selected_mask = neighborhood_stats["Neighborhood"].eq(hood)
    min_price = float(neighborhood_stats["MedianPrice"].min())
    max_price = float(neighborhood_stats["MedianPrice"].max())

    map_col, info_col = st.columns([1.8, 1], gap="large")
    with map_col:
        fig = go.Figure()
        others = neighborhood_stats.loc[~selected_mask]
        selected = neighborhood_stats.loc[selected_mask]

        def add_tiles(data, selected_tile=False):
            if data.empty:
                return
            marker = dict(
                symbol="square",
                size=58 if not selected_tile else 64,
                color="#b47d55" if selected_tile else data["MedianPrice"],
                line=dict(width=2.5 if selected_tile else 1.2,
                          color="#ffffff" if selected_tile else "#b9b4c8"),
                opacity=1,
            )
            if not selected_tile:
                marker.update({
                    "colorscale": [[0, "#9494b8"], [0.5, "#c5b5ca"], [1, "#ffcc99"]],
                    "cmin": min_price,
                    "cmax": max_price,
                    "showscale": True,
                    "colorbar": dict(title="Median price", tickprefix="$", thickness=10, len=0.72),
                })
            fig.add_trace(go.Scatter(
                x=data["map_x"], y=data["map_y"],
                mode="markers+text",
                text=data["Neighborhood"],
                textposition="middle center",
                textfont=dict(size=9, color="#51445a" if selected_tile else "#ffffff", family="DM Sans"),
                marker=marker,
                customdata=data[["Properties", "MedianPrice", "MedianArea", "MedianQuality"]].to_numpy(),
                hovertemplate=(
                    "<b>%{text}</b><br>Recorded sales: %{customdata[0]}"
                    "<br>Median price: $%{customdata[1]:,.0f}"
                    "<br>Median living area: %{customdata[2]:,.0f} sq ft"
                    "<br>Median quality: %{customdata[3]:.1f}/10<extra></extra>"
                ),
                showlegend=False,
            ))

        add_tiles(others)
        add_tiles(selected, selected_tile=True)

        row_count = int(np.ceil(len(neighborhood_stats) / grid_cols))
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#fffaf5",
            height=max(450, row_count * 105 + 90),
            margin=dict(l=18, r=55, t=18, b=18),
            hoverlabel=dict(bgcolor="#ffffff", font_color="#51445a"),
            xaxis=dict(visible=False, range=[-0.9, (grid_cols - 1) * tile_gap + 0.9], fixedrange=True),
            yaxis=dict(visible=False, range=[-(row_count - 1) * tile_gap - 0.9, 0.9], fixedrange=True,
                       scaleanchor="x", scaleratio=1),
        )
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False, "scrollZoom": False, "responsive": True},
        )

    with info_col:
        selected_stats = neighborhood_stats.loc[selected_mask].iloc[0]
        st.markdown("**SELECTED NEIGHBORHOOD**")
        panel(hood.upper(), money(selected_stats["MedianPrice"]), "Median recorded sale price")
        st.metric("Recorded properties", f"{int(selected_stats['Properties']):,}")
        st.metric("Median living area", f"{selected_stats['MedianArea']:,.0f} sq ft")
        st.metric("Median quality", f"{selected_stats['MedianQuality']:.1f} / 10")
        st.markdown("**EXPLORE A NEIGHBORHOOD**")
        map_hood = st.selectbox("Choose neighborhood", hoods, index=hoods.index(hood), key="map_neighborhood")
        if map_hood != hood:
            st.info("Change the Neighborhood selector in the sidebar to update the valuation and highlighted tile.")
        st.caption("Hover over a tile to see its market statistics. Cyan identifies the neighborhood selected in the sidebar.")

    st.info("This is a schematic data map, not a street map. The Ames dataset does not provide verified neighborhood coordinates or boundary geometry.")


# ----------------------------- VALUATION LAB -----------------------------
with tabs[2]:
    st.markdown('<div class="section-head">PROPERTY VALUATION CALCULATOR</div>', unsafe_allow_html=True)
    c1,c2 = st.columns([1.1,1])
    with c1:
        st.markdown("**Financing assumptions**")
        down_pct = st.slider("Down payment", 0, 80, 20, 5, format="%d%%")
        annual_rate = st.number_input("Annual interest rate (%)", min_value=0.0, max_value=30.0, value=6.5, step=.25)
        term_years = st.select_slider("Mortgage term", options=[10,15,20,25,30], value=30, format_func=lambda x:f"{x} years")
        principal = price * (1-down_pct/100)
        monthly_rate = annual_rate/100/12
        months = term_years*12
        if monthly_rate == 0:
            payment = principal/months
        else:
            payment = principal * monthly_rate * (1+monthly_rate)**months / ((1+monthly_rate)**months-1)
        st.markdown("**Estimated financing**")
        x,y = st.columns(2)
        x.metric("Down payment", money(price*down_pct/100))
        y.metric("Loan amount", money(principal))
        st.metric("Estimated monthly payment", f"${payment:,.2f}")
        st.caption("Illustrative principal-and-interest calculation only; excludes taxes, insurance, fees and lender-specific terms.")
    with c2:
        st.markdown("**Valuation breakdown**")
        fig = go.Figure(data=[go.Pie(labels=["Down payment","Financed amount"], values=[price*down_pct/100, principal], hole=.68,
                                     marker=dict(colors=["#9494b8","#ffcc99"]), textinfo="label+percent")])
        fig.update_layout(annotations=[dict(text=money(price), x=.5, y=.5, font_size=19, showarrow=False)], showlegend=True)
        show_chart(fig, 300)
    st.divider()
    st.markdown('<div class="section-head">WHAT-IF PROPERTY SIMULATOR</div>', unsafe_allow_html=True)
    choices = {"Living area":("GrLivArea",np.arange(600,4001,100)), "Overall quality":("OverallQual",np.arange(1,11)), "Year built":("YearBuilt",np.arange(1900,2011,5)), "Garage capacity":("GarageCars",np.arange(0,5))}
    chosen = st.selectbox("Choose one variable to change", list(choices))
    feature, values = choices[chosen]
    grid = pd.concat([row]*len(values), ignore_index=True)
    grid[feature] = values
    if feature == "GrLivArea": grid["1stFlrSF"] = np.maximum(0, values-second_floor)
    if feature == "GarageCars": grid["GarageArea"] = values*270
    if feature == "YearBuilt":
        grid["YearRemodAdd"] = np.maximum(values, remod)
        grid["GarageYrBlt"] = values
    simulated = m.predict(grid)["Blend"]
    fig = px.line(x=values, y=simulated, markers=True, labels={"x":chosen,"y":"Predicted price ($)"})
    fig.add_hline(y=price, line_dash="dot", line_color="#b47d55", annotation_text="Current estimate")
    show_chart(fig, 360)
    st.info("The simulator changes one input at a time while holding the other inputs constant. This is model sensitivity, not proof of a causal effect.")

# ----------------------------- MARKET INTELLIGENCE -----------------------------
with tabs[3]:
    st.markdown('<div class="section-head">AMES MARKET OVERVIEW</div>', unsafe_allow_html=True)
    selected = st.multiselect("Filter neighborhoods", hoods, default=[])
    market = train[train.Neighborhood.isin(selected)] if selected else train
    a,b,c,d = st.columns(4)
    a.metric("Properties", f"{len(market):,}")
    b.metric("Median sale price", money(market.SalePrice.median()))
    c.metric("Median price / sq ft", money((market.SalePrice/market.GrLivArea).median()))
    d.metric("Median living area", f"{market.GrLivArea.median():,.0f} sq ft")
    l,r = st.columns(2)
    with l:
        med = market.groupby("Neighborhood").SalePrice.median().sort_values()
        fig = px.bar(med, orientation="h", labels={"value":"Median price ($)","Neighborhood":"Neighborhood"})
        show_chart(fig, 470)
    with r:
        numeric = train.select_dtypes("number").columns.drop(["Id","SalePrice"])
        feature = st.selectbox("Compare sale price against", numeric, index=list(numeric).index("GrLivArea"))
        fig = px.scatter(market, x=feature, y="SalePrice", color="OverallQual", hover_data=["Neighborhood"], color_continuous_scale=[[0,"#9494b8"],[1,"#ffcc99"]])
        show_chart(fig, 470)
    st.markdown('<div class="section-head">FEATURE CORRELATION MATRIX</div>', unsafe_allow_html=True)
    top = train.select_dtypes("number").corr()["SalePrice"].abs().nlargest(12).index
    fig = px.imshow(train[top].corr(), text_auto=".2f", color_continuous_scale=[[0,"#9494b8"],[0.5,"#fffaf5"],[1,"#ffcc99"]], aspect="auto")
    show_chart(fig, 520)
    st.caption("The Ames dataset contains property attributes and sale prices. It does not include verified latitude/longitude, live listings, demographic or amenity data; those are intentionally not fabricated here.")

# ----------------------------- MODEL CENTER -----------------------------
with tabs[4]:
    st.markdown('<div class="section-head">MODEL PERFORMANCE / HELD-OUT TEST SET</div>', unsafe_allow_html=True)
    metrics = m.metrics.copy()
    st.dataframe(metrics.style.format({"R2":"{:.3f}","MAE":"${:,.0f}","RMSE":"${:,.0f}","RMSLE":"{:.4f}"}), use_container_width=True)
    model_name = st.selectbox("Inspect model diagnostics", list(m.metrics.index))
    actual = np.asarray(m.actual)
    predicted = np.asarray(m.test_pred[model_name])
    l,r = st.columns(2)
    with l:
        fig = px.scatter(x=actual, y=predicted, labels={"x":"Actual price ($)","y":"Predicted price ($)"})
        lo_axis = float(min(actual.min(), predicted.min())); hi_axis = float(max(actual.max(), predicted.max()))
        fig.add_trace(go.Scatter(x=[lo_axis,hi_axis], y=[lo_axis,hi_axis], mode="lines", name="Perfect fit", line=dict(color="#b47d55",dash="dash")))
        show_chart(fig, 360)
    with r:
        fig = px.histogram(x=predicted-actual, nbins=35, labels={"x":"Prediction error ($)"})
        show_chart(fig, 360)
    st.markdown('<div class="section-head">LASSO COEFFICIENT MAGNITUDE</div>', unsafe_allow_html=True)
    importance = m.importance().sort_values()
    fig = px.bar(x=importance.values, y=importance.index, orientation="h", labels={"x":"Coefficient","y":"Feature"}, color=importance.values, color_continuous_scale=[[0,"#9494b8"],[1,"#ffcc99"]])
    fig.update_layout(showlegend=False, coloraxis_showscale=False)
    show_chart(fig, 500)
    st.caption("These are Lasso model coefficients, not universal causal feature importance. Their signs and magnitudes depend on the encoded/scaled feature representation.")

# ----------------------------- PORTFOLIO -----------------------------
with tabs[5]:
    st.markdown('<div class="section-head">SAVED PROPERTY PORTFOLIO</div>', unsafe_allow_html=True)
    property_name = st.text_input("Property label", f"Property {len(st.session_state.portfolio)+1}")
    a,b = st.columns(2)
    with a:
        if st.button("＋ Save current valuation", use_container_width=True):
            st.session_state.portfolio.append({"Name":property_name.strip() or f"Property {len(st.session_state.portfolio)+1}","Neighborhood":hood,"Estimated price":round(price),"Living area":area,"Quality":qual,"Year built":year})
            st.success("Saved to this session's portfolio.")
    with b:
        if st.button("Clear portfolio", use_container_width=True):
            st.session_state.portfolio.clear()
            st.rerun()
    if st.session_state.portfolio:
        portfolio = pd.DataFrame(st.session_state.portfolio)
        st.dataframe(portfolio, hide_index=True, use_container_width=True)
        fig = px.bar(portfolio, x="Name", y="Estimated price", color="Neighborhood")
        show_chart(fig, 340)
        st.download_button("Download portfolio CSV", portfolio.to_csv(index=False), "ames_property_portfolio.csv", "text/csv")
    else:
        st.info("Save valuations from the current sidebar inputs to compare properties here. Portfolio entries remain available for this browser session.")

# ----------------------------- BATCH -----------------------------
with tabs[6]:
    st.markdown('<div class="section-head">BATCH VALUATION WORKSPACE</div>', unsafe_allow_html=True)
    st.write("Upload a CSV with the same feature columns as the Ames test dataset.")
    sample = read_csv(TEST_PATH).head(20)
    st.download_button("Download sample CSV", sample.to_csv(index=False, na_rep="NA"), "ames_sample.csv", "text/csv")
    uploaded = st.file_uploader("Upload property CSV", type=["csv"])
    if uploaded is not None:
        try:
            df = read_csv(uploaded)
            missing = set(m.base.columns)-set(df.columns)
            if missing:
                st.error("Missing required columns: " + ", ".join(sorted(missing)))
            else:
                estimates = m.predict(df)["Blend"]
                ids = df["Id"] if "Id" in df.columns else np.arange(1,len(df)+1)
                result = pd.DataFrame({"Id":ids,"Predicted Sale Price":estimates.round(0)})
                st.success(f"Completed estimates for {len(result):,} properties.")
                st.metric("Average predicted value", money(estimates.mean()))
                st.dataframe(result, hide_index=True, use_container_width=True)
                st.download_button("Download predictions", result.to_csv(index=False), "ames_predictions.csv", "text/csv")
        except Exception as exc:
            st.error(f"Could not process the file. Check that it matches the sample format. Details: {exc}")

st.divider()
st.markdown("<div style='text-align:center;color:#9292b2;font-size:11px;line-height:1.8'><b>AMES PROPERTY INTELLIGENCE</b><br>Machine Learning · Valuation Analytics · Market Insights<br>Built with Streamlit and Plotly</div>", unsafe_allow_html=True)
