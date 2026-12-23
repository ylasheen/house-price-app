
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import HouseModel, read_csv


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Ames | Real Estate Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. PREMIUM UI DESIGN
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080F1D;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background: #101B2D;
    border-right: 1px solid #24334A;
}

[data-testid="stSidebar"] h2 {
    color: #F8FAFC;
    font-weight: 800;
}

.hero {
    background: linear-gradient(120deg, #14243D, #172F4D, #153C50);
    padding: 32px;
    border-radius: 18px;
    border: 1px solid #294763;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 36px;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 5px;
}

.hero p {
    color: #A8BED3;
    font-size: 14px;
}

.eyebrow {
    color: #38BDF8;
    font-weight: 700;
    font-size: 12px;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 20px;
    margin-bottom: 12px;
}

.metric-card {
    background: linear-gradient(145deg, #15243A, #101B2D);
    border: 1px solid #263B56;
    border-radius: 15px;
    padding: 20px;
    min-height: 115px;
}

.metric-label {
    color: #9DB0C7;
    font-size: 12px;
    font-weight: 600;
}

.metric-value {
    color: #FFFFFF;
    font-size: 27px;
    font-weight: 800;
    margin-top: 10px;
}

.metric-sub {
    color: #38BDF8;
    font-size: 11px;
    margin-top: 5px;
}

div[data-testid="stMetric"] {
    background: #142239;
    border: 1px solid #2A3E59;
    padding: 16px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #A8BED3;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background: #101B2D;
    padding: 9px;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab"] {
    color: #AFC1D5;
    border-radius: 8px;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: #1E3A5F;
    color: #38BDF8 !important;
}

.stButton > button {
    background: linear-gradient(90deg, #0284C7, #2563EB);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 10px 18px;
}

.stButton > button:hover {
    border: 1px solid #38BDF8;
    color: white;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263B56;
    border-radius: 12px;
}

hr {
    border-color: #263B56;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD MACHINE LEARNING MODELS
# =====================================================

@st.cache_resource(show_spinner="Loading AI models...")
def load_models():
    return HouseModel(
        read_csv("data/train.csv"),
        read_csv("data/test.csv")
    )


m = load_models()

train = m.train

QUAL = ["Po", "Fa", "TA", "Gd", "Ex"]

QUAL_NAMES = {
    "Po": "Poor",
    "Fa": "Fair",
    "TA": "Typical",
    "Gd": "Good",
    "Ex": "Excellent"
}


# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def money(value):
    return f"${value:,.0f}"


def make_chart(fig, height=380):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#101B2D",
        plot_bgcolor="#101B2D",
        font=dict(color="#DCE7F3"),
        margin=dict(l=20, r=20, t=55, b=20),
        height=height,
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    fig.update_xaxes(gridcolor="#263B56")
    fig.update_yaxes(gridcolor="#263B56")
    st.plotly_chart(fig, use_container_width=True)


def metric_card(label, value, subtitle):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-sub">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def get_house_row():
    typical = train.drop(
        columns=["Id", "SalePrice"]
    ).mode().iloc[0]

    numeric = train.drop(
        columns=["Id", "SalePrice"]
    ).select_dtypes("number").columns

    typical[numeric] = train[numeric].median().round()

    second = int(typical["2ndFlrSF"]) if area < 1200 else int(area * 0.3)

    house = typical.copy()

    house.update(pd.Series({
        "Neighborhood": hood,
        "OverallQual": qual,
        "OverallCond": cond,
        "GrLivArea": area,
        "1stFlrSF": area - second,
        "2ndFlrSF": second,
        "TotalBsmtSF": bsmt,
        "BsmtUnfSF": bsmt,
        "BsmtFinSF1": 0,
        "BsmtFinSF2": 0,
        "LotArea": lot,
        "YearBuilt": year,
        "YearRemodAdd": max(remod, year),
        "GarageYrBlt": year,
        "BedroomAbvGr": beds,
        "FullBath": full,
        "HalfBath": half,
        "GarageCars": cars,
        "GarageArea": cars * 270,
        "KitchenQual": kitchen,
        "Fireplaces": fire,
        "CentralAir": "Y" if air else "N"
    }))

    return house.to_frame().T.infer_objects(), second


# =====================================================
# 5. SIDEBAR - PROPERTY INPUT
# =====================================================

with st.sidebar:

    st.markdown("## 🏠 Property Studio")
    st.caption("Configure your property")

    st.divider()

    st.markdown("### 📍 Location")

    hoods = sorted(train.Neighborhood.unique())

    hood = st.selectbox(
        "Neighborhood",
        hoods,
        index=min(12, len(hoods) - 1)
    )

    st.markdown("### 🏡 Property Quality")

    qual = st.slider("Overall Quality", 1, 10, 6)
    cond = st.slider("Overall Condition", 1, 10, 5)

    kitchen = st.select_slider(
        "Kitchen Quality",
        options=QUAL,
        value="TA",
        format_func=QUAL_NAMES.get
    )

    st.divider()

    st.markdown("### 📐 Property Size")

    area = st.slider("Living Area (sq ft)", 400, 4500, 1500, 50)
    bsmt = st.slider("Basement Area", 0, 3000, 1000, 50)
    lot = st.number_input("Lot Area", 1000, 100000, 9500, 500)

    st.divider()

    st.markdown("### 🛏️ Rooms & Facilities")

    beds = st.slider("Bedrooms", 0, 8, 3)
    full = st.slider("Full Bathrooms", 0, 4, 2)
    half = st.slider("Half Bathrooms", 0, 2, 0)
    cars = st.slider("Garage Capacity", 0, 4, 2)
    fire = st.slider("Fireplaces", 0, 3, 1)
    air = st.toggle("Central Air Conditioning", True)

    st.divider()

    st.markdown("### 📅 Construction")

    year = st.slider("Year Built", 1872, 2010, 1975)
    remod = st.slider(
        "Year Remodeled",
        1950,
        2010,
        max(1995, year)
    )

    st.divider()
    st.caption("Powered by Ames Machine Learning Engine")


# =====================================================
# 6. GENERATE PREDICTION
# =====================================================

row, second = get_house_row()

pred = m.predict(row).iloc[0]

price = float(pred["Blend"])

low, high = price * np.exp(
    np.quantile(m.log_resid, [0.1, 0.9])
)

percentile = (train.SalePrice < price).mean() * 100

# Session state
if "saved" not in st.session_state:
    st.session_state.saved = []


# =====================================================
# 7. HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">REAL ESTATE INTELLIGENCE PLATFORM</div>
    <h1>🏙️ Ames Price Studio</h1>
    <p>
        AI-powered property valuation, market intelligence
        and predictive real estate analytics.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 8. NAVIGATION
# =====================================================

tabs = st.tabs([
    "📊 Overview",
    "💰 Price Prediction",
    "🔬 What-If Analysis",
    "🌎 Market Intelligence",
    "🤖 AI Models",
    "🏘️ Portfolio",
    "📁 Batch Prediction"
])


# =====================================================
# TAB 1 - OVERVIEW
# =====================================================

with tabs[0]:

    st.markdown("### Executive Overview")
    st.caption("Your property valuation at a glance.")

    a, b, c, d = st.columns(4)

    with a:
        metric_card(
            "ESTIMATED VALUE",
            money(price),
            "AI predicted market value"
        )

    with b:
        metric_card(
            "LOWER ESTIMATE",
            money(low),
            "10th percentile"
        )

    with c:
        metric_card(
            "UPPER ESTIMATE",
            money(high),
            "90th percentile"
        )

    with d:
        metric_card(
            "MARKET POSITION",
            f"{percentile:.0f}%",
            "Sales priced below this estimate"
        )

    st.markdown("### 📈 Market Position")

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            train,
            x="SalePrice",
            nbins=50,
            title="Property Price Distribution",
            labels={"SalePrice": "Sale Price"}
        )

        fig.add_vline(
            x=price,
            line_color="#F59E0B",
            line_width=3,
            annotation_text="Your Property"
        )

        make_chart(fig)

    with right:

        model_prices = pred.drop("Blend")

        fig = px.bar(
            x=model_prices.index,
            y=model_prices.values,
            title="Prediction by AI Model",
            labels={"x": "Model", "y": "Predicted Price"}
        )

        make_chart(fig)

    st.markdown("### 🏡 Similar Properties")

    dist = (
        ((train.GrLivArea - area) / 500) ** 2
        + (train.OverallQual - qual) ** 2
        + ((train.YearBuilt - year) / 20) ** 2
        + 2 * (train.Neighborhood != hood)
    )

    cols = [
        "Neighborhood",
        "GrLivArea",
        "OverallQual",
        "YearBuilt",
        "SalePrice"
    ]

    similar = train.loc[
        dist.nsmallest(10).index,
        cols
    ].copy()

    st.dataframe(
        similar.style.format({
            "SalePrice": "${:,.0f}",
            "GrLivArea": "{:,.0f}"
        }),
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# TAB 2 - PRICE PREDICTION
# =====================================================

with tabs[1]:

    st.markdown("### 💰 Property Valuation")
    st.caption("Detailed AI-powered price estimation.")

    st.metric(
        "Predicted Property Value",
        money(price),
        help="Blend prediction from the trained models."
    )

    st.success(
        f"Estimated price range: {money(low)} – {money(high)}"
    )

    st.markdown("### Property Summary")

    summary = pd.DataFrame({
        "Feature": [
            "Neighborhood",
            "Living Area",
            "Basement",
            "Overall Quality",
            "Bedrooms",
            "Bathrooms",
            "Garage",
            "Year Built",
            "Kitchen Quality"
        ],
        "Value": [
            hood,
            f"{area:,} sq ft",
            f"{bsmt:,} sq ft",
            f"{qual}/10",
            beds,
            full + half,
            f"{cars} Cars",
            year,
            QUAL_NAMES[kitchen]
        ]
    })

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True
    )

    report = pd.DataFrame([{
        "Neighborhood": hood,
        "LivingArea": area,
        "BasementArea": bsmt,
        "Quality": qual,
        "Condition": cond,
        "Bedrooms": beds,
        "FullBath": full,
        "HalfBath": half,
        "GarageCars": cars,
        "YearBuilt": year,
        "EstimatedPrice": round(price),
        "LowerEstimate": round(low),
        "UpperEstimate": round(high)
    }])

    st.download_button(
        "⬇️ Download Property Report (CSV)",
        report.to_csv(index=False),
        "property_report.csv",
        "text/csv"
    )


# =====================================================
# TAB 3 - WHAT IF ANALYSIS
# =====================================================

with tabs[2]:

    st.markdown("### 🔬 What-If Simulator")
    st.caption(
        "Explore how changing property characteristics affects predictions."
    )

    options = {
        "Living Area": ("GrLivArea", np.arange(600, 4001, 100)),
        "Overall Quality": ("OverallQual", np.arange(1, 11)),
        "Year Built": ("YearBuilt", np.arange(1900, 2011, 5)),
        "Garage Capacity": ("GarageCars", np.arange(0, 5))
    }

    pick = st.selectbox(
        "Select a feature to simulate",
        list(options)
    )

    col, values = options[pick]

    grid = pd.concat(
        [row] * len(values),
        ignore_index=True
    )

    grid[col] = values

    if col == "GrLivArea":
        grid["1stFlrSF"] = values - second

    if col == "GarageCars":
        grid["GarageArea"] = values * 270

    if col == "YearBuilt":
        grid["YearRemodAdd"] = np.maximum(values, remod)
        grid["GarageYrBlt"] = values

    simulated = m.predict(grid)["Blend"]

    fig = px.line(
        x=values,
        y=simulated,
        markers=True,
        title=f"Impact of {pick} on Property Value",
        labels={
            "x": pick,
            "y": "Estimated Price ($)"
        }
    )

    fig.add_hline(
        y=price,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text="Current Estimate"
    )

    make_chart(fig, 450)

    st.info(
        "This simulation changes one feature at a time while keeping "
        "other property inputs fixed. It shows model sensitivity, "
        "not a guaranteed causal effect."
    )


# =====================================================
# TAB 4 - MARKET INTELLIGENCE
# =====================================================

with tabs[3]:

    st.markdown("### 🌎 Real Estate Market Intelligence")

    hoods_filter = st.multiselect(
        "Filter Neighborhoods",
        hoods
    )

    data = (
        train[train.Neighborhood.isin(hoods_filter)]
        if hoods_filter else train
    )

    a, b, c = st.columns(3)

    a.metric("Total Properties", f"{len(data):,}")

    b.metric(
        "Median House Price",
        money(data.SalePrice.median())
    )

    c.metric(
        "Median Price / Sq Ft",
        money((data.SalePrice / data.GrLivArea).median())
    )

    st.markdown("### Neighborhood Comparison")

    med = (
        data.groupby("Neighborhood")
        .SalePrice.median()
        .sort_values()
    )

    fig = px.bar(
        med,
        title="Median Price by Neighborhood",
        labels={
            "value": "Median Price ($)",
            "Neighborhood": "Neighborhood"
        }
    )

    make_chart(fig, 450)

    st.markdown("### Price Relationship Analysis")

    numeric = train.select_dtypes("number").columns.drop(
        ["Id", "SalePrice"]
    )

    feat = st.selectbox(
        "Choose a property feature",
        numeric,
        index=list(numeric).index("GrLivArea")
    )

    fig = px.scatter(
        data,
        x=feat,
        y="SalePrice",
        color="OverallQual",
        hover_data=["Neighborhood"],
        title=f"{feat} vs Sale Price"
    )

    make_chart(fig, 450)

    st.markdown("### Correlation Intelligence")

    top = (
        train.select_dtypes("number")
        .corr()["SalePrice"]
        .abs()
        .nlargest(10)
        .index
    )

    fig = px.imshow(
        train[top].corr(),
        text_auto=".2f",
        title="Correlation Between Top Numerical Features",
        height=600
    )

    make_chart(fig, 600)


# =====================================================
# TAB 5 - AI MODELS
# =====================================================

with tabs[4]:

    st.markdown("### 🤖 Machine Learning Performance")
    st.caption("Evaluation results on the held-out test dataset.")

    metrics = m.metrics.copy()

    st.dataframe(
        metrics.style.format({
            "R2": "{:.3f}",
            "MAE": "${:,.0f}",
            "RMSE": "${:,.0f}",
            "RMSLE": "{:.4f}"
        }),
        use_container_width=True
    )

    model_name = st.selectbox(
        "Inspect Model",
        list(m.metrics.index)
    )

    p = m.test_pred[model_name]

    left, right = st.columns(2)

    with left:

        fig = px.scatter(
            x=m.actual,
            y=p,
            title="Actual vs Predicted Prices",
            labels={
                "x": "Actual Price",
                "y": "Predicted Price"
            }
        )

        fig.add_trace(
            go.Scatter(
                x=[5e4, 6e5],
                y=[5e4, 6e5],
                mode="lines",
                name="Perfect Prediction",
                line=dict(dash="dash")
            )
        )

        make_chart(fig)

    with right:

        fig = px.histogram(
            x=p - m.actual,
            nbins=35,
            title="Prediction Error Distribution",
            labels={"x": "Error ($)"}
        )

        make_chart(fig)

    st.markdown("### Feature Importance")

    importance = m.importance()

    fig = px.bar(
        importance,
        orientation="h",
        title="Strongest Lasso Coefficients"
    )

    make_chart(fig, 550)

    st.info(
        "R² measures explained variance. MAE and RMSE measure "
        "prediction errors. RMSLE evaluates errors on a logarithmic scale."
    )


# =====================================================
# TAB 6 - PROPERTY PORTFOLIO
# =====================================================

with tabs[5]:

    st.markdown("### 🏘️ Property Portfolio")
    st.caption("Save, manage and compare your property valuations.")

    name = st.text_input(
        "Property Name",
        f"Property {len(st.session_state.saved) + 1}"
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "➕ Save Current Property",
            use_container_width=True
        ):

            st.session_state.saved.append({
                "Name": name,
                "Neighborhood": hood,
                "Price": round(price),
                "Area": area,
                "Quality": qual,
                "Year": year
            })

            st.success("Property saved successfully!")

    with col2:

        if st.button(
            "🗑️ Clear Portfolio",
            use_container_width=True
        ):

            st.session_state.saved.clear()
            st.rerun()

    if st.session_state.saved:

        portfolio = pd.DataFrame(
            st.session_state.saved
        )

        st.dataframe(
            portfolio,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            portfolio,
            x="Name",
            y="Price",
            color="Neighborhood",
            title="Portfolio Valuation Comparison"
        )

        make_chart(fig)

        st.download_button(
            "⬇️ Export Portfolio",
            portfolio.to_csv(index=False),
            "property_portfolio.csv",
            "text/csv"
        )

    else:

        st.info(
            "Your portfolio is empty. Save a property to start comparing."
        )


# =====================================================
# TAB 7 - BATCH PREDICTION
# =====================================================

with tabs[6]:

    st.markdown("### 📁 Batch Property Prediction")

    st.write(
        "Upload a CSV file containing the same input columns "
        "as the original test dataset."
    )

    sample = read_csv("data/test.csv").head(20)

    st.download_button(
        "⬇️ Download Sample CSV",
        sample.to_csv(index=False, na_rep="NA"),
        "sample_properties.csv",
        "text/csv"
    )

    uploaded = st.file_uploader(
        "Upload Your Property Dataset",
        type=["csv"]
    )

    if uploaded:

        try:

            df = read_csv(uploaded)

            missing = set(m.base.columns) - set(df.columns)

            if missing:

                st.error(
                    "Missing required columns: "
                    + ", ".join(sorted(missing))
                )

            else:

                predictions = m.predict(df)["Blend"]

                result = pd.DataFrame({
                    "Id": df["Id"] if "Id" in df.columns else np.arange(1, len(df) + 1),
                    "Predicted Sale Price": predictions.round(0)
                })

                st.success(
                    f"Successfully predicted {len(result):,} properties."
                )

                st.dataframe(
                    result,
                    use_container_width=True,
                    hide_index=True
                )

                st.metric(
                    "Average Predicted Price",
                    money(predictions.mean())
                )

                st.download_button(
                    "⬇️ Download All Predictions",
                    result.to_csv(index=False),
                    "predictions.csv",
                    "text/csv"
                )

        except Exception as e:

            st.error(
                f"Could not process this file. "
                f"Please check the CSV format. Details: {e}"
            )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<div style="text-align:center; padding:20px; color:#7890AA;">
    <b>AMES PRICE STUDIO</b><br>
    AI-Powered Real Estate Intelligence<br>
    <small>Machine Learning • Predictive Analytics • Data Visualization</small>
</div>
""", unsafe_allow_html=True)
