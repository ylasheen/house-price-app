import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import HouseModel, read_csv

st.set_page_config(page_title="Ames Price Studio", page_icon="🏠", layout="wide")


@st.cache_resource(show_spinner="Training the models, this takes a few seconds...")
def load():
    return HouseModel(read_csv("data/train.csv"), read_csv("data/test.csv"))


m = load()
train = m.train
QUAL = ["Po", "Fa", "TA", "Gd", "Ex"]
QUAL_NAMES = dict(zip(QUAL, ["Poor", "Fair", "Typical", "Good", "Excellent"]))
# a "typical house": median for numbers, most common value for text
typical = train.drop(columns=["Id", "SalePrice"]).mode().iloc[0]
num = train.drop(columns=["Id", "SalePrice"]).select_dtypes("number").columns
typical[num] = train[num].median().round()

with st.sidebar:
    st.header("Describe the house")
    hood = st.selectbox("Neighborhood", sorted(train.Neighborhood.unique()), index=12)
    qual = st.slider("Overall quality", 1, 10, 6)
    cond = st.slider("Overall condition", 1, 10, 5)
    area = st.slider("Living area (sq ft)", 400, 4500, 1500, 50)
    bsmt = st.slider("Basement area (sq ft)", 0, 3000, 1000, 50)
    lot = st.number_input("Lot area (sq ft)", 1000, 100000, 9500, 500)
    year = st.slider("Year built", 1872, 2010, 1975)
    remod = st.slider("Year remodeled", 1950, 2010, max(1995, year))
    beds = st.slider("Bedrooms", 0, 8, 3)
    full = st.slider("Full bathrooms", 0, 4, 2)
    half = st.slider("Half bathrooms", 0, 2, 0)
    cars = st.slider("Garage (cars)", 0, 4, 2)
    kitchen = st.select_slider("Kitchen quality", QUAL, "TA", format_func=QUAL_NAMES.get)
    fire = st.slider("Fireplaces", 0, 3, 1)
    air = st.toggle("Central air", True)

house = typical.copy()
second = int(typical["2ndFlrSF"]) if area < 1200 else int(area * 0.3)
house.update(pd.Series({
    "Neighborhood": hood, "OverallQual": qual, "OverallCond": cond, "GrLivArea": area,
    "1stFlrSF": area - second, "2ndFlrSF": second, "TotalBsmtSF": bsmt, "BsmtUnfSF": bsmt,
    "BsmtFinSF1": 0, "BsmtFinSF2": 0, "LotArea": lot, "YearBuilt": year,
    "YearRemodAdd": max(remod, year), "GarageYrBlt": year, "BedroomAbvGr": beds,
    "FullBath": full, "HalfBath": half, "GarageCars": cars, "GarageArea": cars * 270,
    "KitchenQual": kitchen, "Fireplaces": fire, "CentralAir": "Y" if air else "N",
}))
row = house.to_frame().T.infer_objects()
pred = m.predict(row).iloc[0]
price = pred["Blend"]
low, high = price * np.exp(np.quantile(m.log_resid, [0.1, 0.9]))

st.title("Ames Price Studio")
st.caption("House price estimates from four tuned models trained on the Ames, Iowa dataset.")
tabs = st.tabs(["Estimate", "What if", "Compare", "Market", "Models", "Batch"])

with tabs[0]:
    a, b, c = st.columns(3)
    a.metric("Estimated price", f"${price:,.0f}")
    b.metric("Likely range (80%)", f"${low:,.0f} to ${high:,.0f}")
    c.metric("Higher than this share of sales", f"{(train.SalePrice < price).mean():.0%}")
    left, right = st.columns(2)
    fig = px.histogram(train, x="SalePrice", nbins=50, title="Where this house sits in the market")
    fig.add_vline(x=price, line_color="#f2a900", line_width=3)
    left.plotly_chart(fig)
    right.plotly_chart(px.bar(pred.drop("Blend"), title="Price by model").update_layout(showlegend=False))
    st.subheader("Most similar sold houses")
    dist = (((train.GrLivArea - area) / 500) ** 2 + (train.OverallQual - qual) ** 2
            + ((train.YearBuilt - year) / 20) ** 2 + 2 * (train.Neighborhood != hood))
    cols = ["Neighborhood", "GrLivArea", "OverallQual", "YearBuilt", "SalePrice"]
    st.dataframe(train.loc[dist.nsmallest(5).index, cols], hide_index=True)

with tabs[1]:
    options = {"Living area": ("GrLivArea", np.arange(600, 4001, 100)),
               "Overall quality": ("OverallQual", np.arange(1, 11)),
               "Year built": ("YearBuilt", np.arange(1900, 2011, 5)),
               "Garage size": ("GarageCars", np.arange(0, 5))}
    pick = st.selectbox("Change one feature, keep the rest", list(options))
    col, values = options[pick]
    grid = pd.concat([row] * len(values), ignore_index=True)
    grid[col] = values
    if col == "GrLivArea":
        grid["1stFlrSF"] = values - second
    if col == "GarageCars":
        grid["GarageArea"] = values * 270
    if col == "YearBuilt":
        grid["YearRemodAdd"] = np.maximum(values, remod)
        grid["GarageYrBlt"] = values
    fig = px.line(x=values, y=m.predict(grid)["Blend"], markers=True, labels={"x": pick, "y": "Price ($)"})
    st.plotly_chart(fig)

with tabs[2]:
    saved = st.session_state.setdefault("saved", [])
    name = st.text_input("Name this house", f"House {len(saved) + 1}")
    x, y = st.columns(2)
    if x.button("Save current house", type="primary"):
        saved.append({"Name": name, "Price": round(price), "Neighborhood": hood,
                      "Quality": qual, "Area": area, "Year": year})
    if y.button("Clear saved houses"):
        saved.clear()
    if saved:
        table = pd.DataFrame(saved)
        st.dataframe(table, hide_index=True)
        st.plotly_chart(px.bar(table, x="Name", y="Price"))
    else:
        st.info("Set up a house in the sidebar and save it, then change it and save another.")

with tabs[3]:
    hoods = st.multiselect("Neighborhoods (empty means all)", sorted(train.Neighborhood.unique()))
    data = train[train.Neighborhood.isin(hoods)] if hoods else train
    a, b, c = st.columns(3)
    a.metric("Houses", f"{len(data):,}")
    b.metric("Median price", f"${data.SalePrice.median():,.0f}")
    c.metric("Median price per sq ft", f"${(data.SalePrice / data.GrLivArea).median():,.0f}")
    med = data.groupby("Neighborhood").SalePrice.median().sort_values()
    st.plotly_chart(px.bar(med, title="Median price by neighborhood").update_layout(showlegend=False))
    numeric = train.select_dtypes("number").columns.drop(["Id", "SalePrice"])
    feat = st.selectbox("Plot price against", numeric, index=list(numeric).index("GrLivArea"))
    st.plotly_chart(px.scatter(data, x=feat, y="SalePrice", color="OverallQual", hover_data=["Neighborhood"]))
    top = train.select_dtypes("number").corr()["SalePrice"].abs().nlargest(10).index
    st.plotly_chart(px.imshow(train[top].corr(), text_auto=".2f", title="Correlation of top features", height=600))

with tabs[4]:
    st.caption("Scores on the 20% of houses held out from training.")
    st.dataframe(m.metrics.style.format({"R2": "{:.3f}", "MAE": "${:,.0f}", "RMSE": "${:,.0f}", "RMSLE": "{:.4f}"}))
    name = st.selectbox("Inspect a model", list(m.metrics.index))
    p = m.test_pred[name]
    left, right = st.columns(2)
    fig = px.scatter(x=m.actual, y=p, title="Actual vs predicted", labels={"x": "Actual", "y": "Predicted"})
    fig.add_trace(go.Scatter(x=[5e4, 6e5], y=[5e4, 6e5], mode="lines", name="Perfect"))
    left.plotly_chart(fig)
    right.plotly_chart(px.histogram(x=p - m.actual, title="Prediction errors", labels={"x": "Error ($)"}))
    st.plotly_chart(px.bar(m.importance(), orientation="h", height=600,
                           title="Strongest Lasso coefficients").update_layout(showlegend=False))

with tabs[5]:
    st.write("Upload a CSV with the same columns as `data/test.csv` to price many houses at once.")
    st.download_button("Download a sample file", read_csv("data/test.csv").head(20).to_csv(index=False, na_rep="NA"),
                       "sample.csv")
    up = st.file_uploader("Your CSV", type="csv")
    if up:
        try:
            df = read_csv(up)
            missing = set(m.base.columns) - set(df.columns)
            if missing:
                st.error(f"Add these missing columns: {', '.join(sorted(missing))}")
            else:
                result = pd.DataFrame({"Id": df.Id, "SalePrice": m.predict(df)["Blend"].round(0)})
                st.dataframe(result, hide_index=True)
                st.download_button("Download predictions", result.to_csv(index=False), "predictions.csv")
        except Exception as e:
            st.error(f"Could not read this file. Check it matches the sample. Details: {e}")
