"""Preprocessing and models, taken from House_Price_Prediction.ipynb."""
import numpy as np
import pandas as pd
from scipy.stats import skew
from lightgbm import LGBMRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR


def read_csv(src):
    return pd.read_csv(src, keep_default_na=False, na_values=["NA"])


def engineer(all_df):
    # (a) missing = the house does not have the feature  ->  category "None"
    none_cols = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu", "GarageType", "GarageFinish",
                 "GarageQual", "GarageCond", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
                 "BsmtFinType2", "MasVnrType"]
    for c in none_cols:
        all_df[c] = all_df[c].fillna("None")
    # (b) missing = no such area / count  ->  0
    zero_cols = ["GarageArea", "GarageCars", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
                 "BsmtFullBath", "BsmtHalfBath", "MasVnrArea"]
    for c in zero_cols:
        all_df[c] = all_df[c].fillna(0)
    # (c) garage year: use the year the house was built
    all_df["GarageYrBlt"] = all_df["GarageYrBlt"].fillna(all_df["YearBuilt"])
    
    # (d) LotFrontage: median of the same neighborhood
    all_df["LotFrontage"] = all_df.groupby("Neighborhood")["LotFrontage"].transform(lambda s: s.fillna(s.median()))
    
    # (e) documentation says NA = typical
    all_df["Functional"] = all_df["Functional"].fillna("Typ")
    
    # (f) a few truly unknown values -> most frequent value
    for c in ["Electrical", "MSZoning", "KitchenQual", "Exterior1st", "Exterior2nd", "SaleType", "Utilities"]:
        all_df[c] = all_df[c].fillna(all_df[c].mode()[0])
    # (g) safety net: anything still missing
    for c in all_df.columns[all_df.isna().any()]:
        if pd.api.types.is_numeric_dtype(all_df[c]):
            all_df[c] = all_df[c].fillna(all_df[c].median())
        else:
            all_df[c] = all_df[c].fillna(all_df[c].mode()[0])
    
    
    all_df["MSSubClass"] = all_df["MSSubClass"].astype(str)
    all_df["MoSold"] = all_df["MoSold"].astype(str)
    
    quality = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
    for c in ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC", "KitchenQual",
              "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]:
        all_df[c] = all_df[c].map(quality)
    
    ordinal_maps = {
        "BsmtExposure": {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
        "BsmtFinType1": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
        "BsmtFinType2": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
        "GarageFinish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},
        "LotShape":     {"IR3": 1, "IR2": 2, "IR1": 3, "Reg": 4},
        "LandSlope":    {"Sev": 1, "Mod": 2, "Gtl": 3},
        "PavedDrive":   {"N": 0, "P": 1, "Y": 2},
        "CentralAir":   {"N": 0, "Y": 1},
        "Street":       {"Grvl": 0, "Pave": 1},
        "Functional":   {"Sal": 1, "Sev": 2, "Maj2": 3, "Maj1": 4, "Mod": 5, "Min2": 6, "Min1": 7, "Typ": 8},
    }
    for c, m in ordinal_maps.items():
        all_df[c] = all_df[c].map(m)
    
    all_df = all_df.drop(columns=["Utilities"])   # almost the same value for every house -> no information
    
    all_df["TotalSF"]       = all_df["TotalBsmtSF"] + all_df["1stFlrSF"] + all_df["2ndFlrSF"]
    all_df["TotalBath"]     = (all_df["FullBath"] + 0.5 * all_df["HalfBath"]
                               + all_df["BsmtFullBath"] + 0.5 * all_df["BsmtHalfBath"])
    all_df["TotalPorchSF"]  = (all_df["OpenPorchSF"] + all_df["EnclosedPorch"] + all_df["3SsnPorch"]
                               + all_df["ScreenPorch"] + all_df["WoodDeckSF"])
    all_df["HouseAge"]      = (all_df["YrSold"] - all_df["YearBuilt"]).clip(lower=0)
    all_df["RemodAge"]      = (all_df["YrSold"] - all_df["YearRemodAdd"]).clip(lower=0)
    all_df["GarageAge"]     = (all_df["YrSold"] - all_df["GarageYrBlt"]).clip(lower=0)
    all_df["IsRemodeled"]   = (all_df["YearRemodAdd"] != all_df["YearBuilt"]).astype(int)
    all_df["IsNewHouse"]    = (all_df["YrSold"] == all_df["YearBuilt"]).astype(int)
    all_df["Has2ndFloor"]   = (all_df["2ndFlrSF"] > 0).astype(int)
    all_df["HasPool"]       = (all_df["PoolArea"] > 0).astype(int)
    all_df["HasGarage"]     = (all_df["GarageArea"] > 0).astype(int)
    all_df["HasBasement"]   = (all_df["TotalBsmtSF"] > 0).astype(int)
    all_df["HasFireplace"]  = (all_df["Fireplaces"] > 0).astype(int)
    all_df["OverallScore"]  = all_df["OverallQual"] * all_df["OverallCond"]
    all_df["QualityxArea"]  = all_df["OverallQual"] * all_df["GrLivArea"]
    
    all_df = all_df.drop(columns=["GarageYrBlt"])   # replaced by GarageAge (also removes a typo year 2207 in test)
    
    return all_df


class HouseModel:
    def __init__(self, train, test):
        train = train[~((train.GrLivArea > 4000) & (train.SalePrice < 300000))].reset_index(drop=True)
        self.train, self.n = train, len(train)
        self.base = pd.concat([train.drop(columns="SalePrice"), test], ignore_index=True)
        df = engineer(self.base.drop(columns="Id"))
        cont = [c for c in df.select_dtypes("number") if df[c].nunique() > 15]
        self.skewed = [c for c in cont if abs(skew(df[c])) > 0.75]
        enc = self._encode(df)
        share = enc.iloc[:self.n].apply(lambda s: s.value_counts(normalize=True).iloc[0])
        self.columns = enc.columns[share <= 0.995]
        X = enc.iloc[:self.n][self.columns]
        y = np.log1p(train.SalePrice)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
        self.models = {
            "SVR": make_pipeline(RobustScaler(), SVR(C=7.30954, epsilon=0.03412, gamma=0.00167)),
            "Lasso": make_pipeline(RobustScaler(), Lasso(alpha=0.00043, max_iter=20000)),
            "Ridge": make_pipeline(RobustScaler(), Ridge(alpha=17.78279)),
            "LightGBM": LGBMRegressor(n_estimators=700, learning_rate=0.03, num_leaves=6, subsample=0.8,
                                      subsample_freq=1, colsample_bytree=0.3, min_child_samples=10,
                                      random_state=42, verbose=-1),
        }
        preds = {k: m.fit(Xtr, ytr).predict(Xte) for k, m in self.models.items()}
        preds["Blend"] = np.mean(list(preds.values()), axis=0)
        self.actual = np.expm1(yte)
        self.test_pred = {k: np.expm1(v) for k, v in preds.items()}
        self.metrics = pd.DataFrame({k: {
            "R2": r2_score(self.actual, p),
            "MAE": mean_absolute_error(self.actual, p),
            "RMSE": np.sqrt(mean_squared_error(self.actual, p)),
            "RMSLE": np.sqrt(mean_squared_error(yte, preds[k])),
        } for k, p in self.test_pred.items()}).T.sort_values("RMSLE")
        self.log_resid = np.asarray(yte - preds["Blend"])

    def _encode(self, df):
        df = df.copy()
        df[self.skewed] = np.log1p(df[self.skewed].clip(lower=0))
        cats = df.select_dtypes(exclude="number").columns.tolist()
        return pd.get_dummies(df, columns=cats, drop_first=True, dtype=int)

    def predict(self, rows):
        """Price every row of a raw dataframe. Returns one column per model."""
        full = pd.concat([self.base, rows.reindex(columns=self.base.columns)], ignore_index=True)
        enc = self._encode(engineer(full.drop(columns="Id")))
        X = enc.iloc[len(self.base):].reindex(columns=self.columns, fill_value=0)
        out = pd.DataFrame({k: np.expm1(m.predict(X)) for k, m in self.models.items()})
        out["Blend"] = np.expm1(np.log1p(out).mean(axis=1))
        return out

    def importance(self):
        coef = pd.Series(self.models["Lasso"][-1].coef_, index=self.columns)
        return coef[coef.abs().sort_values(ascending=False).index[:20]][::-1]
