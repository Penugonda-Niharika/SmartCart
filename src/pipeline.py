"""SmartCart Prism - customer segmentation pipeline.

Reproduces the notebook workflow (feature engineering -> outlier removal ->
one-hot encoding -> scaling -> PCA -> clustering) as reusable, testable code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REFERENCE_YEAR = 2026
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "smartcart_customers.csv"

SPEND_COLS = [
    "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds",
]
DROP_COLS = ["ID", "Year_Birth", "Marital_Status", "Kidhome", "Teenhome", "Dt_Customer"]
CAT_COLS = ["Education", "Living_With"]

EDUCATION_MAP = {
    "Basic": "Undergraduate", "2n Cycle": "Undergraduate",
    "Graduation": "Graduate", "Master": "Postgraduate", "PhD": "Postgraduate",
}
LIVING_MAP = {
    "Married": "Partner", "Together": "Partner",
    "Single": "Alone", "Divorced": "Alone", "Widow": "Alone",
    "Absurd": "Alone", "YOLO": "Alone",
}


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or DATA_PATH)


def engineer_features(df: pd.DataFrame, income_fill: float | None = None) -> pd.DataFrame:
    """Raw customers -> modelling table (before outlier removal / encoding)."""
    df = df.copy()
    if income_fill is None:
        income_fill = df["Income"].median()
    df["Income"] = df["Income"].fillna(income_fill)
    df["Age"] = REFERENCE_YEAR - df["Year_Birth"]
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
    df["Customer_Tenure_Days"] = (df["Dt_Customer"].max() - df["Dt_Customer"]).dt.days
    df["Total_Spending"] = df[SPEND_COLS].sum(axis=1)
    df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
    df["Education"] = df["Education"].replace(EDUCATION_MAP)
    df["Living_With"] = df["Marital_Status"].replace(LIVING_MAP)
    return df.drop(columns=DROP_COLS + SPEND_COLS)


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["Age"] < 90) & (df["Income"] < 600_000)]


@dataclass
class SegmentationModel:
    """Fits the full pipeline and can assign new customers to a segment."""

    algorithm: str = "Agglomerative"  # or "KMeans"
    n_clusters: int = 4
    n_components: int = 3
    random_state: int = 42
    # fitted state
    ohe: OneHotEncoder = field(init=False, repr=False)
    scaler: StandardScaler = field(init=False, repr=False)
    pca: PCA = field(init=False, repr=False)
    feature_names: list = field(init=False, repr=False)
    centroids_: np.ndarray = field(init=False, repr=False)
    income_fill_: float = field(init=False)
    clean_: pd.DataFrame = field(init=False, repr=False)  # engineered + Cluster
    X_pca_: np.ndarray = field(init=False, repr=False)
    labels_: np.ndarray = field(init=False, repr=False)

    def _encode(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        if fit:
            self.ohe = OneHotEncoder(handle_unknown="ignore")
            arr = self.ohe.fit_transform(df[CAT_COLS])
        else:
            arr = self.ohe.transform(df[CAT_COLS])
        enc = pd.DataFrame(
            arr.toarray(), columns=self.ohe.get_feature_names_out(CAT_COLS), index=df.index
        )
        return pd.concat([df.drop(columns=CAT_COLS), enc], axis=1)

    def fit(self, raw: pd.DataFrame) -> "SegmentationModel":
        self.income_fill_ = float(raw["Income"].median())
        clean = remove_outliers(engineer_features(raw, self.income_fill_))
        X = self._encode(clean, fit=True)
        self.feature_names = list(X.columns)
        self.scaler = StandardScaler()
        Xs = self.scaler.fit_transform(X)
        self.pca = PCA(n_components=self.n_components, random_state=self.random_state)
        self.X_pca_ = self.pca.fit_transform(Xs)
        if self.algorithm == "KMeans":
            model = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
        else:
            model = AgglomerativeClustering(n_clusters=self.n_clusters, linkage="ward")
        self.labels_ = model.fit_predict(self.X_pca_)
        self.centroids_ = np.vstack(
            [self.X_pca_[self.labels_ == k].mean(axis=0) for k in range(self.n_clusters)]
        )
        self.clean_ = clean.assign(Cluster=self.labels_)
        return self

    def predict(self, customer: pd.DataFrame) -> np.ndarray:
        """customer: engineered columns (Age, Income, ..., Education, Living_With)."""
        X = self._encode(customer, fit=False).reindex(columns=self.feature_names, fill_value=0)
        Z = self.pca.transform(self.scaler.transform(X))
        d = ((Z[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)

    def silhouette(self) -> float:
        return float(silhouette_score(self.X_pca_, self.labels_))


def k_diagnostics(X_pca: np.ndarray, k_max: int = 10, seed: int = 42):
    """WCSS (elbow) and silhouette scores for k = 2..k_max."""
    ks = list(range(2, k_max + 1))
    wcss, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X_pca)
        wcss.append(km.inertia_)
        sil.append(silhouette_score(X_pca, km.labels_))
    return ks, wcss, sil


def segment_profile(clean_with_cluster: pd.DataFrame) -> pd.DataFrame:
    cols = ["Income", "Total_Spending", "Age", "Total_Children", "Recency",
            "Customer_Tenure_Days", "NumDealsPurchases", "NumWebPurchases",
            "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth", "Response"]
    g = clean_with_cluster.groupby("Cluster")
    prof = g[cols].mean()
    prof.insert(0, "Customers", g.size())
    return prof


def name_segments(clean_with_cluster: pd.DataFrame) -> dict:
    """Human-readable names, derived from each segment's spending tier and household type."""
    g = clean_with_cluster.groupby("Cluster")
    spend = g["Total_Spending"].mean()
    mid = spend.median()
    partnered = g["Living_With"].agg(lambda s: (s == "Partner").mean())
    names = {}
    for k in spend.index:
        tier = "Premium" if spend[k] >= mid else "Budget"
        home = "Partnered" if partnered[k] >= 0.5 else "Solo"
        names[int(k)] = f"{tier} · {home}"
    return names
