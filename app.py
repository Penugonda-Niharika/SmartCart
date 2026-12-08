"""SmartCart Prism - Customer Intelligence Engine (Streamlit app)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from pipeline import (  # noqa: E402
    SPEND_COLS, SegmentationModel, k_diagnostics, load_data, name_segments, segment_profile,
)

st.set_page_config(page_title="SmartCart Prism", page_icon="🛒", layout="wide")


# ---------------------------------------------------------------- cached work
@st.cache_data(show_spinner=False)
def get_raw() -> pd.DataFrame:
    return load_data()


@st.cache_resource(show_spinner="Fitting segmentation model...")
def get_model(algorithm: str, k: int) -> SegmentationModel:
    return SegmentationModel(algorithm=algorithm, n_clusters=k).fit(get_raw())


@st.cache_data(show_spinner="Scoring k = 2..10 ...")
def get_k_diag(algorithm: str):
    return k_diagnostics(get_model(algorithm, 4).X_pca_)


def label_map(model: SegmentationModel) -> dict:
    base = name_segments(model.clean_)
    return {k: f"C{k} · {v}" for k, v in base.items()}


# -------------------------------------------------------------------- sidebar
st.sidebar.title("🛒 SmartCart Prism")
st.sidebar.caption("Customer Intelligence Engine")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Data Explorer", "Segmentation Lab", "Segment Profiles", "Customer Predictor"],
)
st.sidebar.divider()
algorithm = st.sidebar.selectbox("Clustering algorithm", ["Agglomerative", "KMeans"])
k = st.sidebar.slider("Number of segments (k)", 2, 8, 4)
st.sidebar.caption("Defaults (Agglomerative, k=4) match the original notebook.")

raw = get_raw()
model = get_model(algorithm, k)
names = label_map(model)
clean = model.clean_.assign(Segment=lambda d: d["Cluster"].map(names))

# ------------------------------------------------------------------- overview
if page == "Overview":
    st.title("SmartCart Prism: Customer Intelligence Engine")
    st.markdown(
        "Unsupervised customer segmentation on **2,240 grocery-retail customers**. "
        "The pipeline cleans the data, engineers features, reduces dimensions with PCA "
        "and groups customers into actionable segments."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers (raw)", f"{len(raw):,}")
    c2.metric("After outlier removal", f"{len(clean):,}")
    c3.metric("Segments", k)
    c4.metric("Silhouette score", f"{model.silhouette():.3f}")

    st.subheader("How it works")
    st.code(
        "Raw CSV -> impute income -> feature engineering (Age, Tenure, Total_Spending, Children)\n"
        "        -> outlier removal -> one-hot encoding -> StandardScaler\n"
        "        -> PCA (3 components) -> Agglomerative / KMeans -> segment profiles",
        language="text",
    )
    ev = model.pca.explained_variance_ratio_
    st.caption(
        f"PCA keeps {ev.sum():.0%} of the variance in 3 components "
        f"({', '.join(f'{v:.0%}' for v in ev)})."
    )
    st.info("Use the sidebar to explore the data, tune the model and score a new customer.")

# ------------------------------------------------------------- data explorer
elif page == "Data Explorer":
    st.title("Data Explorer")
    st.dataframe(raw.head(200))
    st.caption(f"Showing 200 of {len(raw):,} rows.")
    miss = raw.isna().sum()
    miss = miss[miss > 0]
    if len(miss):
        st.warning("Missing values: " + ", ".join(f"{c} ({n})" for c, n in miss.items()))

    left, right = st.columns(2)
    with left:
        col = st.selectbox("Distribution of", ["Income", "Year_Birth", "Recency"] + SPEND_COLS)
        fig = px.histogram(raw, x=col, nbins=40, title=f"{col} distribution")
        st.plotly_chart(fig)
    with right:
        totals = raw[SPEND_COLS].sum().rename(lambda c: c.replace("Mnt", "").replace("Prods", ""))
        fig = px.bar(totals, title="Total spend by product category", labels={"value": "Spend", "index": ""})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig)

    st.subheader("Correlation heatmap (cleaned numeric features)")
    corr = model.clean_.drop(columns=["Cluster"]).corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    st.pyplot(fig)

# ------------------------------------------------------------ segmentation lab
elif page == "Segmentation Lab":
    st.title("Segmentation Lab")
    st.subheader("3D PCA view of customer segments")
    pc = pd.DataFrame(model.X_pca_, columns=["PCA1", "PCA2", "PCA3"])
    pc["Segment"] = clean["Segment"].values
    fig = px.scatter_3d(pc, x="PCA1", y="PCA2", z="PCA3", color="Segment", opacity=0.75)
    fig.update_traces(marker_size=3)
    fig.update_layout(height=600, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig)

    st.subheader("Choosing k: elbow and silhouette")
    ks, wcss, sil = get_k_diag(algorithm)
    a, b = st.columns(2)
    a.plotly_chart(
        px.line(x=ks, y=wcss, markers=True, labels={"x": "k", "y": "WCSS"}, title="Elbow (WCSS)"),
    )
    b.plotly_chart(
        px.line(x=ks, y=sil, markers=True, labels={"x": "k", "y": "Silhouette"}, title="Silhouette score"),
    )
    st.caption("Diagnostics use KMeans on the PCA space. They are a guide, not a rule: "
               "k=4 is chosen here for interpretability.")

# ------------------------------------------------------------ segment profiles
elif page == "Segment Profiles":
    st.title("Segment Profiles")
    prof = segment_profile(model.clean_)
    prof.index = [names[i] for i in prof.index]
    st.dataframe(prof.round(1))

    c1, c2 = st.columns(2)
    c1.plotly_chart(
        px.scatter(clean, x="Total_Spending", y="Income", color="Segment", opacity=0.6,
                   title="Income vs spending"),
    )
    c2.plotly_chart(
        px.histogram(clean, x="Segment", color="Segment", title="Segment sizes"),
    )

    st.subheader("Suggested marketing playbook")
    for cid, label in names.items():
        row = prof.loc[label]
        if label.split("· ", 1)[1].startswith("Premium"):
            tip = ("High spenders. Offer loyalty perks, premium catalogue and early access to "
                   "new products; discounts are rarely needed.")
        else:
            tip = ("Price-sensitive and web-visit heavy. Use deals, bundles and coupons; "
                   "nudge to larger baskets.")
        with st.expander(f"{label}  ({int(row['Customers'])} customers)"):
            st.write(
                f"Avg income **{row['Income']:,.0f}**, avg spend **{row['Total_Spending']:,.0f}**, "
                f"campaign response **{row['Response']:.0%}**."
            )
            st.write(tip)

    st.download_button(
        "Download segmented customers (CSV)",
        clean.to_csv(index=False).encode(),
        "smartcart_segmented_customers.csv",
        "text/csv",
    )

# --------------------------------------------------------- customer predictor
else:
    st.title("Customer Predictor")
    st.caption("Enter a customer profile to see which segment they fall into.")
    with st.form("predict"):
        a, b, c = st.columns(3)
        age = a.number_input("Age", 18, 89, 45)
        income = a.number_input("Annual income", 0, 599_999, 55_000, step=1000)
        children = a.number_input("Children at home", 0, 5, 1)
        education = b.selectbox("Education", ["Undergraduate", "Graduate", "Postgraduate"], index=1)
        living = b.selectbox("Living with", ["Partner", "Alone"])
        tenure = b.number_input("Customer tenure (days)", 0, 1000, 350)
        recency = c.number_input("Days since last purchase", 0, 99, 49)
        spending = c.number_input("Total spending", 0, 3000, 500)
        deals = c.number_input("Deal purchases", 0, 15, 2)
        web = a.number_input("Web purchases", 0, 30, 4)
        catalog = b.number_input("Catalog purchases", 0, 30, 2)
        store = c.number_input("Store purchases", 0, 15, 6)
        visits = a.number_input("Web visits / month", 0, 20, 5)
        responded = b.selectbox("Responded to last campaign", ["No", "Yes"])
        complained = c.selectbox("Complained (last 2 yrs)", ["No", "Yes"])
        go = st.form_submit_button("Predict segment")

    if go:
        row = pd.DataFrame([{
            "Education": education, "Income": income, "Recency": recency,
            "NumDealsPurchases": deals, "NumWebPurchases": web, "NumCatalogPurchases": catalog,
            "NumStorePurchases": store, "NumWebVisitsMonth": visits,
            "Complain": int(complained == "Yes"), "Response": int(responded == "Yes"),
            "Age": age, "Customer_Tenure_Days": tenure, "Total_Spending": spending,
            "Total_Children": children, "Living_With": living,
        }])
        seg = int(model.predict(row)[0])
        st.success(f"Predicted segment: **{names[seg]}**")
        prof = segment_profile(model.clean_).loc[seg]
        st.write(
            f"Typical customer in this segment: income {prof['Income']:,.0f}, "
            f"spending {prof['Total_Spending']:,.0f}, response rate {prof['Response']:.0%}."
        )
        st.caption("Assignment = nearest segment centre in PCA space.")

st.sidebar.divider()
st.sidebar.caption("Built with Python, scikit-learn and Streamlit.")
