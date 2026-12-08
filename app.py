"""SmartCart Prism — interactive customer intelligence dashboard.

The existing modelling pipeline in src/pipeline.py is intentionally reused.
Run from the repository root with: streamlit run app.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pipeline import (  # noqa: E402
    SPEND_COLS,
    SegmentationModel,
    k_diagnostics,
    load_data,
    name_segments,
    segment_profile,
)

st.set_page_config(
    page_title="SmartCart Prism | Customer Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Visual system
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
      :root {
        --ink: #18251f;
        --muted: #718078;
        --green: #1e5a45;
        --green-2: #2d7658;
        --lime: #d9f27d;
        --paper: #f4f7f3;
        --line: #e4ebe5;
      }
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      [data-testid="stAppViewContainer"] { background: var(--paper); }
      [data-testid="stHeader"] { background: rgba(244,247,243,.88); }
      .block-container { max-width: 1480px; padding-top: 1.65rem; padding-bottom: 3rem; }
      [data-testid="stSidebar"] { background: #102b22; border-right: 1px solid #244638; }
      [data-testid="stSidebar"] * { color: #eef7f0; }
      [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: #d1e2d7; font-weight: 600; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #b6cfc0; }
      [data-testid="stSidebar"] hr { border-color: #315445; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .35rem .25rem; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label p { color: #e8f2eb; font-weight: 600; }
      h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: var(--ink); letter-spacing: -.035em; }
      h1 { font-weight: 800 !important; }
      h2, h3 { font-weight: 750 !important; }
      p, label, .stCaption { color: var(--muted); }
      div[data-testid="stMetric"] { background: white; border: 1px solid var(--line); padding: 17px 18px; border-radius: 17px; box-shadow: 0 5px 18px rgba(31,61,45,.035); }
      div[data-testid="stMetricLabel"] p { color: #78877e !important; font-weight: 600; }
      div[data-testid="stMetricValue"] { color: #183b2d !important; font-family: 'Manrope', sans-serif; font-weight: 800; }
      div[data-testid="stPlotlyChart"] { background: white; border: 1px solid var(--line); border-radius: 17px; padding: 8px 8px 2px; }
      div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
      .brand-lockup { display:flex; align-items:center; gap:11px; padding: 8px 4px 18px; }
      .brand-mark { width:42px; height:42px; border-radius:14px; display:grid; place-items:center; background:#d9f27d; color:#153a2c; font-size:22px; }
      .brand-name { color:#f5fff7; font:800 20px 'Manrope',sans-serif; letter-spacing:-.04em; }
      .brand-sub { color:#a9c5b5; font-size:11px; letter-spacing:.14em; text-transform:uppercase; margin-top:1px; }
      .hero { background:linear-gradient(112deg,#123b2c 0%,#1d6047 62%,#34775a 100%); border-radius:24px; padding:30px 34px; color:#f6fff8; position:relative; overflow:hidden; margin-bottom:22px; box-shadow:0 14px 34px rgba(22,68,49,.14); }
      .hero:after { content:''; position:absolute; width:310px; height:310px; right:-78px; top:-150px; border:1px solid rgba(225,255,230,.15); border-radius:50%; box-shadow:0 0 0 32px rgba(225,255,230,.035),0 0 0 68px rgba(225,255,230,.025); }
      .hero-kicker { color:#d9f27d; font-size:11px; letter-spacing:.18em; text-transform:uppercase; font-weight:700; margin-bottom:10px; }
      .hero-title { color:#fff; font:800 clamp(27px,3.2vw,42px) 'Manrope',sans-serif; letter-spacing:-.05em; line-height:1.12; max-width:720px; }
      .hero-copy { color:#d5e9dc; font-size:14px; line-height:1.7; max-width:680px; margin-top:12px; }
      .hero-chip { display:inline-block; color:#1b4634; background:#d9f27d; border-radius:999px; padding:6px 11px; font-size:11px; font-weight:800; margin-top:19px; letter-spacing:.04em; }
      .eyebrow { color:#52806a; font-size:10px; font-weight:800; letter-spacing:.17em; text-transform:uppercase; margin-bottom:5px; }
      .page-title { font:800 30px 'Manrope',sans-serif; color:#18251f; letter-spacing:-.045em; margin:0; }
      .page-copy { color:#748179; font-size:14px; margin-top:5px; margin-bottom:20px; }
      .panel-title { color:#1b3328; font:750 17px 'Manrope',sans-serif; letter-spacing:-.025em; margin:2px 0 2px; }
      .panel-copy { color:#819087; font-size:12px; margin:0 0 12px; }
      .insight-card { background:white; border:1px solid var(--line); border-radius:17px; padding:17px 18px; height:100%; }
      .insight-icon { width:34px; height:34px; display:grid; place-items:center; border-radius:11px; background:#edf6e8; font-size:17px; margin-bottom:11px; }
      .insight-title { color:#1b3328; font:750 14px 'Manrope',sans-serif; margin-bottom:5px; }
      .insight-copy { color:#718078; font-size:12px; line-height:1.6; }
      .result-card { background:linear-gradient(130deg,#123b2c,#2b7655); color:white; padding:23px 25px; border-radius:19px; margin:12px 0 16px; }
      .result-label { color:#d9f27d; text-transform:uppercase; font-weight:800; font-size:10px; letter-spacing:.15em; }
      .result-name { font:800 27px 'Manrope',sans-serif; color:white; margin:5px 0 7px; }
      .result-copy { color:#d9e9df; font-size:13px; }
      .small-note { color:#7b8a81; font-size:11px; line-height:1.6; }
      .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button { border-radius:11px; font-weight:700; border:1px solid #d9e4db; }
      .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] { background:#1e5a45; border-color:#1e5a45; color:white; }
      .stButton > button:hover, .stDownloadButton > button:hover { border-color:#2d7658; color:#1e5a45; }
      [data-testid="stExpander"] { background:white; border:1px solid var(--line); border-radius:13px; }
      [data-testid="stTabs"] button { font-weight:700; }
      a { color:#247152 !important; }
      footer { visibility:hidden; }
      @media (max-width: 700px) { .block-container { padding:1rem .8rem 2rem; } .hero { padding:23px 22px; } }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data and model cache
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_raw() -> pd.DataFrame:
    return load_data()


@st.cache_resource(show_spinner="Preparing the customer segments...")
def get_model(algorithm: str, n_clusters: int) -> SegmentationModel:
    return SegmentationModel(algorithm=algorithm, n_clusters=n_clusters).fit(get_raw())


@st.cache_data(show_spinner="Calculating clustering diagnostics...")
def get_diagnostics(algorithm: str):
    # Diagnostics are intentionally performed in PCA space, as in the project pipeline.
    reference_model = get_model(algorithm, 4)
    return k_diagnostics(reference_model.X_pca_)


def escape(value) -> str:
    return html.escape(str(value))


def render_page_header(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="eyebrow">{escape(kicker)}</div>'
        f'<div class="page-title">{escape(title)}</div>'
        f'<div class="page-copy">{escape(description)}</div>',
        unsafe_allow_html=True,
    )


def render_panel_title(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="panel-title">{escape(title)}</div>'
        f'<div class="panel-copy">{escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def style_plot(fig, height: int | None = None):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#52645a", size=12),
        margin=dict(l=18, r=18, t=48, b=18),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="#173d2e", font_color="white"),
    )
    if height:
        fig.update_layout(height=height)
    return fig


def marketing_tip(label: str, response: float) -> tuple[str, str]:
    # Labels include a cluster prefix (for example, "C1 · Premium · Solo").
    description = label.split(" · ", 1)[-1]
    premium = description.startswith("Premium")
    partnered = description.endswith("Partnered")
    if premium and partnered:
        return (
            "Grow loyalty, not discount dependency",
            "Prioritise loyalty benefits, family-size bundles, early access and relevant premium recommendations. Use personalised rewards to strengthen repeat purchases.",
        )
    if premium and not partnered:
        return (
            "Personalise the premium experience",
            "Test curated recommendations, convenience-led bundles and early access. This segment has strong value potential, so focus on relevance and retention rather than broad discounts.",
        )
    if not premium and partnered:
        return (
            "Make value easy to recognise",
            "Test practical household bundles, transparent savings and threshold-based offers. Keep recommendations useful and make it easy to compare value across products.",
        )
    return (
        "Build engagement with small, relevant offers",
        "Try focused discovery campaigns, affordable bundles and reminders based on purchase behaviour. Start with modest tests and compare response before scaling.",
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand-lockup"><div class="brand-mark">🛒</div>'
        '<div><div class="brand-name">SmartCart</div><div class="brand-sub">Prism intelligence</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("**WORKSPACE**")
    page = st.radio(
        "Navigate",
        [
            "Overview",
            "Customer Explorer",
            "Segmentation Studio",
            "Segment Intelligence",
            "Customer Match",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**MODEL CONTROLS**")
    algorithm = st.selectbox("Clustering algorithm", ["Agglomerative", "KMeans"], index=0)
    n_clusters = st.slider("Number of segments", min_value=2, max_value=8, value=4, step=1)
    st.caption("Changing these settings refits the model and updates the analysis.")
    st.divider()
    st.markdown("<span style='color:#d9f27d;font-weight:800;font-size:10px;letter-spacing:.15em'>DATASET STATUS</span>", unsafe_allow_html=True)
    st.markdown("**Grocery customer sample**")
    st.caption("2,240 source records · local CSV · no external API required")
    st.markdown("<span style='color:#91b5a0;font-size:11px'>Built with Python · scikit-learn · Streamlit</span>", unsafe_allow_html=True)


# Prepare modelling objects once for the selected controls.
raw = get_raw()
model = get_model(algorithm, n_clusters)
names = {cluster_id: f"C{cluster_id} · {label}" for cluster_id, label in name_segments(model.clean_).items()}
clean = model.clean_.copy()
clean["Segment"] = clean["Cluster"].map(names)
profiles = segment_profile(model.clean_)
profiles.index = [names[int(cluster_id)] for cluster_id in profiles.index]

# Raw columns are retained for customer-level exploration and product-category analysis.
customer_view = raw.loc[clean.index].copy()
customer_view["Age"] = clean["Age"].values
customer_view["Income"] = clean["Income"].values  # use the imputed values used by the model
customer_view["Total_Spending"] = clean["Total_Spending"].values
customer_view["Customer_Tenure_Days"] = clean["Customer_Tenure_Days"].values
customer_view["Total_Children"] = clean["Total_Children"].values
customer_view["Living_With"] = clean["Living_With"].values
customer_view["Segment"] = clean["Segment"].values

# Palette shared by the charts.
PALETTE = ["#1E5A45", "#8ABF91", "#E5B45F", "#6C8EBF", "#C17B68", "#8A79B5", "#91A9A0", "#D08BA4"]


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
if page == "Overview":
    st.markdown(
        '<div class="hero"><div class="hero-kicker">Customer intelligence · live workspace</div>'
        '<div class="hero-title">Know your customers.<br>Make every campaign count.</div>'
        '<div class="hero-copy">Explore behaviour-based customer groups, understand what drives value, '
        'and turn your segmentation model into practical marketing decisions.</div>'
        '<div class="hero-chip">● MODEL READY &nbsp; / &nbsp; ' + escape(algorithm.upper()) + ' · ' + str(n_clusters) + ' SEGMENTS</div></div>',
        unsafe_allow_html=True,
    )

    total_customers = len(raw)
    retained = len(clean)
    premium_share = clean.loc[clean["Segment"].str.startswith("Premium"), "Segment"].count() / max(retained, 1)
    st.markdown("<div class='eyebrow'>AT A GLANCE</div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Source customers", f"{total_customers:,}", help="Number of customer rows in the source CSV.")
    c2.metric("Customers modelled", f"{retained:,}", f"{retained / max(total_customers, 1):.1%} retained")
    c3.metric("Customer segments", f"{n_clusters}", algorithm)
    c4.metric("Silhouette score", f"{model.silhouette():.3f}", "Cluster separation indicator")

    st.write("")
    left, right = st.columns([1.05, 1.25], gap="large")
    with left:
        render_panel_title("Who makes up your customer base?", "Share of modelled customers by segment")
        segment_counts = clean["Segment"].value_counts().rename_axis("Segment").reset_index(name="Customers")
        fig = px.pie(
            segment_counts,
            names="Segment",
            values="Customers",
            hole=0.68,
            color_discrete_sequence=PALETTE,
        )
        fig.update_traces(textposition="outside", textinfo="percent", hovertemplate="%{label}<br>%{value:,} customers<extra></extra>")
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.12, x=0), margin=dict(l=12, r=12, t=25, b=45))
        style_plot(fig, 345)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        render_panel_title("Where does customer value come from?", "Average spend by segment")
        spend = profiles.reset_index(names="Segment").sort_values("Total_Spending")
        fig = px.bar(
            spend,
            x="Total_Spending",
            y="Segment",
            orientation="h",
            text_auto=".0f",
            color="Segment",
            color_discrete_sequence=PALETTE,
            labels={"Total_Spending": "Average spend", "Segment": ""},
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False, xaxis_title="Average total spend", yaxis_title="", margin=dict(l=8, r=35, t=25, b=35))
        style_plot(fig, 345)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div class='eyebrow'>SIGNALS TO EXPLORE</div>", unsafe_allow_html=True)
    best_response = profiles["Response"].idxmax()
    high_spend = profiles["Total_Spending"].idxmax()
    largest_segment = profiles["Customers"].idxmax()
    i1, i2, i3 = st.columns(3, gap="medium")
    for col, icon, title, copy in [
        (i1, "✦", "Campaign opportunity", f"{best_response} has the highest average campaign response ({profiles.loc[best_response, 'Response']:.0%}). Consider testing tailored messages with this group."),
        (i2, "↗", "Highest-value group", f"{high_spend} leads on average spend ({profiles.loc[high_spend, 'Total_Spending']:,.0f}). Explore retention and loyalty experiences."),
        (i3, "◉", "Largest audience", f"{largest_segment} is your largest segment with {int(profiles.loc[largest_segment, 'Customers']):,} customers. Small improvements here may reach more people."),
    ]:
        with col:
            st.markdown(
                f'<div class="insight-card"><div class="insight-icon">{icon}</div>'
                f'<div class="insight-title">{escape(title)}</div><div class="insight-copy">{escape(copy)}</div></div>',
                unsafe_allow_html=True,
            )
    st.write("")
    with st.expander("How SmartCart creates these segments"):
        st.write(
            "The pipeline imputes missing income, engineers customer features, removes extreme age/income records, "
            "one-hot encodes categorical fields, standardises the features, reduces them to three PCA components, "
            "and then applies the selected clustering algorithm. Segment names are descriptive summaries of the "
            "resulting household and spending patterns."
        )
        st.caption(f"The first three PCA components retain {model.pca.explained_variance_ratio_.sum():.1%} of the variance in the encoded feature space.")


# ---------------------------------------------------------------------------
# Customer Explorer
# ---------------------------------------------------------------------------
elif page == "Customer Explorer":
    render_page_header("CUSTOMER DATA", "Explore your customers", "Filter the customer base, inspect behavioural patterns, and export the records you need.")

    all_segments = sorted(customer_view["Segment"].dropna().unique().tolist())
    f1, f2, f3 = st.columns([1.15, 1, 1.15])
    with f1:
        selected_segments = st.multiselect("Customer segments", all_segments, default=all_segments)
    with f2:
        age_min = int(customer_view["Age"].min())
        age_max = int(customer_view["Age"].max())
        age_range = st.slider("Customer age", age_min, age_max, (age_min, age_max))
    with f3:
        income_min = int(customer_view["Income"].min())
        income_max = int(customer_view["Income"].max())
        income_range = st.slider("Annual income", income_min, income_max, (income_min, income_max), step=1000, format="%d")

    search_value = st.text_input("Search by customer ID", placeholder="Enter an ID or leave blank")
    filtered = customer_view[
        customer_view["Segment"].isin(selected_segments)
        & customer_view["Age"].between(age_range[0], age_range[1])
        & customer_view["Income"].between(income_range[0], income_range[1])
    ].copy()
    if search_value.strip() and "ID" in filtered.columns:
        filtered = filtered[filtered["ID"].astype(str).str.contains(search_value.strip(), case=False, na=False)]

    st.metric("Customers matching filters", f"{len(filtered):,}", f"of {len(customer_view):,} modelled customers")
    display_columns = [
        "ID", "Segment", "Age", "Income", "Total_Spending", "Total_Children",
        "Living_With", "Recency", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases", "Response",
    ]
    display_columns = [col for col in display_columns if col in filtered.columns]
    st.dataframe(
        filtered[display_columns].rename(columns={"ID": "Customer ID", "Total_Spending": "Total spend", "Total_Children": "Children", "Living_With": "Household", "Response": "Campaign response"}),
        use_container_width=True,
        hide_index=True,
        height=420,
    )
    st.download_button(
        "Download filtered customers · CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="smartcart_filtered_customers.csv",
        mime="text/csv",
        use_container_width=False,
    )

    if filtered.empty:
        st.info("No customers match these filters. Widen the age or income range, or select another segment.")
    else:
        st.write("")
        left, right = st.columns(2, gap="large")
        with left:
            render_panel_title("Spending distribution", "How total customer spend is distributed in the filtered group")
            fig = px.histogram(filtered, x="Total_Spending", nbins=28, color_discrete_sequence=["#2D7658"])
            fig.update_layout(xaxis_title="Total spend", yaxis_title="Customers", showlegend=False)
            style_plot(fig, 300)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        with right:
            render_panel_title("Age and income", "Hover to inspect individual customers")
            hover_cols = [col for col in ["ID", "Total_Spending"] if col in filtered.columns]
            fig = px.scatter(filtered, x="Age", y="Income", color="Segment", size="Total_Spending", size_max=15, color_discrete_sequence=PALETTE, hover_data=hover_cols)
            style_plot(fig, 300)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Segmentation Studio
# ---------------------------------------------------------------------------
elif page == "Segmentation Studio":
    render_page_header("MODEL LAB", "Segmentation studio", "Understand the model geometry, compare cluster settings, and inspect how clearly the groups separate.")

    pc = pd.DataFrame(model.X_pca_, columns=["PCA 1", "PCA 2", "PCA 3"], index=clean.index)
    pc["Segment"] = clean["Segment"].values
    render_panel_title("Customer map · 3D PCA", "Each point represents a customer; colour indicates the assigned segment. Drag to rotate and zoom.")
    fig = px.scatter_3d(
        pc.reset_index(drop=True),
        x="PCA 1", y="PCA 2", z="PCA 3",
        color="Segment", opacity=0.72,
        color_discrete_sequence=PALETTE,
        hover_data={"PCA 1": ":.2f", "PCA 2": ":.2f", "PCA 3": ":.2f"},
    )
    fig.update_traces(marker=dict(size=3))
    fig.update_layout(height=570, margin=dict(l=0, r=0, t=25, b=0), legend=dict(orientation="h", y=1.02))
    style_plot(fig, 570)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True})

    st.write("")
    render_panel_title("Choosing the number of segments", "Elbow and silhouette diagnostics use K-Means on the PCA representation as a guide.")
    with st.spinner("Preparing model diagnostics..."):
        ks, wcss, sil_scores = get_diagnostics(algorithm)
    d1, d2 = st.columns(2, gap="large")
    with d1:
        fig = px.line(x=ks, y=wcss, markers=True, labels={"x": "Number of segments (k)", "y": "Within-cluster sum of squares"})
        fig.add_vline(x=n_clusters, line_dash="dash", line_color="#D59C39", annotation_text=f"Selected k = {n_clusters}")
        style_plot(fig, 310)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with d2:
        fig = px.line(x=ks, y=sil_scores, markers=True, labels={"x": "Number of segments (k)", "y": "Silhouette score"})
        fig.add_vline(x=n_clusters, line_dash="dash", line_color="#D59C39", annotation_text=f"Selected k = {n_clusters}")
        style_plot(fig, 310)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    variance = model.pca.explained_variance_ratio_
    v1, v2 = st.columns([1, 1.4], gap="large")
    with v1:
        st.metric("Variance retained by 3 PCA components", f"{variance.sum():.1%}")
        st.caption("PCA compresses the encoded features before clustering.")
    with v2:
        fig = px.bar(x=["PCA 1", "PCA 2", "PCA 3"], y=variance, labels={"x": "Component", "y": "Explained variance ratio"}, text_auto=".1%", color_discrete_sequence=["#7BB18A"])
        fig.update_layout(showlegend=False)
        style_plot(fig, 230)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("Interpret the silhouette score as a relative diagnostic, not a guarantee that customer groups are perfectly separated.")


# ---------------------------------------------------------------------------
# Segment Intelligence
# ---------------------------------------------------------------------------
elif page == "Segment Intelligence":
    render_page_header("SEGMENT DEEP DIVE", "Turn segments into strategy", "Compare customer groups, understand their behaviour, and explore a practical marketing direction for each one.")

    segment_names = list(profiles.index)
    chosen = st.selectbox("Choose a customer segment", segment_names, index=0)
    p = profiles.loc[chosen]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers", f"{int(p['Customers']):,}")
    m2.metric("Average income", f"{p['Income']:,.0f}")
    m3.metric("Average spend", f"{p['Total_Spending']:,.0f}")
    m4.metric("Campaign response", f"{p['Response']:.1%}")

    chosen_cluster = next(cluster_id for cluster_id, label in names.items() if label == chosen)
    selected_raw = raw.loc[clean.index[clean["Cluster"] == chosen_cluster]].copy()
    category_means = selected_raw[SPEND_COLS].mean().sort_values(ascending=False)
    category_names = [col.replace("Mnt", "").replace("Products", " products").replace("Prods", " products") for col in category_means.index]

    lcol, rcol = st.columns([1, 1.2], gap="large")
    with lcol:
        render_panel_title("What this group buys", "Average spend across product categories")
        fig = px.bar(x=category_means.values, y=category_names, orientation="h", text_auto=".0f", color_discrete_sequence=["#2D7658"])
        fig.update_layout(xaxis_title="Average category spend", yaxis_title="", showlegend=False)
        fig.update_traces(textposition="outside", cliponaxis=False)
        style_plot(fig, 330)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with rcol:
        render_panel_title("How it compares", "Average income and spending across all segments")
        compare = profiles.reset_index(names="Segment")[["Segment", "Income", "Total_Spending"]].melt(id_vars="Segment", var_name="Measure", value_name="Average")
        fig = px.bar(compare, x="Segment", y="Average", color="Measure", barmode="group", color_discrete_sequence=["#8ABF91", "#1E5A45"], labels={"Average": "Average value"})
        fig.update_layout(xaxis_title="", yaxis_title="Average value", legend_title="")
        style_plot(fig, 330)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    title, advice = marketing_tip(chosen, float(p["Response"]))
    st.markdown(
        f'<div class="insight-card"><div class="eyebrow">SUGGESTED PLAYBOOK</div>'
        f'<div class="panel-title">{escape(title)}</div>'
        f'<div class="insight-copy" style="font-size:13px;margin-top:7px">{escape(advice)}</div></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    with st.expander("View the full segment profile"):
        st.dataframe(p.to_frame("Average / count").round(2), use_container_width=True)

    segment_export = clean[clean["Segment"] == chosen].drop(columns=["Segment"])
    st.download_button(
        f"Export {chosen} customers · CSV",
        data=segment_export.to_csv(index=False).encode("utf-8"),
        file_name="smartcart_segment_customers.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Customer Match
# ---------------------------------------------------------------------------
else:
    render_page_header("PREDICTIVE INSIGHTS", "Find a customer's segment", "Enter a customer profile to see which existing group is the closest behavioural match.")
    st.markdown(
        '<div class="insight-card" style="margin-bottom:16px"><div class="insight-title">Customer match</div>'
        '<div class="insight-copy">This tool applies the preprocessing learned by the selected model and assigns the profile to its nearest segment centre in PCA space.</div></div>',
        unsafe_allow_html=True,
    )

    with st.form("customer_match_form", border=True):
        st.markdown("**01 · Customer profile**")
        a, b, c = st.columns(3)
        with a:
            age = st.number_input("Age", min_value=18, max_value=89, value=35, step=1)
            income = st.number_input("Annual income", min_value=0, max_value=599_999, value=55_000, step=1000)
            children = st.number_input("Children at home", min_value=0, max_value=5, value=1, step=1)
            living = st.selectbox("Household", ["Partner", "Alone"])
        with b:
            education = st.selectbox("Education", ["Undergraduate", "Graduate", "Postgraduate"], index=1)
            tenure = st.number_input("Customer tenure (days)", min_value=0, max_value=1000, value=350, step=10)
            recency = st.number_input("Days since last purchase", min_value=0, max_value=99, value=28, step=1)
            spending = st.number_input("Total product spend", min_value=0, max_value=3000, value=500, step=25)
        with c:
            deals = st.number_input("Deal purchases", min_value=0, max_value=30, value=2, step=1)
            web_purchases = st.number_input("Web purchases", min_value=0, max_value=30, value=4, step=1)
            catalog = st.number_input("Catalog purchases", min_value=0, max_value=30, value=2, step=1)
            store = st.number_input("Store purchases", min_value=0, max_value=30, value=6, step=1)
        d, e, f = st.columns(3)
        with d:
            visits = st.number_input("Web visits per month", min_value=0, max_value=30, value=5, step=1)
        with e:
            responded = st.selectbox("Responded to last campaign?", ["No", "Yes"])
        with f:
            complained = st.selectbox("Complained in last two years?", ["No", "Yes"])
        submitted = st.form_submit_button("Find customer segment", type="primary", use_container_width=True)

    if submitted:
        customer = pd.DataFrame([{
            "Education": education,
            "Income": income,
            "Recency": recency,
            "NumDealsPurchases": deals,
            "NumWebPurchases": web_purchases,
            "NumCatalogPurchases": catalog,
            "NumStorePurchases": store,
            "NumWebVisitsMonth": visits,
            "Complain": int(complained == "Yes"),
            "Response": int(responded == "Yes"),
            "Age": age,
            "Customer_Tenure_Days": tenure,
            "Total_Spending": spending,
            "Total_Children": children,
            "Living_With": living,
        }])
        predicted_cluster = int(model.predict(customer)[0])
        predicted_label = names[predicted_cluster]
        predicted_profile = profiles.loc[predicted_label]
        st.session_state["smartcart_last_prediction"] = {
            "label": predicted_label,
            "profile": predicted_profile.to_dict(),
            "algorithm": algorithm,
            "k": n_clusters,
        }

    result = st.session_state.get("smartcart_last_prediction")
    if result and result.get("algorithm") == algorithm and result.get("k") == n_clusters:
        label = result["label"]
        result_profile = result["profile"]
        st.markdown(
            f'<div class="result-card"><div class="result-label">Closest customer segment</div>'
            f'<div class="result-name">{escape(label)}</div>'
            f'<div class="result-copy">The entered profile is closest to this segment based on the model\'s PCA-space representation.</div></div>',
            unsafe_allow_html=True,
        )
        q1, q2, q3 = st.columns(3)
        q1.metric("Typical segment income", f"{result_profile['Income']:,.0f}")
        q2.metric("Typical segment spend", f"{result_profile['Total_Spending']:,.0f}")
        q3.metric("Campaign response", f"{result_profile['Response']:.1%}")
        _, advice = marketing_tip(label, float(result_profile["Response"]))
        st.info(advice)
        st.caption("This is a segment assignment, not a probability or a guarantee of an individual's future behaviour.")
    elif result:
        st.info("The model settings changed. Submit the profile again to calculate a match using the current settings.")


# Footer
st.divider()
st.markdown(
    "<div class='small-note'>SMARTCART PRISM · Customer segmentation for exploration and decision support. "
    "Model outputs are analytical estimates based on the supplied sample dataset.</div>",
    unsafe_allow_html=True,
)
