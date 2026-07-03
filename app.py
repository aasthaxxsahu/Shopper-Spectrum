# =============================================================================
# Shopper Spectrum: Customer Segmentation & Product Recommendation
# app.py — Streamlit Frontend (UI Only)
# All ML backend logic is pre-computed; this file loads models & plots only.
# =============================================================================

import streamlit as st
import pandas as pd
import joblib
import numpy as np
from PIL import Image
import os
import warnings

warnings.filterwarnings("ignore")

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# GLOBAL CSS — dark analytics dashboard aesthetic
# =============================================================================
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;600;700&display=swap');

/* ── Root palette ── */
:root {
    --bg-primary:    #0d1117;
    --bg-card:       #161b22;
    --bg-card-hover: #1c2330;
    --accent:        #6e40c9;
    --accent-2:      #a371f7;
    --accent-soft:   rgba(110,64,201,0.15);
    --success:       #2ea043;
    --warning:       #d29922;
    --danger:        #f85149;
    --text-primary:  #e6edf3;
    --text-muted:    #8b949e;
    --border:        #30363d;
}

/* ── Base resets ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 4rem 2.5rem !important; max-width: 1200px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-card) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stRadio label {
    color: var(--text-primary) !important;
    font-size: 0.92rem;
    padding: 0.45rem 0.6rem;
    border-radius: 6px;
    transition: background 0.2s;
    cursor: pointer;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: var(--accent-soft);
    color: var(--accent-2) !important;
}

/* ── KPI / generic cards ── */
.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    transition: transform 0.2s, border-color 0.2s;
}
.kpi-card:hover {
    transform: translateY(-3px);
    border-color: var(--accent);
}
.kpi-icon  { font-size: 2rem; margin-bottom: 0.5rem; }
.kpi-value { font-family: 'Space Grotesk', sans-serif; font-size: 2.2rem; font-weight: 700; color: var(--accent-2); }
.kpi-label { font-size: 0.8rem; font-weight: 500; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-muted); margin-top: 0.25rem; }

/* ── Section headings ── */
.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 2rem 0 0.4rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid var(--accent);
    display: inline-block;
}
.section-sub {
    color: var(--text-muted);
    font-size: 0.88rem;
    margin-bottom: 1.4rem;
}

/* ── Plot cards ── */
.plot-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem;
    margin-bottom: 1.2rem;
}
.plot-title {
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--text-muted);
    margin-bottom: 0.6rem;
}

/* ── Prediction result card ── */
.result-card {
    border-radius: 12px;
    padding: 1.6rem 2rem;
    margin-top: 1.4rem;
    border-left: 5px solid;
}
.result-card h2 { font-family: 'Space Grotesk', sans-serif; font-size: 1.6rem; font-weight: 700; margin: 0 0 0.3rem 0; }
.result-card p  { font-size: 0.92rem; color: var(--text-muted); margin: 0; }

/* ── Recommendation cards ── */
.rec-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    transition: border-color 0.2s, transform 0.2s;
}
.rec-card:hover { border-color: var(--accent); transform: translateX(4px); }
.rec-rank {
    background: var(--accent-soft);
    color: var(--accent-2);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    width: 40px; height: 40px;
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0;
}
.rec-name { font-weight: 600; font-size: 0.95rem; }
.rec-sim  { font-size: 0.78rem; color: var(--text-muted); margin-top: 0.15rem; }

/* ── Cluster summary table ── */
.dataframe { border-radius: 8px; overflow: hidden; }
thead tr th { background: var(--bg-card) !important; color: var(--accent-2) !important; font-size: 0.82rem !important; }
tbody tr:nth-child(even) { background: var(--bg-card-hover) !important; }

/* ── Buttons ── */
.stButton > button {
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.55rem 2rem !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    transition: background 0.2s, transform 0.15s !important;
}
.stButton > button:hover {
    background: var(--accent-2) !important;
    transform: translateY(-1px) !important;
}

/* ── Inputs ── */
.stNumberInput input, .stTextInput input {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
}
.stNumberInput input:focus, .stTextInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-soft) !important;
}

/* ── About pills ── */
.tech-pill {
    display: inline-block;
    background: var(--accent-soft);
    color: var(--accent-2);
    border: 1px solid var(--accent);
    border-radius: 999px;
    padding: 0.25rem 0.8rem;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 0.2rem 0.2rem 0.2rem 0;
}

/* ── Hero ── */
.hero-wrap {
    background: linear-gradient(135deg, #1a0a3b 0%, #0d1117 60%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 3rem 2.5rem;
    margin-bottom: 2.4rem;
    position: relative;
    overflow: hidden;
}
.hero-wrap::before {
    content: '';
    position: absolute; top: -60px; right: -60px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(110,64,201,0.25) 0%, transparent 70%);
    pointer-events: none;
}
.hero-eyebrow {
    font-size: 0.78rem; font-weight: 600; letter-spacing: 0.12em;
    text-transform: uppercase; color: var(--accent-2); margin-bottom: 0.8rem;
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.8rem; font-weight: 700; line-height: 1.15;
    color: var(--text-primary); margin: 0 0 1rem 0;
}
.hero-title span { color: var(--accent-2); }
.hero-desc {
    color: var(--text-muted); font-size: 1rem; line-height: 1.7;
    max-width: 620px;
}

/* ── Silhouette score badge ── */
.score-badge {
    display: inline-flex; align-items: center; gap: 0.6rem;
    background: var(--accent-soft);
    border: 1px solid var(--accent);
    border-radius: 10px;
    padding: 0.7rem 1.4rem;
    font-family: 'Space Grotesk', sans-serif;
}
.score-badge .score-num { font-size: 2rem; font-weight: 700; color: var(--accent-2); }
.score-badge .score-lbl { font-size: 0.78rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.06em; }

/* ── Workflow steps ── */
.step-row { display: flex; align-items: flex-start; gap: 1rem; margin-bottom: 1rem; }
.step-num {
    background: var(--accent); color: #fff;
    font-family: 'Space Grotesk', sans-serif; font-weight: 700;
    width: 32px; height: 32px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0; font-size: 0.9rem;
}
.step-text { padding-top: 0.35rem; font-size: 0.92rem; color: var(--text-muted); }
.step-text strong { color: var(--text-primary); }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# ASSET / MODEL PATHS  — adjust if your directory structure differs
# =============================================================================
PLOTS_DIR  = "outputs/plots"
MODELS_DIR = "models"          # where .pkl files live

PLOT_PATHS = {
    "top_countries":          os.path.join(PLOTS_DIR, "top_countries.png"),
    "top_products":           os.path.join(PLOTS_DIR, "top_products.png"),
    "monthly_sales":          os.path.join(PLOTS_DIR, "monthly_sales.png"),
    "transaction_distribution": os.path.join(PLOTS_DIR, "transaction_distribution.png"),
    "top_customers":          os.path.join(PLOTS_DIR, "top_customers.png"),
    "elbow":                  os.path.join(PLOTS_DIR, "elbow_method.png"),
    "cluster_scatter":        os.path.join(PLOTS_DIR, "customer_clusters.png"),
}

MODEL_PATHS = {
    "kmeans":   os.path.join(MODELS_DIR, "kmeans_model.pkl"),
    "scaler":   os.path.join(MODELS_DIR, "scaler.pkl"),
    "rfm":      os.path.join(MODELS_DIR, "rfm_data.pkl"),
    "products": os.path.join(MODELS_DIR, "products_list.pkl"),
}

# Path to the cleaned CSV used to compute cosine similarity at runtime.
# This replaces the large cosine_sim.pkl / product_similarity.pkl files.
CLEANED_DATA_PATH = os.path.join("outputs", "cleaned_data", "cleaned_online_retail.csv")


# =============================================================================
# CACHED LOADERS — models loaded once per session
# =============================================================================
@st.cache_resource(show_spinner=False)
def load_model(path: str):
    """Generic joblib loader with graceful failure."""
    try:
        if os.path.exists(path):
            return joblib.load(path)
    except Exception as e:
        st.warning(f"Could not load `{path}`: {e}")
    return None


@st.cache_data(show_spinner=False)
def load_image(path: str):
    """PIL image loader with existence check."""
    if os.path.exists(path):
        return Image.open(path)
    return None


@st.cache_resource(show_spinner=False)
def build_cosine_similarity(csv_path: str):
    """
    Compute the item-based cosine similarity matrix at runtime from the
    cleaned CSV.  Result is cached for the lifetime of the Streamlit session
    so it is only built once — no .pkl file required.

    Returns:
        cosine_sim  : np.ndarray of shape (n_products, n_products)
        products_idx: list of product names aligned with the matrix rows/cols
    """
    from sklearn.metrics.pairwise import cosine_similarity as _cosine_similarity

    if not os.path.exists(csv_path):
        return None, None

    try:
        df = pd.read_csv(csv_path, encoding="utf-8")

        # ── Identify columns (case-insensitive fallback) ──────────────────────
        col_map = {c.lower(): c for c in df.columns}
        customer_col    = col_map.get("customerid",  col_map.get("customer id",   None))
        description_col = col_map.get("description", col_map.get("productname",   None))
        quantity_col    = col_map.get("quantity",     col_map.get("qty",           None))

        if not all([customer_col, description_col, quantity_col]):
            return None, None

        # ── Drop rows with missing customer or product ─────────────────────────
        df = df.dropna(subset=[customer_col, description_col])
        df = df[df[quantity_col] > 0]

        # ── Build Customer × Product pivot table ──────────────────────────────
        pivot = (
            df.groupby([customer_col, description_col])[quantity_col]
            .sum()
            .unstack(fill_value=0)
        )

        # ── Compute cosine similarity across products (transpose so rows=items)
        item_matrix = pivot.T                          # shape: (n_products, n_customers)
        cosine_sim  = _cosine_similarity(item_matrix)  # shape: (n_products, n_products)
        products_idx = item_matrix.index.tolist()

        return cosine_sim, products_idx

    except Exception:
        return None, None


# =============================================================================
# HELPER UTILITIES
# =============================================================================

def show_plot(path: str, title: str = ""):
    """Render a saved plot inside a styled card."""
    img = load_image(path)
    if img:
        st.markdown(f'<div class="plot-card"><div class="plot-title">{title}</div>', unsafe_allow_html=True)
        st.image(img, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info(f"Plot not found: `{path}`")


def kpi_card(icon: str, value: str, label: str) -> str:
    """Return HTML for a single KPI card."""
    return f"""
    <div class="kpi-card">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-label">{label}</div>
    </div>
    """


# Cluster metadata: colour, label, emoji, description
CLUSTER_META = {
    0: {
        "color":  "#f85149",
        "bg":     "rgba(248,81,73,0.12)",
        "label":  "At-Risk / Low-Value",
        "emoji":  "⚠️",
        "desc":   "These customers haven't purchased recently, buy infrequently, and spend little. "
                  "Targeted win-back campaigns and discount incentives can help re-engage them.",
    },
    1: {
        "color":  "#2ea043",
        "bg":     "rgba(46,160,67,0.12)",
        "label":  "Loyal Champions",
        "emoji":  "🏆",
        "desc":   "Recent, frequent buyers with high monetary value. They are the backbone of revenue. "
                  "Reward them with loyalty perks, early access, and premium experiences.",
    },
    2: {
        "color":  "#d29922",
        "bg":     "rgba(210,153,34,0.12)",
        "label":  "Potential Loyalists",
        "emoji":  "🌟",
        "desc":   "Moderately active customers with growing spend. Nurture them with personalised "
                  "recommendations and engagement campaigns to move them into the champion tier.",
    },
    3: {
        "color":  "#58a6ff",
        "bg":     "rgba(88,166,255,0.12)",
        "label":  "New / Promising",
        "emoji":  "🚀",
        "desc":   "Recently acquired customers who show early positive signals. Onboarding flows, "
                  "first-purchase follow-ups, and product discovery campaigns will accelerate growth.",
    },
}


def get_cluster_meta(cluster_id: int) -> dict:
    """Return cluster metadata, with fallback for unexpected cluster IDs."""
    return CLUSTER_META.get(
        cluster_id,
        {
            "color": "#a371f7",
            "bg":    "rgba(163,113,247,0.12)",
            "label": f"Cluster {cluster_id}",
            "emoji": "📌",
            "desc":  "This customer belongs to a distinct behavioural segment identified by the KMeans model.",
        },
    )


# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================
with st.sidebar:
    st.markdown("""
    <div style='padding: 1.2rem 0 2rem 0; text-align: center;'>
        <div style='font-size:2.2rem;'>🛍️</div>
        <div style='font-family:"Space Grotesk",sans-serif; font-weight:700; font-size:1.05rem;
                    color:#e6edf3; margin-top:0.4rem;'>Shopper Spectrum</div>
        <div style='font-size:0.72rem; color:#8b949e; letter-spacing:0.08em; text-transform:uppercase;
                    margin-top:0.15rem;'>Analytics Dashboard</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        options=[
            "🏠  Home",
            "📊  EDA Dashboard",
            "📈  Clustering Analysis",
            "👥  Customer Segmentation",
            "🛍  Product Recommendation",
            "ℹ️  About",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:#30363d; margin:1.5rem 0 1rem 0'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.72rem; color:#8b949e; text-align:center; line-height:1.8;'>
        KMeans · Cosine Similarity<br>
        RFM Feature Engineering<br>
        <span style='color:#6e40c9;'>●</span> Model loaded from disk
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# PAGE — HOME
# =============================================================================
if "Home" in page:

    # Hero ─────────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-eyebrow">Machine Learning · E-Commerce Analytics</div>
        <h1 class="hero-title">Shopper <span>Spectrum</span></h1>
        <p class="hero-desc">
            A full-stack machine learning platform that segments e-commerce customers
            using RFM behavioural signals and KMeans clustering, then powers personalised
            product discovery through item-based collaborative filtering — turning raw
            transactional data into actionable retail intelligence.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # KPI cards ────────────────────────────────────────────────────────────────
    # Load RFM data once to derive live KPI metrics
    rfm_df: pd.DataFrame = load_model(MODEL_PATHS["rfm"])

    # Fallback display values when model file is absent
    n_customers  = f"{len(rfm_df):,}"        if rfm_df is not None else "—"
    n_clusters   = f"{rfm_df['Cluster'].nunique()}" if (rfm_df is not None and "Cluster" in rfm_df.columns) else "—"

    # Products & revenue come from the cosine-sim matrix / products list
    products = load_model(MODEL_PATHS["products"])
    n_products = f"{len(products):,}" if products is not None else "—"

    st.markdown('<p class="section-title">Key Metrics</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Snapshot derived from the preprocessed transactional dataset</p>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(kpi_card("👤", n_customers,  "Total Customers"),   unsafe_allow_html=True)
    with c2: st.markdown(kpi_card("📦", n_products,   "Unique Products"),   unsafe_allow_html=True)
    with c3: st.markdown(kpi_card("🗂️", n_clusters,   "Customer Segments"), unsafe_allow_html=True)
    with c4: st.markdown(kpi_card("🌍", "38",         "Countries Served"),  unsafe_allow_html=True)

    # Feature highlight cards ──────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="section-title">What This Dashboard Does</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Explore each module via the sidebar</p>', unsafe_allow_html=True)

    fa, fb, fc = st.columns(3)
    feature_cards = [
        ("📊", "Exploratory Analysis",
         "Interactive visualisations of sales trends, top products, customer distribution, and geographic spread."),
        ("📈", "Cluster Intelligence",
         "Elbow method, silhouette scoring, and cluster scatter plots reveal the optimal segmentation of your customer base."),
        ("🛍️", "Smart Recommendations",
         "Item-based collaborative filtering via cosine similarity surfaces the five most relevant products for any query item."),
    ]
    for col, (icon, title, desc) in zip([fa, fb, fc], feature_cards):
        with col:
            st.markdown(f"""
            <div class="kpi-card" style="text-align:left; padding:1.4rem 1.5rem;">
                <div style="font-size:1.6rem; margin-bottom:0.6rem;">{icon}</div>
                <div style="font-weight:700; font-size:0.95rem; margin-bottom:0.4rem;">{title}</div>
                <div style="font-size:0.83rem; color:#8b949e; line-height:1.6;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)


# =============================================================================
# PAGE — EDA DASHBOARD
# =============================================================================
elif "EDA" in page:

    st.markdown('<p class="section-title">EDA Dashboard</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Saved exploratory analysis plots from the preprocessing pipeline</p>', unsafe_allow_html=True)

    # Row 1: two columns
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        show_plot(PLOT_PATHS["top_countries"],  "Top Countries by Revenue")
    with col2:
        show_plot(PLOT_PATHS["top_products"],   "Top Products by Sales Volume")

    # Row 2: two columns
    col3, col4 = st.columns(2, gap="medium")
    with col3:
        show_plot(PLOT_PATHS["monthly_sales"],  "Monthly Sales Trend")
    with col4:
        show_plot(PLOT_PATHS["transaction_distribution"], "Transaction Value Distribution")

    # Row 3: full width
    show_plot(PLOT_PATHS["top_customers"], "Top Customers by Lifetime Value")

    st.markdown("""
    <div style='background:#161b22; border:1px solid #30363d; border-radius:10px;
                padding:1rem 1.4rem; margin-top:0.5rem; font-size:0.85rem; color:#8b949e;'>
        💡 <strong style='color:#e6edf3;'>Reading these charts:</strong>
        All plots were generated during the EDA phase on the UCI Online Retail dataset.
        Seasonal spikes in monthly sales align with Q4 gifting patterns. The long tail in
        the transaction distribution justifies log-scaling in modelling.
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# PAGE — CLUSTERING ANALYSIS
# =============================================================================
elif "Clustering" in page:

    st.markdown('<p class="section-title">Clustering Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">KMeans segmentation evaluated with the elbow method and silhouette score</p>', unsafe_allow_html=True)

    # Elbow + scatter side-by-side
    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        show_plot(PLOT_PATHS["elbow"],          "Elbow Method — Optimal K")
    with c_right:
        show_plot(PLOT_PATHS["cluster_scatter"], "Customer Cluster Scatter (RFM PCA)")

    # Silhouette score badge
    st.markdown("<br>", unsafe_allow_html=True)
    kmeans_model = load_model(MODEL_PATHS["kmeans"])
    rfm_df: pd.DataFrame = load_model(MODEL_PATHS["rfm"])

    # Compute silhouette score if possible, else show placeholder
    sil_score = "—"
    if rfm_df is not None and "Cluster" in rfm_df.columns:
        try:
            from sklearn.metrics import silhouette_score
            rfm_features = rfm_df[["Recency", "Frequency", "Monetary"]].values
            sil_score = f"{silhouette_score(rfm_features, rfm_df['Cluster'].values):.4f}"
        except Exception:
            pass

    st.markdown(f"""
    <div style='display:flex; align-items:center; gap:2rem; margin-bottom:1.8rem; flex-wrap:wrap;'>
        <div class="score-badge">
            <div>
                <div class="score-num">{sil_score}</div>
                <div class="score-lbl">Silhouette Score</div>
            </div>
        </div>
        <div style='font-size:0.88rem; color:#8b949e; max-width:480px; line-height:1.7;'>
            A silhouette score closer to <strong style='color:#e6edf3;'>1.0</strong> indicates
            well-separated, cohesive clusters. Scores above <strong style='color:#2ea043;'>0.35</strong>
            are generally considered good for RFM-based customer segmentation.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Cluster summary table
    if rfm_df is not None and "Cluster" in rfm_df.columns:
        st.markdown('<p class="section-title" style="font-size:1.1rem;">Cluster Summary</p>', unsafe_allow_html=True)

        summary = (
            rfm_df.groupby("Cluster")[["Recency", "Frequency", "Monetary"]]
            .agg({"Recency": "mean", "Frequency": "mean", "Monetary": "mean"})
            .round(2)
            .reset_index()
        )
        summary.columns = ["Cluster", "Avg Recency (days)", "Avg Frequency", "Avg Monetary (£)"]

        # Annotate with cluster labels
        summary["Segment Label"] = summary["Cluster"].apply(
            lambda c: get_cluster_meta(int(c))["emoji"] + "  " + get_cluster_meta(int(c))["label"]
        )
        summary["Customers"] = summary["Cluster"].apply(
            lambda c: int((rfm_df["Cluster"] == c).sum())
        )

        display_cols = ["Cluster", "Segment Label", "Customers",
                        "Avg Recency (days)", "Avg Frequency", "Avg Monetary (£)"]
        st.dataframe(
            summary[display_cols],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("RFM data not found — cluster summary unavailable.")

    # Interpretation callout
    st.markdown("""
    <div style='background:#161b22; border:1px solid #30363d; border-left:4px solid #6e40c9;
                border-radius:10px; padding:1.2rem 1.6rem; margin-top:1.4rem;
                font-size:0.88rem; color:#8b949e; line-height:1.75;'>
        <strong style='color:#a371f7; display:block; margin-bottom:0.4rem;'>🧠 Interpretation</strong>
        The KMeans algorithm grouped customers into distinct behavioural tiers based on
        <strong style='color:#e6edf3;'>Recency</strong> (days since last purchase),
        <strong style='color:#e6edf3;'>Frequency</strong> (number of transactions), and
        <strong style='color:#e6edf3;'>Monetary</strong> value (total spend).
        The elbow in the WCSS curve confirms the optimal cluster count, validated by the
        silhouette score above. Each cluster maps to a concrete marketing action — from
        loyalty rewards for champions to re-engagement campaigns for at-risk customers.
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# PAGE — CUSTOMER SEGMENTATION
# =============================================================================
elif "Segmentation" in page:

    st.markdown('<p class="section-title">Customer Segmentation</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Enter a customer\'s RFM values to predict their behavioural segment</p>', unsafe_allow_html=True)

    # Load models
    kmeans_model = load_model(MODEL_PATHS["kmeans"])
    scaler       = load_model(MODEL_PATHS["scaler"])

    col_form, col_info = st.columns([1, 1], gap="large")

    with col_form:
        st.markdown("""
        <div style='background:#161b22; border:1px solid #30363d; border-radius:12px;
                    padding:1.6rem 1.8rem; margin-bottom:1rem;'>
            <div style='font-size:0.78rem; font-weight:600; text-transform:uppercase;
                        letter-spacing:0.08em; color:#8b949e; margin-bottom:1.2rem;'>
                RFM Input Parameters
            </div>
        """, unsafe_allow_html=True)

        recency   = st.number_input("📅  Recency  (days since last purchase)",
                                    min_value=0, max_value=1000, value=30, step=1)
        frequency = st.number_input("🔁  Frequency  (number of transactions)",
                                    min_value=0, max_value=10000, value=10, step=1)
        monetary  = st.number_input("💷  Monetary  (total spend in £)",
                                    min_value=0.0, max_value=500000.0, value=500.0, step=10.0)

        st.markdown("</div>", unsafe_allow_html=True)
        predict_btn = st.button("🔍  Predict Segment", use_container_width=True)

    with col_info:
        st.markdown("""
        <div style='background:#161b22; border:1px solid #30363d; border-radius:12px;
                    padding:1.6rem 1.8rem;'>
            <div style='font-size:0.78rem; font-weight:600; text-transform:uppercase;
                        letter-spacing:0.08em; color:#8b949e; margin-bottom:1rem;'>
                RFM Glossary
            </div>
        """, unsafe_allow_html=True)
        for term, definition in [
            ("Recency",   "How recently a customer made a purchase. Lower = more recent."),
            ("Frequency", "How often a customer purchases. Higher = more engaged."),
            ("Monetary",  "How much a customer spends in total. Higher = more valuable."),
        ]:
            st.markdown(f"""
            <div style='margin-bottom:0.9rem;'>
                <span style='color:#a371f7; font-weight:600;'>{term}</span>
                <div style='font-size:0.84rem; color:#8b949e; margin-top:0.15rem;'>{definition}</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Prediction output
    if predict_btn:
        if kmeans_model is None or scaler is None:
            st.error("Models not found. Ensure `kmeans_model.pkl` and `scaler.pkl` exist in the outputs directory.")
        else:
            try:
                input_arr  = np.array([[recency, frequency, monetary]])
                scaled_arr = scaler.transform(input_arr)
                cluster_id = int(kmeans_model.predict(scaled_arr)[0])
                meta       = get_cluster_meta(cluster_id)

                st.markdown(f"""
                <div class="result-card"
                     style="background:{meta['bg']}; border-color:{meta['color']};">
                    <h2>{meta['emoji']}  {meta['label']}</h2>
                    <p style='color:#8b949e; font-size:0.78rem; margin:0.2rem 0 0.8rem 0;'>
                        Predicted Cluster &nbsp;·&nbsp;
                        <span style='background:{meta['color']}22; color:{meta['color']};
                                     border-radius:999px; padding:0.1rem 0.6rem;
                                     font-size:0.75rem; font-weight:600;'>
                            ID {cluster_id}
                        </span>
                    </p>
                    <p style='color:#c9d1d9; font-size:0.9rem; line-height:1.7;'>{meta['desc']}</p>
                    <div style='margin-top:1rem; display:flex; gap:1.2rem; flex-wrap:wrap;'>
                        <div style='font-size:0.82rem;'>
                            <span style='color:#8b949e;'>Recency:</span>
                            <strong style='color:{meta["color"]};'> {recency} days</strong>
                        </div>
                        <div style='font-size:0.82rem;'>
                            <span style='color:#8b949e;'>Frequency:</span>
                            <strong style='color:{meta["color"]};'> {frequency}×</strong>
                        </div>
                        <div style='font-size:0.82rem;'>
                            <span style='color:#8b949e;'>Monetary:</span>
                            <strong style='color:{meta["color"]};'> £{monetary:,.2f}</strong>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Prediction error: {e}")


# =============================================================================
# PAGE — PRODUCT RECOMMENDATION
# =============================================================================
elif "Recommendation" in page:

    st.markdown('<p class="section-title">Product Recommendation</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Item-based collaborative filtering via cosine similarity</p>', unsafe_allow_html=True)

    # ── Build cosine similarity matrix on-the-fly from the cleaned CSV ──────
    # cosine_sim.pkl / product_similarity.pkl are no longer needed.
    with st.spinner("Computing product similarity matrix…"):
        cosine_sim, csv_products = build_cosine_similarity(CLEANED_DATA_PATH)

    # Fall back to products_list.pkl for the product name index if the CSV
    # loader already returned a list; otherwise use whatever pkl provides.
    pkl_products = load_model(MODEL_PATHS["products"])

    # Prefer the product list derived from the CSV (stays in sync with the
    # similarity matrix); fall back to the pkl if the CSV is unavailable.
    if csv_products is not None:
        products = csv_products
    elif pkl_products is not None:
        products = pkl_products
    else:
        products = None

    if cosine_sim is None or products is None:
        st.error(
            "Recommendation engine could not initialise. "
            "Ensure `outputs/cleaned_data/cleaned_online_retail.csv` exists "
            "(or `models/products_list.pkl` as fallback)."
        )
    else:
        # Normalise products to a list for indexing
        if isinstance(products, (pd.Index, pd.Series)):
            products_list = products.tolist()
        else:
            products_list = list(products)

        # Search box with live autocomplete via selectbox
        search_query = st.text_input(
            "🔍  Search for a product",
            placeholder="e.g. WHITE HANGING HEART T-LIGHT HOLDER",
        )

        # Filter matching products
        matched = [p for p in products_list if search_query.upper() in str(p).upper()] if search_query else []

        if search_query and not matched:
            st.warning("No matching products found. Try a shorter keyword.")
        elif matched:
            selected_product = st.selectbox(
                "Select from matching products:",
                options=matched,
                label_visibility="collapsed",
            )

            recommend_btn = st.button("✨  Get Recommendations", use_container_width=False)

            if recommend_btn:
                try:
                    idx = products_list.index(selected_product)

                    # cosine_sim is a 2-D ndarray built at runtime from the CSV
                    sim_scores = list(enumerate(cosine_sim[idx]))

                    # Sort by similarity descending, skip self
                    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
                    top5 = [(i, s) for i, s in sim_scores if i != idx][:5]

                    st.markdown(f"""
                    <div style='margin:1.4rem 0 0.8rem 0;'>
                        <span style='font-size:0.78rem; color:#8b949e; text-transform:uppercase;
                                     letter-spacing:0.08em;'>Showing top 5 recommendations for</span><br>
                        <span style='font-weight:700; font-size:1rem; color:#a371f7;'>
                            {selected_product}
                        </span>
                    </div>
                    """, unsafe_allow_html=True)

                    for rank, (prod_idx, sim_val) in enumerate(top5, start=1):
                        prod_name = products_list[prod_idx]
                        pct       = f"{sim_val * 100:.1f}%"
                        bar_width = int(sim_val * 100)

                        st.markdown(f"""
                        <div class="rec-card">
                            <div class="rec-rank">#{rank}</div>
                            <div style='flex:1;'>
                                <div class="rec-name">{prod_name}</div>
                                <div class="rec-sim">Similarity: {pct}</div>
                                <div style='margin-top:0.4rem; background:#30363d; border-radius:999px;
                                            height:4px; width:100%;'>
                                    <div style='background:#6e40c9; border-radius:999px;
                                                height:4px; width:{bar_width}%;'></div>
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"Recommendation error: {e}")
        else:
            st.markdown("""
            <div style='background:#161b22; border:1px dashed #30363d; border-radius:10px;
                        padding:2rem; text-align:center; color:#8b949e; font-size:0.9rem;'>
                Start typing a product name above to search the catalogue.
            </div>
            """, unsafe_allow_html=True)


# =============================================================================
# PAGE — ABOUT
# =============================================================================
elif "About" in page:

    st.markdown('<p class="section-title">About This Project</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Shopper Spectrum · Customer Segmentation & Product Recommendation</p>', unsafe_allow_html=True)

    col_a, col_b = st.columns([3, 2], gap="large")

    with col_a:
        # Project overview
        st.markdown("""
        <div style='background:#161b22; border:1px solid #30363d; border-radius:12px;
                    padding:1.6rem 1.8rem; margin-bottom:1.2rem;'>
            <div style='font-size:0.78rem; font-weight:600; text-transform:uppercase;
                        letter-spacing:0.08em; color:#8b949e; margin-bottom:0.8rem;'>
                Project Overview
            </div>
            <p style='font-size:0.9rem; color:#c9d1d9; line-height:1.75; margin:0;'>
                Shopper Spectrum is an end-to-end machine learning project that transforms
                raw e-commerce transaction logs into a customer intelligence layer.
                Using RFM (Recency, Frequency, Monetary) feature engineering and KMeans
                clustering, it groups customers into actionable behavioural segments.
                Layered on top, an item-based collaborative filtering engine — powered by
                cosine similarity — delivers personalised product recommendations that
                help merchandising and marketing teams drive engagement and revenue.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Workflow
        st.markdown("""
        <div style='background:#161b22; border:1px solid #30363d; border-radius:12px;
                    padding:1.6rem 1.8rem;'>
            <div style='font-size:0.78rem; font-weight:600; text-transform:uppercase;
                        letter-spacing:0.08em; color:#8b949e; margin-bottom:1rem;'>
                Pipeline Workflow
            </div>
        """, unsafe_allow_html=True)

        steps = [
            ("Data Ingestion",        "UCI Online Retail dataset (541,909 rows) loaded and inspected."),
            ("Data Preprocessing",    "Null removal, duplicate handling, negative-quantity filtering, dtype casting."),
            ("Exploratory Analysis",  "Distribution plots, top-N rankings, geographic and temporal trends."),
            ("RFM Engineering",       "Recency, Frequency, and Monetary features derived per customer ID."),
            ("KMeans Clustering",     "Optimal K selected via elbow method; model evaluated with silhouette score."),
            ("Collaborative Filtering","Customer–product matrix built; cosine similarity computed across items."),
            ("Model Persistence", "KMeans model, scaler and RFM data are stored using joblib. Product similarity is generated dynamically from the cleaned dataset at runtime."),
        ]
        for i, (title, desc) in enumerate(steps, start=1):
            st.markdown(f"""
            <div class="step-row">
                <div class="step-num">{i}</div>
                <div class="step-text"><strong>{title}</strong> — {desc}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    with col_b:
        # Dataset info
        st.markdown("""
        <div style='background:#161b22; border:1px solid #30363d; border-radius:12px;
                    padding:1.6rem 1.8rem; margin-bottom:1.2rem;'>
            <div style='font-size:0.78rem; font-weight:600; text-transform:uppercase;
                        letter-spacing:0.08em; color:#8b949e; margin-bottom:1rem;'>
                Dataset
            </div>
        """, unsafe_allow_html=True)

        for label, value in [
            ("Source",   "UCI Machine Learning Repository"),
            ("Name",     "Online Retail Dataset"),
            ("Period",   "01 Dec 2010 – 09 Dec 2011"),
            ("Records",  "541,909 transactions"),
            ("Products", "~4,000 unique SKUs"),
            ("Countries","38"),
        ]:
            st.markdown(f"""
            <div style='display:flex; justify-content:space-between; align-items:center;
                        padding:0.45rem 0; border-bottom:1px solid #21262d;'>
                <span style='font-size:0.82rem; color:#8b949e;'>{label}</span>
                <span style='font-size:0.82rem; font-weight:600; color:#e6edf3;'>{value}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # Technologies
        st.markdown("""
        <div style='background:#161b22; border:1px solid #30363d; border-radius:12px;
                    padding:1.6rem 1.8rem;'>
            <div style='font-size:0.78rem; font-weight:600; text-transform:uppercase;
                        letter-spacing:0.08em; color:#8b949e; margin-bottom:1rem;'>
                Technologies Used
            </div>
        """, unsafe_allow_html=True)

        tech_groups = {
            "ML & Data":   ["Python 3.x", "scikit-learn", "pandas", "NumPy"],
            "Visualisation": ["Matplotlib", "Seaborn", "Plotly"],
            "Deployment":  ["Streamlit", "joblib", "Pillow"],
        }
        for group, techs in tech_groups.items():
            st.markdown(f"<div style='font-size:0.76rem; color:#8b949e; margin:0.7rem 0 0.35rem 0;'>{group}</div>", unsafe_allow_html=True)
            pills = "".join(f'<span class="tech-pill">{t}</span>' for t in techs)
            st.markdown(pills, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)