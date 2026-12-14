import re
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.exceptions import NotFittedError
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

warnings.filterwarnings("ignore")

# =========================================================
# PEOPLEPULSE AI | Employee Attrition Intelligence
# Model : DecisionTreeRegressor inside an sklearn Pipeline
# Target: Employee Left Count
#
# Files expected next to app.py:
#   - employee_left_model.pkl
#   - messy_company_job_dataset_500_rows.csv
# =========================================================

st.set_page_config(
    page_title="PeoplePulse AI | Workforce Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "employee_left_model.pkl"
DATA_PATH = APP_DIR / "messy_company_job_dataset_500_rows.csv"

TARGET = "Employee Left Count"
NUM_FEATURES = ["No. of Current Employees", "Company Rating", "No. of Branches"]
FEATURES = [
    "Company Name", "Job Role", "Company Location", "Branch Locations",
    "Required Skills", "Allowances & Benefits", "Work From Home Opportunity",
    "No. of Current Employees", "Company Rating", "No. of Branches",
    "Experience Level", "Employment Type",
]
FILTER_COLS = {
    "Company": "Company Name",
    "Job role": "Job Role",
    "Location": "Location",
    "Experience": "Experience",
    "Employment type": "Employment Type",
    "Work arrangement": "Work Arrangement",
}

C_PURPLE, C_TEAL, C_AMBER, C_ROSE = "#7865ff", "#21b8b0", "#f5b84b", "#ff6f91"
PALETTE = [C_PURPLE, C_TEAL, C_AMBER, C_ROSE, "#5ab0ff", "#9be15d", "#c58bff", "#ff9d5c"]

# ------------------------- DESIGN -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp {
    background:
      radial-gradient(circle at 85% 0%, rgba(109,77,255,.16), transparent 28%),
      radial-gradient(circle at 0% 35%, rgba(0,210,190,.08), transparent 25%),
      #0b1020;
    color: #edf1ff;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111a31 0%, #101426 100%);
    border-right: 1px solid rgba(160,175,220,.12);
}
.block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1500px; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: #f4f6ff; }
.hero {
    padding: 26px 30px; border-radius: 22px;
    background: linear-gradient(115deg, #202c54 0%, #302568 54%, #124d5b 100%);
    border: 1px solid rgba(255,255,255,.13);
    box-shadow: 0 18px 50px rgba(0,0,0,.22); margin-bottom: 22px;
}
.hero-kicker { color:#9fece3; font-size:.78rem; font-weight:700; letter-spacing:2px; text-transform:uppercase; }
.hero h1 { font-size: clamp(2rem, 4vw, 3rem); margin: 8px 0 4px; }
.hero p { color:#d5dcf8; margin:0; font-size:1rem; }
.metric-card {
    background: linear-gradient(145deg, rgba(29,40,72,.96), rgba(19,27,49,.96));
    border: 1px solid rgba(164,181,230,.15);
    border-radius: 17px; padding: 18px 20px; min-height: 112px; margin-bottom: 10px;
}
.metric-label { color:#aab7d8; font-size:.76rem; text-transform:uppercase; letter-spacing:1px; }
.metric-value { color:#fff; font-family:'Space Grotesk'; font-size:1.8rem; font-weight:700; margin-top:7px; }
.metric-note { color:#83dfd4; font-size:.78rem; margin-top:3px; }
.panel {
    background: rgba(20,29,53,.82); border:1px solid rgba(164,181,230,.14);
    border-radius:18px; padding:18px 22px; margin: 8px 0 14px;
}
.insight { border-left: 4px solid #21b8b0; }
.insight.warn { border-left-color: #f5b84b; }
.insight.risk { border-left-color: #ff6f91; }
.insight h4 { margin: 4px 0 6px; font-family:'Space Grotesk'; color:#f4f6ff; }
.tag {
    display:inline-block; border:1px solid rgba(120,230,215,.35);
    background:rgba(48,190,170,.10); color:#9ceadd;
    padding:4px 10px; border-radius:30px; font-size:.72rem; font-weight:700; letter-spacing:.5px;
}
.small-muted { color:#aab7d0; font-size:.88rem; }
div.stButton > button, div.stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(90deg,#7865ff,#21b8b0); color:white; border:0;
    border-radius:11px; font-weight:700; padding:.65rem 1.2rem; min-height:2.7rem; width:100%;
}
div.stButton > button:hover, div.stDownloadButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover { border:1px solid #b9fff4; color:white; filter:brightness(1.08); }
div[data-testid="stForm"] { border:0; padding:0; }
hr { border-color:rgba(170,190,230,.15); }
</style>
""", unsafe_allow_html=True)


# ------------------------- SMALL HELPERS -------------------------
def plot(fig, key=None):
    """Plotly chart that works on old and new Streamlit versions."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8edff", family="DM Sans"),
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(170,190,230,.10)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(170,190,230,.10)", zeroline=False)
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def metric_card(label, value, note=""):
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
      <div class="metric-note">{note}</div>
    </div>""", unsafe_allow_html=True)


def insight_card(title, body, kind=""):
    st.markdown(f"""
    <div class="panel insight {kind}">
      <h4>{title}</h4>
      <div class="small-muted">{body}</div>
    </div>""", unsafe_allow_html=True)


def page_header(title, subtitle):
    st.markdown(f"## {title}")
    st.markdown(f'<p class="small-muted">{subtitle}</p>', unsafe_allow_html=True)


# ------------------------- DATA CLEANING -------------------------
CITY_ALIASES = {"trivandrum": "Thiruvananthapuram", "calicut": "Kozhikode", "thirissur": "Thrissur"}


def _canonical_labels(series: pd.Series) -> pd.Series:
    """Merge case/spacing variants ('KOCHI' vs 'Kochi') into the most common mixed-case form."""
    s = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    key = s.str.lower()
    canon = {}
    for k, group in s.groupby(key):
        mixed = group[(group != group.str.upper()) & (group != group.str.lower())]
        canon[k] = mixed.mode().iloc[0] if len(mixed) else group.iloc[0].title()
    return key.map(canon)


def _clean_location(value):
    if pd.isna(value):
        return "Unknown"
    parts = [p.strip() for p in str(value).split(",")]
    city = CITY_ALIASES.get(parts[0].lower(), parts[0].title())
    state = parts[1].title() if len(parts) > 1 else ""
    return f"{city}, {state}" if state else city


def _work_arrangement(value):
    if pd.isna(value):
        return "Not specified"
    v = str(value).strip().lower()
    if v.startswith("hybrid") or v == "sometimes":
        return "Hybrid"
    if v in {"office based", "on-site", "onsite"}:
        return "On-site"
    return "Remote / WFH"          # WFH, Work from home, Remote, yes, Y, WFH possible


def _experience(value):
    if pd.isna(value):
        return "Not specified"
    v = str(value).strip().replace("–", "-")
    return {"0-2 yrs": "0-2 years", "0-1 years": "0-1 years"}.get(v, v.title() if v.islower() else v)


def _employment(value):
    if pd.isna(value):
        return "Not specified"
    v = str(value).strip().lower()
    return "Full-time" if v in {"full time", "full-time"} else v.title()


def _to_number(series, pattern=r"(\d+\.?\d*)"):
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False).str.extract(pattern)[0],
                         errors="coerce")


@st.cache_data(show_spinner=False)
def load_raw(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str, encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def build_dashboard_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Cleaned dataset used for dashboards, filters and insights (keeps all 500 rows)."""
    d = raw.copy()
    d["Company Name"] = _canonical_labels(d["Company Name"])
    d["Job Role"] = _canonical_labels(d["Job Role"])
    d["Location"] = d["Company Location"].map(_clean_location)
    d["City"] = d["Location"].str.split(",").str[0]
    d["Work Arrangement"] = d["Work From Home Opportunity"].map(_work_arrangement)
    d["Experience"] = d["Experience Level"].map(_experience)
    d["Employment Type"] = d["Employment Type"].map(_employment)
    d["Employees"] = _to_number(d["No. of Current Employees"])
    d["Rating"] = _to_number(d["Company Rating"])
    d["Branches"] = _to_number(d["No. of Branches"])
    d["Employees Left"] = pd.to_numeric(d[TARGET], errors="coerce")
    d["Attrition Rate (%)"] = (d["Employees Left"] / d["Employees"] * 100).round(2)
    ben = d["Allowances & Benefits"].astype("string").str.lower().fillna("")
    d["Has Health Cover"] = ben.str.contains("insurance|health|medical|wellness")
    d["Has Learning Support"] = ben.str.contains("learning|certification")
    d["Has Flexibility Perk"] = ben.str.contains("flexible|wfh|internet")
    d["Required Skills"] = d["Required Skills"].astype("string").str.replace("|", ",", regex=False)
    return d


@st.cache_data(show_spinner=False)
def build_model_frame(raw: pd.DataFrame):
    """
    Re-creates EXACTLY the notebook preprocessing and 80/20 split (random_state=42),
    so the saved model is evaluated on the same held-out rows it never saw in training.
    Categorical values stay in their raw form because the pickled encoder was fitted on them.
    """
    d = raw.copy()
    for col in ["Branch Locations", "Company Started Date", "Required Skills",
                "Work From Home Opportunity", "Experience Level", "Employment Type"]:
        d[col] = d[col].fillna(d[col].mode())      # same behaviour as the notebook
    d[TARGET] = d[TARGET].fillna(d[TARGET].median())
    d = d.dropna()

    y = d[TARGET]
    X = d.drop(columns=[TARGET])
    X["No. of Current Employees"] = _to_number(X["No. of Current Employees"])
    X["Company Rating"] = _to_number(X["Company Rating"])
    X["No. of Branches"] = _to_number(X["No. of Branches"])
    X = X.drop(columns=["Salary Package", "Company Started Date", "Last Hiring Date"])
    return train_test_split(X, y, test_size=0.2, random_state=42)


# ------------------------- MODEL LOADING -------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def get_category_options(model):
    """Read the category vocabulary the fitted pipeline actually learned."""
    try:
        pre = model.named_steps["preprocessor"]
        encoder = pre.named_transformers_["cat"].named_steps["encoder"]
        cat_cols = pre.transformers_[1][2]
        return {c: sorted(str(v) for v in vals if pd.notna(v)) for c, vals in zip(cat_cols, encoder.categories_)}
    except Exception:
        return {}


def get_feature_importance(model) -> pd.DataFrame | None:
    """Per-feature and per-original-column importance. Returns None if unsupported."""
    try:
        reg = model.named_steps["regressor"]
        names = model.named_steps["preprocessor"].get_feature_names_out()
        imp = reg.feature_importances_
    except Exception:
        return None
    df = pd.DataFrame({"raw": names, "Importance": imp})
    df["Group"] = df["raw"].str.replace(r"^(num|cat)__", "", regex=True)
    df["Original column"] = df["Group"].apply(
        lambda n: next((c for c in FEATURES if n == c or n.startswith(c + "_")), n))
    df["Feature"] = df["Group"].str.replace("_", " = ", n=1, regex=False).str.strip()
    return df


model, model_error = None, ""
try:
    model = load_model()
except Exception as e:                                # noqa: BLE001
    model_error = str(e)

if model is None:
    st.error("The model could not be loaded. Keep `employee_left_model.pkl` in the same folder as `app.py`.")
    st.code(model_error)
    st.warning("The model was saved with scikit-learn 1.9.x. Install a matching version (see requirements.txt).")
    st.stop()

category_options = get_category_options(model)

# ------------------------- DATA LOADING -------------------------
raw_df = None
if DATA_PATH.exists():
    raw_df = load_raw(str(DATA_PATH))
else:
    st.warning("Dataset not found next to app.py. Upload `messy_company_job_dataset_500_rows.csv` to continue.")
    up = st.file_uploader("Upload dataset (CSV)", type="csv")
    if up is not None:
        raw_df = pd.read_csv(up, encoding="utf-8-sig")
if raw_df is None:
    st.stop()

data = build_dashboard_data(raw_df)
X_train, X_test, y_train, y_test = build_model_frame(raw_df)


# If the saved pickle is untrained or incompatible with this scikit-learn version,
# build a brand-new pipeline and fit it on the training split.
def build_fresh_pipeline():
    cat_cols = [c for c in FEATURES if c not in NUM_FEATURES]
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    return Pipeline([("preprocessor", pre),
                     ("regressor", DecisionTreeRegressor(max_depth=5, random_state=42))])


@st.cache_resource(show_spinner="Preparing model...")
def ensure_fitted(_model, _X, _y):
    try:
        check_is_fitted(_model)
        _model.predict(_X[FEATURES].head(2))      # make sure the pickle really works here
        return _model
    except Exception:                             # noqa: BLE001  (unfitted OR version-incompatible)
        return build_fresh_pipeline().fit(_X[FEATURES], _y)


model = ensure_fitted(model, X_train, y_train)
category_options = get_category_options(model)   # re-read now that the encoder is fitted

# ------------------------- SIDEBAR: NAV + FILTERS -------------------------
PAGES = [
    "1 · Executive Dashboard",
    "2 · Data Exploration",
    "3 · AI Prediction Studio",
    "4 · What-if Analysis",
    "5 · Smart HR Insights",
    "6 · Model Evaluation",
]

with st.sidebar:
    st.markdown("## 🧠 PeoplePulse AI")
    st.markdown('<span class="tag">WORKFORCE INTELLIGENCE</span>', unsafe_allow_html=True)
    st.write("")
    page = st.radio("NAVIGATION", PAGES)
    st.divider()

    st.markdown("**🎛️ INTERACTIVE FILTERS**")
    st.caption("Apply to the Dashboard, Data Exploration and HR Insights pages.")
    if st.button("Reset filters"):
        for k in FILTER_COLS:
            st.session_state[f"flt_{k}"] = []

    filtered = data.copy()
    for label, col in FILTER_COLS.items():
        opts = sorted(data[col].dropna().unique().tolist())
        chosen = st.multiselect(label, opts, key=f"flt_{label}", placeholder=f"All ({len(opts)})")
        if chosen:
            filtered = filtered[filtered[col].isin(chosen)]
    st.caption(f"**{len(filtered):,}** of {len(data):,} records match")

    st.divider()
    st.markdown("**MODEL INFORMATION**")
    st.caption("Algorithm · Decision Tree Regressor")
    st.caption("Target · Employee Left Count")
    st.caption(f"Input features · {len(FEATURES)}")

# ------------------------- HEADER -------------------------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">PEOPLE ANALYTICS • MACHINE LEARNING</div>
  <h1>PeoplePulse <span style="color:#8ce9df">AI</span></h1>
  <p>Explore workforce attrition, estimate employee left counts and turn the evidence into retention actions.</p>
</div>
""", unsafe_allow_html=True)

known = filtered.dropna(subset=["Employees Left"])        # rows where the left count is actually recorded


def rate_by(df, col, min_n=5):
    """Attrition rate (sum left / sum employees) per group, ignoring small groups."""
    g = df.dropna(subset=["Employees Left", "Employees"]).groupby(col).agg(
        Records=("Employees Left", "size"), Left=("Employees Left", "sum"),
        Employees=("Employees", "sum"), AvgLeft=("Employees Left", "mean"))
    g["Attrition Rate (%)"] = (g["Left"] / g["Employees"] * 100).round(1)
    g = g.drop(index=[i for i in ("Not specified", "Unknown") if i in g.index])   # blanks are not actionable groups
    return g[g["Records"] >= min_n].sort_values("Attrition Rate (%)", ascending=False)


# =========================================================
# 1. EXECUTIVE DASHBOARD
# =========================================================
if page == PAGES[0]:
    page_header("📊 Executive Dashboard", "A high-level view of the companies matching your filters.")
    if filtered.empty:
        st.warning("No records match the current filters.")
        st.stop()

    total_left = int(known["Employees Left"].sum())
    attr = (known["Employees Left"].sum() / known["Employees"].sum() * 100) if len(known) else 0
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1: metric_card("Total companies", f"{filtered['Company Name'].nunique():,}", f"{len(filtered):,} job records")
    with k2: metric_card("Employees left", f"{total_left:,}", f"from {len(known):,} records with data")
    with k3: metric_card("Avg company rating", f"{filtered['Rating'].mean():.2f} / 5", "mean across records")
    with k4: metric_card("Attrition rate", f"{attr:.1f}%", "left ÷ current employees")
    with k5: metric_card("Avg left per record", f"{known['Employees Left'].mean():,.0f}" if len(known) else "–", "typical company size of exit")

    if len(filtered) > len(known):
        st.caption(f"ℹ️ {len(filtered) - len(known)} records have no recorded Employee Left Count and are excluded from left-count totals.")

    c1, c2 = st.columns(2)
    with c1:
        g = known.groupby("Job Role")["Employees Left"].sum().sort_values().tail(12).reset_index()
        fig = px.bar(g, x="Employees Left", y="Job Role", orientation="h", title="Employees left by job role",
                     color="Employees Left", color_continuous_scale=["#2b3d78", C_TEAL])
        fig.update_layout(coloraxis_showscale=False, yaxis_title="")
        plot(fig, "dash_role")
    with c2:
        g = known.groupby("Location")["Employees Left"].sum().sort_values().tail(10).reset_index()
        fig = px.bar(g, x="Employees Left", y="Location", orientation="h", title="Top 10 locations by employees left",
                     color="Employees Left", color_continuous_scale=["#3a2d86", C_PURPLE])
        fig.update_layout(coloraxis_showscale=False, yaxis_title="")
        plot(fig, "dash_loc")

    c3, c4 = st.columns(2)
    with c3:
        g = known.groupby("Work Arrangement").agg(Left=("Employees Left", "sum"), Emp=("Employees", "sum")).reset_index()
        g["Attrition Rate (%)"] = (g["Left"] / g["Emp"] * 100).round(1)
        fig = px.bar(g, x="Work Arrangement", y="Attrition Rate (%)", text="Attrition Rate (%)",
                     title="Attrition rate by work arrangement", color="Work Arrangement",
                     color_discrete_sequence=PALETTE)
        fig.update_layout(showlegend=False, xaxis_title="")
        plot(fig, "dash_wa")
    with c4:
        fig = px.scatter(known, x="Rating", y="Attrition Rate (%)", color="Employment Type",
                         size="Employees", size_max=18, opacity=.75, hover_name="Company Name",
                         title="Company rating vs attrition rate", color_discrete_sequence=PALETTE)
        plot(fig, "dash_scatter")

# =========================================================
# 2. DATA EXPLORATION
# =========================================================
elif page == PAGES[1]:
    page_header("🔎 Data Exploration", "Explore distributions, relationships and the cleaned dataset.")
    if filtered.empty:
        st.warning("No records match the current filters.")
        st.stop()

    num_cols = ["Employees", "Rating", "Branches", "Employees Left", "Attrition Rate (%)"]
    cat_cols = ["Job Role", "Location", "City", "Experience", "Employment Type", "Work Arrangement"]
    t1, t2, t3, t4, t5, t6 = st.tabs(["Histograms", "Bar charts", "Donut charts", "Scatter plots",
                                       "Correlation heatmap", "Data preview & download"])

    with t1:
        a, b, c = st.columns([1, 1, 1])
        col = a.selectbox("Numeric column", num_cols, key="hist_col")
        bins = b.slider("Bins", 5, 60, 25, key="hist_bins")
        split = c.selectbox("Colour by", ["None"] + cat_cols, key="hist_color")
        fig = px.histogram(filtered.dropna(subset=[col]), x=col, nbins=bins,
                           color=None if split == "None" else split, marginal="box",
                           color_discrete_sequence=PALETTE, title=f"Distribution of {col}")
        plot(fig, "hist")

    with t2:
        a, b, c = st.columns(3)
        cat = a.selectbox("Category", cat_cols, key="bar_cat")
        metric = b.selectbox("Metric", num_cols, index=3, key="bar_metric")
        agg = c.selectbox("Aggregation", ["mean", "sum", "median", "count"], key="bar_agg")
        g = filtered.groupby(cat)[metric].agg(agg).sort_values(ascending=False).head(20).reset_index()
        fig = px.bar(g, x=cat, y=metric, color=metric, color_continuous_scale=["#2b3d78", C_TEAL],
                     title=f"{agg.title()} of {metric} by {cat}")
        fig.update_layout(coloraxis_showscale=False)
        plot(fig, "bar")

    with t3:
        a, b = st.columns(2)
        cat = a.selectbox("Category", cat_cols, index=4, key="donut_cat")
        by = b.selectbox("Slice size", ["Number of records", "Employees Left", "Employees"], key="donut_by")
        if by == "Number of records":
            g = filtered[cat].value_counts().reset_index()
            g.columns = [cat, "Value"]
        else:
            src = by if by == "Employees" else "Employees Left"
            g = filtered.groupby(cat)[src].sum().reset_index().rename(columns={src: "Value"})
        fig = px.pie(g, names=cat, values="Value", hole=.55, color_discrete_sequence=PALETTE,
                     title=f"{by} by {cat}")
        fig.update_traces(textinfo="percent+label")
        plot(fig, "donut")

    with t4:
        a, b, c, d = st.columns(4)
        x = a.selectbox("X axis", num_cols, index=0, key="sc_x")
        y = b.selectbox("Y axis", num_cols, index=3, key="sc_y")
        colr = c.selectbox("Colour", ["None"] + cat_cols, index=5, key="sc_c")
        size = d.selectbox("Bubble size", ["None"] + num_cols, key="sc_s")
        sub = filtered.dropna(subset=[x, y] + ([] if size == "None" else [size]))
        fig = px.scatter(sub, x=x, y=y, color=None if colr == "None" else colr,
                         size=None if size == "None" else size, size_max=20, opacity=.75,
                         hover_name="Company Name", color_discrete_sequence=PALETTE,
                         title=f"{y} vs {x}")
        plot(fig, "scatter")

    with t5:
        corr = filtered[num_cols].corr(numeric_only=True).round(2)
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        aspect="auto", title="Correlation heatmap (numeric fields)")
        plot(fig, "heatmap")
        st.caption("Values near +1 / −1 show strong positive / negative linear relationships. Correlation is not causation.")

    with t6:
        show_cols = ["Company Name", "Job Role", "Location", "Experience", "Employment Type", "Work Arrangement",
                     "Employees", "Rating", "Branches", "Employees Left", "Attrition Rate (%)",
                     "Required Skills", "Allowances & Benefits"]
        st.caption(f"Showing {len(filtered):,} cleaned records (filters applied).")
        show_df(filtered[show_cols], hide_index=True)
        st.download_button("⬇️ Download filtered data (CSV)", filtered[show_cols].to_csv(index=False).encode("utf-8"),
                           file_name="peoplepulse_filtered_data.csv", mime="text/csv")
        with st.expander("How the raw data was cleaned"):
            st.markdown("""
- Names, roles and locations: whitespace trimmed and case variants merged (e.g. `KOCHI, kerala` → `Kochi, Kerala`);
  city aliases unified (Trivandrum → Thiruvananthapuram, Calicut → Kozhikode, Thirissur → Thrissur).
- Work arrangement: WFH / Work from home / Remote / yes / Y → **Remote / WFH**; Hybrid variants and “sometimes” → **Hybrid**;
  Office based / On-site → **On-site**; blank → **Not specified**.
- Experience and employment type: spelling variants merged; blanks → **Not specified**.
- Employees, rating and branches parsed to numbers (`"5,496"`, `"2.8/5"`, `"16 branches"`).
- **Attrition rate** = Employees Left ÷ Current Employees × 100. Records with no recorded left count are left blank, not guessed.
""")

# =========================================================
# 3. AI PREDICTION STUDIO
# =========================================================
elif page == PAGES[2]:
    page_header("🎯 AI Prediction Studio", "Enter a company profile to estimate its employee left count.")


    def select_cat(label, key, widget_key):
        opts = category_options.get(key, [])
        return st.selectbox(label, opts, key=widget_key, format_func=lambda v: v.strip()) if opts \
            else st.text_input(label, key=widget_key)


    with st.form("prediction_form"):
        st.markdown("### 🏢 Company profile")
        a, b = st.columns(2)
        with a:
            company = select_cat("Company name", "Company Name", "p_company")
            role = select_cat("Job role", "Job Role", "p_role")
            location = select_cat("Company location", "Company Location", "p_loc")
            branches_loc = select_cat("Branch locations", "Branch Locations", "p_bloc")
            skills = select_cat("Required skills", "Required Skills", "p_skills")
            benefits = select_cat("Allowances & benefits", "Allowances & Benefits", "p_ben")
        with b:
            wfh = select_cat("Work from home opportunity", "Work From Home Opportunity", "p_wfh")
            exp = select_cat("Experience level", "Experience Level", "p_exp")
            emp_type = select_cat("Employment type", "Employment Type", "p_type")
            employees = st.number_input("Current employees", 1, 1_000_000, int(data["Employees"].median()), 100, key="p_emp")
            rating = st.number_input("Company rating (out of 5)", 0.0, 5.0, round(float(data["Rating"].median()), 1), 0.1, key="p_rate")
            n_branches = st.number_input("Number of branches", 1, 10_000, int(data["Branches"].median()), 1, key="p_br")
        submitted = st.form_submit_button("✨ Generate AI prediction")

    if submitted:
        row = pd.DataFrame([{
            "Company Name": company, "Job Role": role, "Company Location": location,
            "Branch Locations": branches_loc, "Required Skills": skills, "Allowances & Benefits": benefits,
            "Work From Home Opportunity": wfh, "No. of Current Employees": int(employees),
            "Company Rating": float(rating), "No. of Branches": int(n_branches),
            "Experience Level": exp, "Employment Type": emp_type}], columns=FEATURES)
        try:
            pred = max(0.0, float(model.predict(row)[0]))
            # Decision-tree leaf statistics give an honest sense of how uncertain the estimate is
            leaf = model.named_steps["regressor"].apply(model.named_steps["preprocessor"].transform(row))[0]
            tree = model.named_steps["regressor"].tree_
            st.session_state["prediction"] = dict(
                row=row, pred=pred, leaf_n=int(tree.n_node_samples[leaf]),
                leaf_std=float(np.sqrt(max(tree.impurity[leaf], 0))))
        except Exception as e:                        # noqa: BLE001
            st.error("Prediction failed. Check that the installed scikit-learn version matches the one used to save the model.")
            st.exception(e)

    res = st.session_state.get("prediction")
    if res:
        pred, row = res["pred"], res["row"]
        employees_now = float(row.loc[0, "No. of Current Employees"])
        st.success("Prediction generated.")
        c1, c2, c3 = st.columns(3)
        with c1: metric_card("Estimated employee left count", f"{round(pred):,}", "model estimate")
        with c2: metric_card("Implied attrition rate", f"{pred / employees_now * 100:.1f}%", "estimate ÷ current employees")
        with c3: metric_card("Estimate reliability", f"± {res['leaf_std']:,.0f}",
                             f"spread of {res['leaf_n']} similar training companies")
        if pred > employees_now:
            st.warning("The estimate exceeds the number of current employees, so treat it with caution.")

        st.markdown("### Prediction visualization")
        v1, v2 = st.columns(2)
        with v1:
            top = max(float(data["Employees Left"].max()), pred) * 1.05
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=round(pred),
                number={"font": {"color": "#9ceadd"}},
                title={"text": "Estimated employee left count"},
                gauge={"axis": {"range": [0, top]}, "bar": {"color": C_TEAL},
                       "steps": [{"range": [0, data["Employees Left"].quantile(.5)], "color": "rgba(120,101,255,.18)"},
                                 {"range": [data["Employees Left"].quantile(.5), data["Employees Left"].quantile(.8)], "color": "rgba(245,184,75,.18)"},
                                 {"range": [data["Employees Left"].quantile(.8), top], "color": "rgba(255,111,145,.20)"}]}))
            fig.update_layout(height=320)
            plot(fig, "pred_gauge")
            st.caption("Shaded bands: lower half, upper-middle and top 20% of left counts in the dataset.")
        with v2:
            same_exp = data.loc[data["Experience"] == _experience(row.loc[0, "Experience Level"]), "Employees Left"].mean()
            bench = pd.DataFrame({
                "Benchmark": ["This prediction", "Dataset median", "Dataset mean", "Same experience level (mean)"],
                "Employees left": [pred, data["Employees Left"].median(), data["Employees Left"].mean(), same_exp]})
            fig = px.bar(bench, x="Benchmark", y="Employees left", text_auto=",.0f", color="Benchmark",
                         color_discrete_sequence=[C_TEAL, "#4c5a8f", "#4c5a8f", "#4c5a8f"],
                         title="Prediction vs dataset benchmarks")
            fig.update_layout(showlegend=False, xaxis_title="", height=320)
            plot(fig, "pred_bench")

        st.markdown("### Input profile summary")
        summary = row.T.rename(columns={0: "Value"})
        summary["Value"] = summary["Value"].astype(str).str.strip()
        show_df(summary)
        st.caption("This is a model estimate, not a guaranteed outcome. Validate it against real HR records.")

# =========================================================
# 4. WHAT-IF ANALYSIS
# =========================================================
elif page == PAGES[3]:
    page_header("🧪 What-if Analysis", "Compare two company scenarios by changing rating, employees and branches.")

    with st.expander("Shared company details (same in both scenarios)", expanded=False):
        def sel(label, key):
            opts = category_options.get(key, [])
            return st.selectbox(label, opts, key=f"w_{key}", format_func=lambda v: v.strip())
        s1, s2, s3 = st.columns(3)
        with s1:
            w_company = sel("Company name", "Company Name"); w_role = sel("Job role", "Job Role")
            w_loc = sel("Company location", "Company Location")
        with s2:
            w_bloc = sel("Branch locations", "Branch Locations"); w_skills = sel("Required skills", "Required Skills")
            w_ben = sel("Allowances & benefits", "Allowances & Benefits")
        with s3:
            w_wfh = sel("Work from home", "Work From Home Opportunity"); w_exp = sel("Experience level", "Experience Level")
            w_type = sel("Employment type", "Employment Type")

    shared = {"Company Name": w_company, "Job Role": w_role, "Company Location": w_loc,
              "Branch Locations": w_bloc, "Required Skills": w_skills, "Allowances & Benefits": w_ben,
              "Work From Home Opportunity": w_wfh, "Experience Level": w_exp, "Employment Type": w_type}

    med_emp, med_rate, med_br = int(data["Employees"].median()), round(float(data["Rating"].median()), 1), int(data["Branches"].median())
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### 🅰️ Scenario A — baseline")
        a_emp = st.number_input("Employees", 1, 1_000_000, med_emp, 500, key="a_emp")
        a_rate = st.slider("Company rating", 0.0, 5.0, med_rate, 0.1, key="a_rate")
        a_br = st.number_input("Branches", 1, 10_000, med_br, 1, key="a_br")
    with col_b:
        st.markdown("### 🅱️ Scenario B — alternative")
        b_emp = st.number_input("Employees", 1, 1_000_000, int(med_emp * 1.5), 500, key="b_emp")
        b_rate = st.slider("Company rating", 0.0, 5.0, min(5.0, round(med_rate + 0.5, 1)), 0.1, key="b_rate")
        b_br = st.number_input("Branches", 1, 10_000, med_br + 5, 1, key="b_br")


    def predict_scenario(emp, rate, br):
        r = pd.DataFrame([{**shared, "No. of Current Employees": int(emp), "Company Rating": float(rate),
                           "No. of Branches": int(br)}], columns=FEATURES)
        return max(0.0, float(model.predict(r)[0]))


    try:
        pa, pb = predict_scenario(a_emp, a_rate, a_br), predict_scenario(b_emp, b_rate, b_br)
    except Exception as e:                            # noqa: BLE001
        st.error("Scenario prediction failed.")
        st.exception(e)
        st.stop()

    delta = pb - pa
    pct = (delta / pa * 100) if pa else float("nan")
    m1, m2, m3, m4 = st.columns(4)
    with m1: metric_card("Scenario A", f"{round(pa):,}", f"{pa / a_emp * 100:.1f}% of employees")
    with m2: metric_card("Scenario B", f"{round(pb):,}", f"{pb / b_emp * 100:.1f}% of employees")
    with m3: metric_card("Difference (B − A)", f"{delta:+,.0f}", "estimated employees left")
    with m4: metric_card("Change", "n/a" if np.isnan(pct) else f"{pct:+.1f}%", "relative to Scenario A")

    v1, v2 = st.columns(2)
    with v1:
        comp = pd.DataFrame({"Scenario": ["A · baseline", "B · alternative"], "Estimated employees left": [pa, pb]})
        fig = px.bar(comp, x="Scenario", y="Estimated employees left", text_auto=",.0f", color="Scenario",
                     color_discrete_sequence=[C_PURPLE, C_TEAL], title="Predicted employee left count")
        fig.update_layout(showlegend=False, xaxis_title="")
        plot(fig, "wi_bar")
    with v2:
        inputs = pd.DataFrame({"Input": ["Employees", "Rating", "Branches"] * 2,
                               "Scenario": ["A"] * 3 + ["B"] * 3,
                               "Value": [a_emp, a_rate, a_br, b_emp, b_rate, b_br]})
        show_df(inputs.pivot(index="Input", columns="Scenario", values="Value"))
        st.caption("Inputs differing between the two scenarios.")

    st.markdown("### Sensitivity — how the prediction responds to one input")
    var = st.radio("Vary", ["Employees", "Rating", "Branches"], horizontal=True, key="wi_var")
    rng = {"Employees": np.linspace(max(1, data["Employees"].min()), data["Employees"].max(), 60),
           "Rating": np.linspace(0, 5, 51), "Branches": np.linspace(1, data["Branches"].max(), 50)}[var]
    curves = []
    for name, (e, r, b) in {"A · baseline": (a_emp, a_rate, a_br), "B · alternative": (b_emp, b_rate, b_br)}.items():
        batch = pd.DataFrame([{**shared, "No. of Current Employees": v if var == "Employees" else e,
                               "Company Rating": v if var == "Rating" else r,
                               "No. of Branches": v if var == "Branches" else b} for v in rng], columns=FEATURES)
        curves.append(pd.DataFrame({var: rng, "Prediction": np.maximum(model.predict(batch), 0), "Scenario": name}))
    fig = px.line(pd.concat(curves), x=var, y="Prediction", color="Scenario", color_discrete_sequence=[C_PURPLE, C_TEAL],
                  title=f"Predicted left count as {var.lower()} changes")
    plot(fig, "wi_curve")

    fi = get_feature_importance(model)
    if fi is not None:
        by_col = fi.groupby("Original column")["Importance"].sum()
        rating_imp = float(by_col.get("Company Rating", 0))
        if rating_imp < 0.01:
            st.info(f"The trained decision tree barely uses **Company Rating** ({rating_imp * 100:.1f}% importance), so changing the "
                    "rating will move the prediction very little or not at all. Employees and branches drive the result.")
    st.caption("A what-if comparison shows how the model responds to different inputs. It does not prove that changing a factor will cause attrition to rise or fall. "
               "Decision trees give step-like (piecewise-constant) predictions, so small changes may not move the result.")

# =========================================================
# 5. SMART HR INSIGHTS
# =========================================================
elif page == PAGES[4]:
    page_header("💡 Smart HR Insights", "Insights are generated automatically from the filtered data. Groups with fewer than 5 records are ignored.")
    if len(known) < 20:
        st.warning("Too few records with a recorded left count for reliable insights. Widen the filters.")
        st.stop()

    overall = known["Employees Left"].sum() / known["Employees"].sum() * 100
    st.markdown("### Evidence-based observations")
    findings = []   # (dimension label, top group, bottom group)
    for label, col in [("job role", "Job Role"), ("location", "Location"), ("experience level", "Experience"),
                       ("employment type", "Employment Type"), ("work arrangement", "Work Arrangement")]:
        g = rate_by(known, col)
        if len(g) >= 2:
            findings.append((label, col, g.index[0], g.iloc[0], g.index[-1], g.iloc[-1]))

    shown = 0
    for label, col, hi, hi_row, lo, lo_row in findings:
        gap = hi_row["Attrition Rate (%)"] - lo_row["Attrition Rate (%)"]
        kind = "risk" if hi_row["Attrition Rate (%)"] > overall + 3 else "warn"
        insight_card(
            f"Highest attrition by {label}: {hi}",
            f"{hi} shows an attrition rate of <b>{hi_row['Attrition Rate (%)']:.1f}%</b> ({int(hi_row['Records'])} records) "
            f"versus the overall <b>{overall:.1f}%</b>. The lowest group, {lo}, is at <b>{lo_row['Attrition Rate (%)']:.1f}%</b> "
            f"({int(lo_row['Records'])} records) — a gap of {gap:.1f} points.", kind)
        shown += 1

    corr_r = known[["Rating", "Attrition Rate (%)"]].corr().iloc[0, 1]
    corr_b = known[["Branches", "Attrition Rate (%)"]].corr().iloc[0, 1]
    strength = lambda r: "weak" if abs(r) < .2 else "moderate" if abs(r) < .5 else "strong"
    insight_card("Company rating and attrition",
                 f"Correlation between company rating and attrition rate is <b>{corr_r:+.2f}</b> ({strength(corr_r)}). "
                 f"Branches vs attrition rate: <b>{corr_b:+.2f}</b> ({strength(corr_b)}). "
                 + ("Rating does not appear to explain attrition in this data." if abs(corr_r) < .2 else
                    "Rating moves with attrition in this data, but correlation is not proof of cause."))

    perk_rows = []
    for perk, lab in [("Has Health Cover", "health / insurance cover"), ("Has Learning Support", "learning / certification support"),
                      ("Has Flexibility Perk", "flexibility / WFH perks")]:
        w, wo = known[known[perk]], known[~known[perk]]
        if len(w) >= 5 and len(wo) >= 5:
            r1 = w["Employees Left"].sum() / w["Employees"].sum() * 100
            r2 = wo["Employees Left"].sum() / wo["Employees"].sum() * 100
            perk_rows.append((lab, r1, r2, len(w), len(wo)))
    if perk_rows:
        txt = "<br>".join(f"• Packages with <b>{l}</b>: {a:.1f}% attrition (n={n1}) vs {b:.1f}% without (n={n2})."
                          for l, a, b, n1, n2 in perk_rows)
        insight_card("Benefits and attrition", txt)

    st.markdown("### HR retention recommendations")
    recs = []
    wa = rate_by(known, "Work Arrangement")
    if len(wa) and wa.index[0] in ("On-site", "Not specified") and wa.iloc[0]["Attrition Rate (%)"] > overall:
        recs.append(("Review flexible-work options",
                     f"{wa.index[0]} roles show the highest attrition ({wa.iloc[0]['Attrition Rate (%)']:.1f}%). Pilot hybrid or flexible schedules where the work allows it."))
    ex = rate_by(known, "Experience")
    if len(ex):
        recs.append(("Strengthen early-career support",
                     f"The “{ex.index[0]}” group has the highest attrition ({ex.iloc[0]['Attrition Rate (%)']:.1f}%). Add structured onboarding, mentoring and a clear 6–12 month growth path."))
    rl = rate_by(known, "Job Role")
    if len(rl):
        recs.append((f"Run stay interviews for {rl.index[0]}",
                     f"This is the highest-attrition role ({rl.iloc[0]['Attrition Rate (%)']:.1f}%). Ask current employees what keeps them and what would make them leave."))
    lc = rate_by(known, "Location")
    if len(lc):
        recs.append((f"Look closely at {lc.index[0]}",
                     f"Highest-attrition location at {lc.iloc[0]['Attrition Rate (%)']:.1f}%. Compare pay, commute, management and local job-market competition against lower-attrition sites."))
    low_rating = known[known["Rating"] < 3.5]
    if len(low_rating) >= 5:
        r_low = low_rating["Employees Left"].sum() / low_rating["Employees"].sum() * 100
        recs.append(("Act on low-rated employers",
                     f"Companies rated below 3.5 ({len(low_rating)} records) show {r_low:.1f}% attrition. Review employee feedback, manager quality and workplace satisfaction."))
    recs.append(("Keep listening", "Run regular pulse surveys and exit interviews so these patterns can be tracked and validated with real HR records."))

    for i, (h, d) in enumerate(recs[:6], 1):
        st.markdown(f"""<div class="panel"><span class="tag">ACTION {i:02d}</span>
        <h4 style="margin:10px 0 5px">{h}</h4><div class="small-muted">{d}</div></div>""", unsafe_allow_html=True)
    st.caption("Observations describe patterns in this dataset; they are not causal findings. Small groups can swing widely.")

# =========================================================
# 6. MODEL EVALUATION
# =========================================================
elif page == PAGES[5]:
    page_header("📈 Model Evaluation", "How well does the saved model predict employee left count on data it has never seen?")

    def evaluate(Xs, ys):
        p = model.predict(Xs[FEATURES])
        return p, mean_absolute_error(ys, p), float(np.sqrt(mean_squared_error(ys, p))), r2_score(ys, p)

    p_test, mae, rmse, r2 = evaluate(X_test, y_test)
    p_train, mae_tr, rmse_tr, r2_tr = evaluate(X_train, y_train)

    m1, m2, m3, m4 = st.columns(4)
    with m1: metric_card("MAE", f"{mae:,.0f}", "average absolute error (test)")
    with m2: metric_card("RMSE", f"{rmse:,.0f}", "penalises large misses (test)")
    with m3: metric_card("R² score", f"{r2:.3f}", "test set")
    with m4: metric_card("Test rows", f"{len(y_test)}", f"trained on {len(y_train)} rows")

    if r2 < 0:
        st.error(f"**The model generalises poorly.** Test R² is {r2:.2f} (a value below 0 is worse than always predicting the average), "
                 f"while training R² is {r2_tr:.2f}. That gap is a sign of overfitting on a small dataset ({len(y_train) + len(y_test)} usable rows). "
                 "Use predictions as rough guidance only, and consider retraining with cleaned data and cross-validation.")
    elif r2 < 0.5:
        st.warning(f"Test R² of {r2:.2f} indicates limited predictive power. Use estimates as rough guidance only.")

    compare = pd.DataFrame({"Split": ["Train", "Test"], "MAE": [mae_tr, mae], "RMSE": [rmse_tr, rmse], "R²": [r2_tr, r2]})
    show_df(compare.style.format({"MAE": "{:,.0f}", "RMSE": "{:,.0f}", "R²": "{:.3f}"}), hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        which = st.radio("Dataset", ["Test (unseen)", "Train"], horizontal=True, key="ev_split")
        act, prd = (y_test, p_test) if which.startswith("Test") else (y_train, p_train)
        lim = float(max(act.max(), prd.max()))
        fig = px.scatter(x=act, y=prd, labels={"x": "Actual employee left count", "y": "Predicted"},
                         opacity=.8, color_discrete_sequence=[C_TEAL], title=f"Actual vs predicted ({which})")
        fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", name="Perfect prediction",
                                 line=dict(color=C_AMBER, dash="dash")))
        plot(fig, "ev_scatter")
        st.caption("Points on the dashed line are perfect predictions.")
    with c2:
        resid = pd.Series(np.asarray(act) - np.asarray(prd), name="Residual (actual − predicted)")
        fig = px.histogram(resid, nbins=25, color_discrete_sequence=[C_PURPLE], title="Prediction errors (residuals)")
        fig.update_layout(showlegend=False)
        plot(fig, "ev_resid")

    st.markdown("### Feature importance")
    fi = get_feature_importance(model)
    if fi is None:
        st.info("The trained model does not expose feature importances.")
    else:
        f1, f2 = st.columns(2)
        with f1:
            g = fi.groupby("Original column")["Importance"].sum().sort_values().reset_index()
            fig = px.bar(g, x="Importance", y="Original column", orientation="h",
                         color="Importance", color_continuous_scale=["#2b3d78", C_TEAL], title="Importance by input column")
            fig.update_layout(coloraxis_showscale=False, yaxis_title="")
            plot(fig, "fi_group")
        with f2:
            g = fi[fi["Importance"] > 0].sort_values("Importance").tail(12)
            g = g.assign(Feature=g["Feature"].str.strip().str.slice(0, 50))
            fig = px.bar(g, x="Importance", y="Feature", orientation="h",
                         color="Importance", color_continuous_scale=["#3a2d86", C_PURPLE], title="Top individual features")
            fig.update_layout(coloraxis_showscale=False, yaxis_title="")
            plot(fig, "fi_top")
        top = fi.groupby("Original column")["Importance"].sum().sort_values(ascending=False)
        st.caption(f"{top.index[0]} drives {top.iloc[0] * 100:.0f}% of the model's splits. "
                   "Importance shows what the model relied on, not what causes attrition.")

    reg = model.named_steps["regressor"]
    with st.expander("Model details"):
        st.write(f"- Algorithm: `{type(reg).__name__}` (max depth {reg.get_depth()}, {reg.get_n_leaves()} leaves)")
        st.write(f"- Input columns: {len(FEATURES)} → {len(model.named_steps['preprocessor'].get_feature_names_out())} features after one-hot encoding")
        st.write("- Evaluation split: 80/20, `random_state=42`, identical to the training notebook.")

# ------------------------- FOOTER -------------------------
st.divider()
st.markdown('<div style="text-align:center;color:#8290b2;font-size:.8rem;">PEOPLEPULSE AI · Workforce intelligence for people-first decisions<br>'
            'Predictions are estimates and should be validated with actual HR data.</div>', unsafe_allow_html=True)