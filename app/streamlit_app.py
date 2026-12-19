"""Pune Property Intelligence - Streamlit dashboard.

Run from the project root:   streamlit run app/streamlit_app.py

The model, feature engineering, dataset and src/predict.py are used exactly as
they are; this file only presents them. Every number shown comes from
models/metrics.json, reports/*.csv or data/pune_listings_clean.csv.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predict import format_inr, load_artifacts, predict_price  # noqa: E402

st.set_page_config(
    page_title="Pune Property Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MIN_LISTINGS = 5  # minimum listings for a locality to appear in rankings

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{
  --bg:#0A101C; --surface:#111A2B; --surface2:#16213A; --line:#22304D;
  --text:#E6EBF5; --muted:#8C99B6; --faint:#5F6C8A;
  --accent:#5B8CFF; --accent2:#22D3EE; --gold:#E8C37A; --good:#34D399;
}
html, body, [class*="css"], .stApp{font-family:'Inter',-apple-system,'Segoe UI',Roboto,sans-serif;}
.stApp{
  background:
    radial-gradient(1100px 520px at 12% -8%, rgba(91,140,255,.16), transparent 60%),
    radial-gradient(900px 480px at 100% 0%, rgba(34,211,238,.08), transparent 55%),
    var(--bg);
}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu, footer{visibility:hidden;}
.block-container{padding-top:2rem; padding-bottom:3rem; max-width:1280px;}

/* ---------- hero ---------- */
.hero{display:flex; align-items:center; justify-content:space-between; gap:24px; flex-wrap:wrap;
  padding:28px 32px; border-radius:20px; border:1px solid var(--line);
  background:linear-gradient(135deg, rgba(22,33,58,.92), rgba(15,23,40,.92));
  box-shadow:0 20px 50px rgba(0,0,0,.35); animation:fadeUp .6s ease both;}
.brand{display:flex; align-items:center; gap:18px;}
.logo{width:52px; height:52px; border-radius:14px; display:grid; place-items:center; font-size:26px;
  background:linear-gradient(135deg,var(--accent),var(--accent2)); box-shadow:0 8px 24px rgba(91,140,255,.45);}
.hero h1{margin:0; font-size:1.85rem; font-weight:800; letter-spacing:-.02em; color:var(--text); padding:0;}
.hero p{margin:4px 0 0; color:var(--muted); font-size:.95rem;}
.pills{display:flex; gap:8px; flex-wrap:wrap;}
.pill{padding:6px 12px; border-radius:999px; font-size:.75rem; font-weight:600; letter-spacing:.02em;
  color:var(--muted); border:1px solid var(--line); background:rgba(255,255,255,.03);}
.pill.live{color:var(--good); border-color:rgba(52,211,153,.35); background:rgba(52,211,153,.08);}

/* ---------- KPI cards ---------- */
.kpis{display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:16px; margin:20px 0 8px;}
.kpi{padding:18px 20px; border-radius:16px; border:1px solid var(--line); background:var(--surface);
  transition:transform .25s ease, border-color .25s ease, box-shadow .25s ease; animation:fadeUp .6s ease both;}
.kpi:hover{transform:translateY(-3px); border-color:rgba(91,140,255,.55); box-shadow:0 12px 28px rgba(0,0,0,.35);}
.kpi .label{font-size:.72rem; text-transform:uppercase; letter-spacing:.09em; color:var(--faint); font-weight:600;}
.kpi .value{font-size:1.9rem; font-weight:800; letter-spacing:-.02em; color:var(--text); margin-top:6px; line-height:1.1;}
.kpi .sub{font-size:.8rem; color:var(--muted); margin-top:6px;}
.kpi .base{font-size:.72rem; color:var(--faint); margin-top:8px; padding-top:8px; border-top:1px dashed var(--line);}

/* ---------- section titles ---------- */
.eyebrow{font-size:.72rem; text-transform:uppercase; letter-spacing:.12em; color:var(--accent2); font-weight:700; margin:6px 0 2px;}
.h2{font-size:1.25rem; font-weight:700; color:var(--text); letter-spacing:-.01em; margin:0 0 4px;}
.lede{color:var(--muted); font-size:.9rem; margin:0 0 14px; line-height:1.55;}
.fieldgroup{font-size:.72rem; text-transform:uppercase; letter-spacing:.1em; color:var(--faint); font-weight:700; margin:14px 0 2px;}

/* ---------- result card ---------- */
.result{padding:26px; border-radius:20px; border:1px solid rgba(91,140,255,.35);
  background:linear-gradient(160deg, rgba(27,42,76,.95), rgba(15,23,40,.97));
  box-shadow:0 24px 60px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.05); animation:fadeUp .5s ease both;}
.result .tag{font-size:.72rem; text-transform:uppercase; letter-spacing:.12em; color:var(--muted); font-weight:700;}
.result .price{font-size:3rem; font-weight:800; letter-spacing:-.03em; line-height:1.05; margin:8px 0 2px;
  background:linear-gradient(90deg,var(--gold),#fff3d1); -webkit-background-clip:text; background-clip:text; color:transparent;}
.result .where{color:var(--muted); font-size:.85rem;}
.gauge{margin:26px 0 8px;}
.gauge .track{position:relative; height:10px; border-radius:99px; background:rgba(255,255,255,.07);}
.gauge .band{position:absolute; top:0; bottom:0; border-radius:99px;
  background:linear-gradient(90deg,rgba(91,140,255,.55),rgba(34,211,238,.55)); animation:grow .9s ease both; transform-origin:left;}
.gauge .mark{position:absolute; top:-5px; width:4px; height:20px; border-radius:3px; background:var(--gold);
  box-shadow:0 0 0 4px rgba(232,195,122,.18);}
.gauge .ends{display:flex; justify-content:space-between; margin-top:12px; font-size:.8rem; color:var(--muted);}
.gauge .ends b{color:var(--text); font-weight:700;}
.mini{display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:20px;}
.mini div{padding:12px 14px; border-radius:12px; background:rgba(255,255,255,.04); border:1px solid var(--line);}
.mini span{display:block; font-size:.7rem; text-transform:uppercase; letter-spacing:.08em; color:var(--faint); font-weight:600;}
.mini b{display:block; font-size:1.15rem; color:var(--text); margin-top:4px; font-weight:700;}
.mini small{color:var(--muted); font-size:.74rem;}
.fine{font-size:.76rem; color:var(--faint); margin-top:16px; line-height:1.5;}

/* ---------- bar lists ---------- */
.bars{display:flex; flex-direction:column; gap:10px;}
.barrow{display:grid; grid-template-columns:minmax(110px,170px) 1fr minmax(70px,auto); align-items:center; gap:14px;}
.barrow .name{font-size:.86rem; color:var(--text); font-weight:500; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.barrow .name small{color:var(--faint); font-weight:500;}
.barrow .rail{height:10px; border-radius:99px; background:rgba(255,255,255,.06); overflow:hidden;}
.barrow .fill{height:100%; border-radius:99px; background:linear-gradient(90deg,var(--accent),var(--accent2)); animation:grow .8s ease both; transform-origin:left;}
.barrow.hl .fill{background:linear-gradient(90deg,var(--gold),#f6dca5);}
.barrow .val{font-size:.84rem; color:var(--muted); text-align:right; font-variant-numeric:tabular-nums;}

/* ---------- table ---------- */
table.t{width:100%; border-collapse:collapse; font-size:.86rem;}
table.t th{text-align:left; font-size:.7rem; text-transform:uppercase; letter-spacing:.08em; color:var(--faint); font-weight:600; padding:8px 10px; border-bottom:1px solid var(--line);}
table.t td{padding:10px; color:var(--text); border-bottom:1px solid rgba(34,48,77,.6);}
table.t tr:hover td{background:rgba(255,255,255,.025);}

/* ---------- limitations ---------- */
.lim{display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:16px;}
.limcard{padding:18px 20px; border-radius:16px; border:1px solid var(--line); background:var(--surface); transition:border-color .25s ease, transform .25s ease;}
.limcard:hover{border-color:rgba(232,195,122,.5); transform:translateY(-2px);}
.limcard .n{font-size:.72rem; color:var(--gold); font-weight:800; letter-spacing:.1em;}
.limcard h4{margin:6px 0 6px; font-size:1rem; color:var(--text); font-weight:700; padding:0;}
.limcard p{margin:0; color:var(--muted); font-size:.86rem; line-height:1.55;}
.note{padding:14px 18px; border-radius:14px; border:1px solid rgba(232,195,122,.3); background:rgba(232,195,122,.06);
  color:#E9D9B3; font-size:.85rem; line-height:1.55;}

/* ---------- streamlit widgets ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:18px !important; border-color:var(--line) !important; background:rgba(17,26,43,.72);}
.stTabs [data-baseweb="tab-list"]{gap:6px; border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{height:46px; padding:0 18px; border-radius:10px 10px 0 0; color:var(--muted); font-weight:600; transition:color .2s ease, background .2s ease;}
.stTabs [data-baseweb="tab"]:hover{color:var(--text); background:rgba(255,255,255,.03);}
.stTabs [aria-selected="true"]{color:var(--text) !important;}
.stTabs [data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--accent),var(--accent2)) !important; height:3px;}
label, .stSelectbox label, .stNumberInput label{font-size:.82rem !important; color:var(--muted) !important; font-weight:500 !important;}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, .stNumberInput input{background:var(--surface2) !important; border-color:var(--line) !important; border-radius:10px !important;}
div[data-baseweb="select"] > div:hover, div[data-baseweb="input"] > div:hover{border-color:var(--accent) !important;}
.stMarkdown img, [data-testid="stImage"] img{border-radius:14px;}

@keyframes fadeUp{from{opacity:0; transform:translateY(10px);} to{opacity:1; transform:none;}}
@keyframes grow{from{transform:scaleX(0);} to{transform:scaleX(1);}}
@media (max-width:640px){
  .hero{padding:20px;} .hero h1{font-size:1.45rem;} .result .price{font-size:2.4rem;}
  .barrow{grid-template-columns:minmax(90px,120px) 1fr auto; gap:10px;}
}
@media (prefers-reduced-motion:reduce){ *{animation:none !important; transition:none !important;} }
</style>
"""


def _h(*parts: str) -> str:
    """Join HTML fragments with no stray whitespace (Markdown would treat
    indented lines as code blocks)."""
    return "".join(p.strip() for p in parts)


def f2(x: float) -> str:
    """Two decimals without a negative zero ('-0.00')."""
    t = f"{x:.2f}"
    return "0.00" if t == "-0.00" else t


def esc(x) -> str:
    return html.escape(str(x))


# --------------------------------------------------------------------------- #
# HTML component builders (pure functions)
# --------------------------------------------------------------------------- #
def kpi_card(label: str, value: str, sub: str = "", base: str = "") -> str:
    return _h(
        '<div class="kpi">',
        f'<div class="label">{esc(label)}</div>',
        f'<div class="value">{esc(value)}</div>',
        f'<div class="sub">{esc(sub)}</div>' if sub else "",
        f'<div class="base">{esc(base)}</div>' if base else "",
        "</div>",
    )


def section(eyebrow: str, title: str, lede: str = "") -> str:
    return _h(
        f'<div class="eyebrow">{esc(eyebrow)}</div>',
        f'<div class="h2">{esc(title)}</div>',
        f'<p class="lede">{esc(lede)}</p>' if lede else "",
    )


def bar_list(rows: list[tuple[str, float, str, str]], highlight: str | None = None) -> str:
    """rows = (label, bar_value, value_text, sub_label). Widths are relative to the max."""
    top = max((r[1] for r in rows), default=0) or 1
    out = ['<div class="bars">']
    for label, v, text, sub in rows:
        width = max(2.0, 100.0 * max(v, 0) / top)
        cls = "barrow hl" if highlight and label == highlight else "barrow"
        small = f" <small>{esc(sub)}</small>" if sub else ""
        out.append(
            f'<div class="{cls}"><div class="name">{esc(label)}{small}</div>'
            f'<div class="rail"><div class="fill" style="width:{width:.1f}%"></div></div>'
            f'<div class="val">{esc(text)}</div></div>'
        )
    out.append("</div>")
    return "".join(out)


def range_gauge(low: float, est: float, high: float) -> str:
    lo_axis, hi_axis = low * 0.8, high * 1.2
    span = hi_axis - lo_axis

    def pos(x: float) -> float:
        return 100.0 * (x - lo_axis) / span

    return _h(
        '<div class="gauge"><div class="track">',
        f'<div class="band" style="left:{pos(low):.1f}%; width:{pos(high) - pos(low):.1f}%"></div>',
        f'<div class="mark" style="left:calc({pos(est):.1f}% - 2px)"></div>',
        "</div>",
        f'<div class="ends"><span>Low <b>{esc(format_inr(low))}</b></span>',
        f'<span>High <b>{esc(format_inr(high))}</b></span></div></div>',
    )


def result_card(res: dict, carpet_area: float, locality: str, bhk: int, ptype: str,
                loc_stats: dict | None, meta: dict) -> str:
    est, low, high = res["estimate"], res["low"], res["high"]
    psf = est * 1e5 / carpet_area
    psf_lo, psf_hi = low * 1e5 / carpet_area, high * 1e5 / carpet_area
    dn = round((1 - meta["interval"]["low_factor"]) * 100)
    up = round((meta["interval"]["high_factor"] - 1) * 100)

    if loc_stats:
        comp = _h(
            f'<span>{esc(locality)} median listing</span>',
            f'<b>{esc(format_inr(loc_stats["median_price"]))}</b>',
            f'<small>{loc_stats["count"]} listings in dataset</small>',
        )
    else:
        comp = _h("<span>Locality benchmark</span>", "<b>n/a</b>", "<small>no listing data</small>")

    return _h(
        '<div class="result">',
        '<div class="tag">Estimated asking price</div>',
        f'<div class="price">{esc(format_inr(est))}</div>',
        f'<div class="where">{bhk} BHK {esc(ptype)} &middot; {esc(locality)} &middot; {carpet_area:,.0f} sq ft carpet</div>',
        range_gauge(low, est, high),
        f'<div class="where">Approximate 80% range &nbsp;<b style="color:#E6EBF5">{esc(format_inr(low))} &ndash; {esc(format_inr(high))}</b></div>',
        '<div class="mini">',
        f'<div><span>Price / sq ft (carpet)</span><b>&#8377;{psf:,.0f}</b><small>range &#8377;{psf_lo:,.0f} &ndash; &#8377;{psf_hi:,.0f}</small></div>',
        f'<div>{comp}</div>',
        "</div>",
        f'<div class="fine">The range runs from about {dn}% below to {up}% above the point estimate. '
        f'It comes from the spread of the model&rsquo;s errors on {meta["n_test"]} held-out listings '
        "(10th to 90th percentile). It is an empirical guide, not a guarantee.</div>",
        "</div>",
    )


# --------------------------------------------------------------------------- #
# Data loading (read-only)
# --------------------------------------------------------------------------- #
@st.cache_resource
def get_model():
    return load_artifacts()


@st.cache_data
def load_listings() -> pd.DataFrame | None:
    path = ROOT / "data" / "pune_listings_clean.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_csv(name: str) -> pd.DataFrame | None:
    path = ROOT / "reports" / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def locality_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["psf"] = d["price_lakh"] * 1e5 / d["carpet_area"]
    g = d.groupby("locality").agg(
        count=("price_lakh", "size"),
        median_price=("price_lakh", "median"),
        median_psf=("psf", "median"),
        median_area=("carpet_area", "median"),
    )
    return g.sort_values("count", ascending=False)


FEATURE_LABELS = {
    "bhk": "BHK (bedrooms)", "locality": "Locality", "area_per_bhk": "Area per bedroom",
    "property_type": "Property type", "bathrooms": "Bathrooms", "carpet_area": "Carpet area",
    "total_floors": "Building height", "years_to_possession": "Years to possession",
    "near_pool": "Pool view", "bath_per_bhk": "Bathrooms per bedroom", "facing": "Facing",
    "floor_no": "Floor number", "floor_ratio": "Relative floor position",
    "covered_parking": "Covered parking", "open_parking": "Open parking", "balconies": "Balconies",
    "near_park": "Park view", "near_main_road": "Main road", "furnishing": "Furnishing",
    "transaction": "Transaction type", "ownership": "Ownership",
    "under_construction": "Under construction",
}

# --------------------------------------------------------------------------- #
# Load everything
# --------------------------------------------------------------------------- #
model, meta = get_model()
hold, base = meta["holdout"], meta["baseline_holdout"]
listings = load_listings()
loc_tbl = locality_table(listings) if listings is not None else None
n_localities = len(meta["localities"])

st.markdown(CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown(
    _h(
        '<div class="hero"><div class="brand"><div class="logo">&#127961;&#65039;</div><div>',
        "<h1>Pune Property Intelligence</h1>",
        "<p>Machine-learning price estimates and locality analytics for Pune residential listings</p>",
        "</div></div>",
        '<div class="pills">',
        '<span class="pill live">&#9679; Model ready</span>',
        f'<span class="pill">{esc(meta["best_model"])}</span>',
        f'<span class="pill">{meta["n_rows"]} listings</span>',
        "</div></div>",
    ),
    unsafe_allow_html=True,
)
st.markdown(
    _h(
        '<div class="kpis">',
        kpi_card("Listings analysed", f'{meta["n_rows"]:,}',
                 f'{meta["n_train"]} train / {meta["n_test"]} held-out'),
        kpi_card("Localities covered", f"{n_localities}", "with 3+ listings each"),
        kpi_card("Model accuracy (R²)", f'{hold["R2"]:.2f}', "on unseen listings",
                 f'Median-price baseline: {f2(base["R2"])}'),
        kpi_card("Typical error", f'{hold["MAPE_pct"]:.0f}%', f'mean abs. error ₹{hold["MAE_lakh"]:.0f} lakh',
                 f'Median-price baseline: {base["MAPE_pct"]:.0f}%'),
        "</div>",
    ),
    unsafe_allow_html=True,
)
st.write("")

tab_val, tab_loc, tab_perf, tab_lim = st.tabs(
    ["💎  Valuation", "📍  Locality insights", "📊  Model performance", "⚠️  Limitations"]
)

# --------------------------------------------------------------------------- #
# Tab 1 - Valuation
# --------------------------------------------------------------------------- #
with tab_val:
    st.markdown(
        section("Price estimator", "Value a property",
                "Enter the property details. The estimate updates instantly."),
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        with st.container(border=True):
            localities = sorted(meta["localities"])
            st.markdown('<div class="fieldgroup">Location &amp; type</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            locality = c1.selectbox(
                "Locality", localities,
                index=localities.index("Kharadi") if "Kharadi" in localities else 0, key="loc")
            property_type = c2.selectbox(
                "Property type", ["Apartment", "Villa", "House", "Penthouse", "Builder Floor"], key="ptype")
            bhk = c3.selectbox("BHK", [1, 2, 3, 4], index=1, key="bhk")

            st.markdown('<div class="fieldgroup">Size &amp; layout</div>', unsafe_allow_html=True)
            default_area = int(meta["ranges"]["median_carpet_area_by_bhk"].get(str(float(bhk)), 1000))
            c1, c2, c3 = st.columns(3)
            carpet_area = c1.number_input("Carpet area (sq ft)", 250, 8000, default_area, step=25,
                                          key=f"area_{bhk}")
            bathrooms = c2.number_input("Bathrooms", 1, 8, min(bhk, 8), key=f"bath_{bhk}")
            balconies = c3.number_input("Balconies", 0, 6, 2, key="balc")

            st.markdown('<div class="fieldgroup">Building &amp; possession</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            total_floors = c1.number_input("Total floors in building", 1, 50, 12, key="tfl")
            floor_no = c2.number_input("Floor number", 0, 50, 5, key="fl")
            years = c3.number_input("Years to possession (0 = ready)", 0, 8, 0, key="yrs")

            st.markdown('<div class="fieldgroup">Parking &amp; terms</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            covered = c1.number_input("Covered parking", 0, 4, 1, key="cov")
            opened = c2.number_input("Open parking", 0, 4, 0, key="opn")
            furnishing = c3.selectbox("Furnishing", ["Unfurnished", "Semi-Furnished", "Furnished"], key="furn")
            c1, c2, c3 = st.columns(3)
            transaction = c1.selectbox("Transaction", ["Resale", "New Property"], key="trans")
            ownership = c2.selectbox(
                "Ownership", ["Freehold", "Co-operative Society", "Leasehold", "Unknown"], key="own")
            facing = c3.selectbox(
                "Facing", ["East", "West", "North", "North-East", "South", "South-East",
                           "North-West", "South-West", "Unknown"], key="face")

            st.markdown('<div class="fieldgroup">Surroundings</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            near_park = c1.checkbox("Garden / park view", value=True, key="park")
            near_pool = c2.checkbox("Pool view", key="pool")
            near_road = c3.checkbox("Main road facing", value=True, key="road")

    with right:
        if floor_no > total_floors:
            st.warning("Floor number cannot be higher than the total floors in the building.")
        else:
            res = predict_price(
                model, meta, bhk=bhk, carpet_area=carpet_area, bathrooms=bathrooms,
                balconies=balconies, floor_no=floor_no, total_floors=total_floors,
                covered_parking=covered, open_parking=opened, years_to_possession=years,
                near_park=near_park, near_pool=near_pool, near_main_road=near_road,
                locality=locality, property_type=property_type, furnishing=furnishing,
                transaction=transaction, ownership=ownership, facing=facing.replace(" ", ""),
            )
            stats = None
            if loc_tbl is not None and locality in loc_tbl.index:
                row = loc_tbl.loc[locality]
                stats = {"count": int(row["count"]), "median_price": float(row["median_price"])}
            st.markdown(
                result_card(res, carpet_area, locality, bhk, property_type, stats, meta),
                unsafe_allow_html=True,
            )

# --------------------------------------------------------------------------- #
# Tab 2 - Locality insights
# --------------------------------------------------------------------------- #
with tab_loc:
    st.markdown(
        section("Market view", "Pune locality insights",
                f"Computed from the {meta['n_rows']} listings the model was trained on. "
                f"Rankings include localities with at least {MIN_LISTINGS} listings; medians from small "
                "samples can move a lot."),
        unsafe_allow_html=True,
    )
    if loc_tbl is None:
        st.info("Listing data file not found (data/pune_listings_clean.csv).")
    else:
        ranked = loc_tbl[loc_tbl["count"] >= MIN_LISTINGS]
        c1, c2 = st.columns([2, 1])
        metric = c1.radio(
            "Rank localities by",
            ["Median price", "Median price per sq ft", "Number of listings"],
            horizontal=True, key="loc_metric")
        if len(ranked) > 5:
            top_n = c2.slider("Localities shown", 5, min(25, len(ranked)), min(12, len(ranked)), key="topn")
        else:
            top_n = len(ranked)

        if metric == "Median price":
            col, fmt = "median_price", lambda v: format_inr(v)
        elif metric == "Median price per sq ft":
            col, fmt = "median_psf", lambda v: f"₹{v:,.0f}"
        else:
            col, fmt = "count", lambda v: f"{int(v)}"
        view = ranked.dropna(subset=[col]).sort_values(col, ascending=False).head(top_n)
        rows = [(name, float(r[col]), fmt(r[col]), f"· {int(r['count'])} listings" if col != "count" else "")
                for name, r in view.iterrows()]
        a, b = st.columns([1.5, 1], gap="large")
        with a:
            with st.container(border=True):
                st.markdown(bar_list(rows, highlight=locality),
                            unsafe_allow_html=True)
                if col == "median_psf":
                    st.caption("Price per sq ft = listing price divided by carpet area, for listings that report "
                               "carpet area.")
        with b:
            with st.container(border=True):
                st.markdown('<div class="fieldgroup" style="margin-top:0">Locality deep-dive</div>',
                            unsafe_allow_html=True)
                options = sorted(meta["localities"])
                pick = st.selectbox("Choose a locality", options,
                                    index=options.index(locality) if locality in options else 0, key="deep")
                if pick in loc_tbl.index:
                    r = loc_tbl.loc[pick]
                    st.markdown(
                        _h('<div class="mini">',
                           f'<div><span>Listings</span><b>{int(r["count"])}</b></div>',
                           f'<div><span>Median price</span><b>{esc(format_inr(r["median_price"]))}</b></div>',
                           f'<div><span>Median ₹ / sq ft</span><b>{"₹{:,.0f}".format(r["median_psf"]) if pd.notna(r["median_psf"]) else "n/a"}</b></div>',
                           f'<div><span>Median carpet area</span><b>{"{:,.0f} sq ft".format(r["median_area"]) if pd.notna(r["median_area"]) else "n/a"}</b></div>',
                           "</div>"),
                        unsafe_allow_html=True)
                    if r["count"] < MIN_LISTINGS:
                        st.caption(f"Only {int(r['count'])} listings here, so treat these medians with caution.")
                    sub = listings[listings["locality"] == pick]
                    by_bhk = sub.groupby("bhk")["price_lakh"].agg(["size", "median"]).sort_index()
                    trs = "".join(
                        f"<tr><td>{int(k)} BHK</td><td>{int(v['size'])}</td><td>{esc(format_inr(v['median']))}</td></tr>"
                        for k, v in by_bhk.iterrows())
                    st.markdown(
                        _h('<div class="fieldgroup">By configuration</div>',
                           '<table class="t"><tr><th>Type</th><th>Listings</th><th>Median price</th></tr>',
                           trs, "</table>"),
                        unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Tab 3 - Model performance
# --------------------------------------------------------------------------- #
with tab_perf:
    st.markdown(
        section("Model quality", "How reliable are the estimates?",
                f"Scores below are measured on {meta['n_test']} listings that were never used for training "
                f"or tuning. The model is {meta['best_model']}, selected from four candidates by 5-fold "
                "cross-validation."),
        unsafe_allow_html=True,
    )
    st.markdown(
        _h('<div class="kpis">',
           kpi_card("R² (price)", f'{hold["R2"]:.2f}', "share of price variation explained",
                    f'Baseline: {f2(base["R2"])}'),
           kpi_card("R² (log price)", f'{hold["R2_log"]:.2f}', "accuracy in relative terms",
                    f'Baseline: {f2(base["R2_log"])}'),
           kpi_card("Mean abs. error", f'₹{hold["MAE_lakh"]:.0f} L', "average miss per listing",
                    f'Baseline: ₹{base["MAE_lakh"]:.0f} L'),
           kpi_card("RMSE", f'₹{hold["RMSE_lakh"]:.0f} L', "penalises large misses",
                    f'Baseline: ₹{base["RMSE_lakh"]:.0f} L'),
           kpi_card("Mean % error", f'{hold["MAPE_pct"]:.0f}%', "average relative miss",
                    f'Baseline: {base["MAPE_pct"]:.0f}%'),
           "</div>"),
        unsafe_allow_html=True,
    )
    st.write("")
    a, b = st.columns(2, gap="large")
    with a:
        with st.container(border=True):
            st.markdown(section("Model selection", "Cross-validated R² by model"), unsafe_allow_html=True)
            comp = load_csv("model_comparison.csv")
            if comp is not None:
                comp = comp.sort_values("CV R2 (mean)", ascending=False)
                rows = [(r["Model"], max(float(r["CV R2 (mean)"]), 0.0), f2(float(r["CV R2 (mean)"])), "")
                        for _, r in comp.iterrows()]
                st.markdown(bar_list(rows, highlight=meta["best_model"]), unsafe_allow_html=True)
                st.caption("The gold bar is the model family that was tuned and deployed. "
                           "Negative scores (the baseline) are drawn as empty bars.")
            else:
                st.info("reports/model_comparison.csv not found.")
    with b:
        with st.container(border=True):
            st.markdown(section("Explainability", "What drives the price?"), unsafe_allow_html=True)
            imp = load_csv("feature_importance.csv")
            if imp is not None:
                imp = imp.sort_values("importance", ascending=False).head(8)
                rows = [(FEATURE_LABELS.get(r["feature"], r["feature"]), max(float(r["importance"]), 0.0),
                         f'{r["importance"]:.3f}', "") for _, r in imp.iterrows()]
                st.markdown(bar_list(rows), unsafe_allow_html=True)
                st.caption("Permutation importance: the drop in R² when a feature is shuffled. Related features "
                           "(such as BHK and carpet area) share credit, so individual values understate them.")
            else:
                st.info("reports/feature_importance.csv not found.")

    fig_path = ROOT / "reports" / "figures" / "06_actual_vs_predicted.png"
    if fig_path.exists():
        with st.container(border=True):
            st.markdown(section("Diagnostics", "Actual vs predicted on held-out listings",
                                "Points near the dashed line are accurate. The right panel shows the "
                                "percentage error of each prediction."), unsafe_allow_html=True)
            try:
                st.image(str(fig_path), use_container_width=True)
            except TypeError:  # older Streamlit versions
                st.image(str(fig_path), use_column_width=True)

# --------------------------------------------------------------------------- #
# Tab 4 - Limitations
# --------------------------------------------------------------------------- #
with tab_lim:
    st.markdown(
        section("Read before relying on it", "Model limitations",
                "An honest account of what this tool can and cannot tell you."),
        unsafe_allow_html=True,
    )
    big = int((listings["price_lakh"] >= 500).sum()) if listings is not None else None
    big_txt = (f"Only {big} of {meta['n_rows']} listings are priced at ₹5 Cr or more, so estimates "
               "in that range rest on very few examples." if big is not None else
               "High-priced listings are rare in the data, so estimates there rest on few examples.")
    cards = [
        ("Asking prices, not sale prices",
         "The data was scraped from property listings. Sellers' asking prices are usually negotiable, and "
         "the final registered price can differ."),
        ("A small dataset",
         f"The model learned from {meta['n_rows']} listings ({meta['n_train']} for training). "
         "More data would make it more stable, especially for less-listed localities."),
        ("Typical error is sizeable",
         f"On unseen listings the average miss is about {hold['MAPE_pct']:.0f}% (₹{hold['MAE_lakh']:.0f} lakh). "
         "Use the 80% range, not just the single number."),
        ("The 80% range is empirical",
         f"It is taken from the model's errors on {meta['n_test']} held-out listings. With a sample this "
         "size, the true coverage on new data may differ."),
        ("Top of the market", big_txt),
        ("Missing information",
         "The model has no exact coordinates, building age, builder reputation, view, interior quality or "
         "listing date. These all influence real prices."),
        ("Localities with little data",
         "Localities with fewer than 3 listings are not offered. Localities with few listings have less "
         "reliable estimates."),
        ("Not a valuation",
         "This is an educational analytics tool. It is not a certified valuation or financial advice. "
         "Consult a qualified valuer before making property decisions."),
    ]
    st.markdown(
        '<div class="lim">' + "".join(
            f'<div class="limcard"><div class="n">{i + 1:02d}</div><h4>{esc(t)}</h4><p>{esc(d)}</p></div>'
            for i, (t, d) in enumerate(cards)) + "</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown(
        '<div class="note"><b>How the model was built:</b> listings were cleaned, a leakage-prone '
        "price-per-sq-ft column was excluded, and the log of the price was modelled with " + meta["best_model"].lower() + ". "
        "See the README for full details.</div>",
        unsafe_allow_html=True,
    )

st.markdown(
    f'<p class="fine" style="text-align:center; margin-top:28px">Pune Property Intelligence &middot; '
    f'{esc(meta["best_model"])} trained on {meta["n_rows"]} scraped listings &middot; for educational use</p>',
    unsafe_allow_html=True,
)
