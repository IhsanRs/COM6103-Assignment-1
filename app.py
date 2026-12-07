"""
UK Road Collisions Dashboard (STATS19) - COM6103 Assessment 1
Data: Department for Transport, Road Safety Data, Open Government Licence v3.0
Run:  streamlit run app.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

st.set_page_config(page_title="UK Road Collisions", page_icon="🚦", layout="wide")

DATA_DIR = Path(__file__).parent / "data"
ACCESSED = "6 December 2026"  # edit: the date you actually opened the sources in References

# ---------------------------------------------------------------- code labels
# Decoded from the DfT STATS19 data guide (see References). Re-check against the guide.
SEVERITY = {1: "Fatal", 2: "Serious", 3: "Slight"}
DAYS = {1: "Sunday", 2: "Monday", 3: "Tuesday", 4: "Wednesday",
        5: "Thursday", 6: "Friday", 7: "Saturday"}
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
LIGHT = {1: "Daylight", 4: "Dark - lights lit", 5: "Dark - lights unlit",
         6: "Dark - no street lighting", 7: "Dark - lighting unknown"}
WEATHER = {1: "Fine", 2: "Raining", 3: "Snowing", 4: "Fine + high winds",
           5: "Raining + high winds", 6: "Snowing + high winds", 7: "Fog or mist", 8: "Other"}
SURFACE = {1: "Dry", 2: "Wet or damp", 3: "Snow", 4: "Frost or ice",
           5: "Flood", 6: "Oil or diesel", 7: "Mud"}
ROAD_TYPE = {1: "Roundabout", 2: "One way street", 3: "Dual carriageway",
             6: "Single carriageway", 7: "Slip road", 12: "One way / slip road"}
AREA = {1: "Urban", 2: "Rural"}
SEX = {1: "Male", 2: "Female"}
AGE_BAND = {1: "0-5", 2: "6-10", 3: "11-15", 4: "16-20", 5: "21-25", 6: "26-35",
            7: "36-45", 8: "46-55", 9: "56-65", 10: "66-75", 11: "Over 75"}
AGE_ORDER = list(AGE_BAND.values())
IMD_LABELS = {i: str(i) for i in range(1, 11)}
IMD_LABELS[1] = "1 (most deprived)"
IMD_LABELS[10] = "10 (least deprived)"
IMD_ORDER = list(IMD_LABELS.values())
CASUALTY_TYPE = {0: "Pedestrian", 1: "Cyclist", 2: "Motorcyclist", 3: "Motorcyclist",
                 4: "Motorcyclist", 5: "Motorcyclist", 23: "Motorcyclist", 97: "Motorcyclist",
                 8: "Car / taxi occupant", 9: "Car / taxi occupant",
                 10: "Bus / coach occupant", 11: "Bus / coach occupant",
                 19: "Van / goods vehicle", 20: "Van / goods vehicle",
                 21: "Van / goods vehicle", 98: "Van / goods vehicle",
                 22: "Mobility scooter / other", 90: "Mobility scooter / other"}

COLL_COLS = ["collision_index", "collision_year", "latitude", "longitude", "collision_severity",
             "collision_adjusted_severity_serious", "number_of_vehicles", "number_of_casualties",
             "date", "day_of_week", "time", "road_type", "speed_limit", "light_conditions",
             "weather_conditions", "road_surface_conditions", "urban_or_rural_area"]
CAS_COLS = ["collision_index", "collision_year", "vehicle_reference", "casualty_reference",
            "casualty_class", "sex_of_casualty", "age_band_of_casualty", "casualty_severity",
            "casualty_type", "casualty_imd_decile"]
CAS_DIMS = ["Road user", "Age band", "Sex", "IMD decile"]

FACTORS = {"Light": "Light", "Weather": "Weather", "Surface": "Surface",
           "Speed limit": "Speed limit", "Road type": "Road type", "Area": "Area"}
MODEL_REFS = {"Light": "Daylight", "Weather": "Fine", "Surface": "Dry",
              "Speed limit": "30 mph", "Road type": "Single carriageway", "Area": "Urban"}
MODEL_COLS = list(MODEL_REFS) + ["KSI"]


# ---------------------------------------------------------------- data loading
def _files(kind):
    """Find the CSVs for 'collision' or 'casualty'. The DfT file names all contain the words
    'casualty-statistics', so strip that before matching or the collision file matches both."""
    out = []
    for f in sorted(DATA_DIR.glob("*.csv")):
        name = f.name.lower().replace("casualty-statistics", "")
        if kind in name:
            out.append(f)
    return out


def _read(kind, cols):
    files = _files(kind)
    if not files:
        return None
    frames = [pd.read_csv(f, usecols=lambda c: c in cols, low_memory=False) for f in files]
    return pd.concat(frames, ignore_index=True)


@st.cache_resource(show_spinner="Loading and cleaning collisions...")
def load_collisions():
    # cache_resource returns the same object every rerun (no 250MB copy); never modify it in place
    df = _read("collision", COLL_COLS)
    if df is None:
        return None, {}
    log = {"Rows read from the collision file(s)": len(df)}
    n = len(df)
    df = df.drop_duplicates("collision_index")
    log["Duplicate collision IDs removed"] = n - len(df)
    n = len(df)
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
    df["hour"] = pd.to_numeric(df["time"].astype(str).str[:2], errors="coerce")
    df = df.dropna(subset=["date", "hour"]).copy()
    df["hour"] = df["hour"].astype(int)
    log["Rows removed: date or time unreadable"] = n - len(df)
    log["Collisions kept for analysis"] = len(df)
    df["Severity"] = df["collision_severity"].map(SEVERITY)
    df["KSI"] = df["collision_severity"].isin([1, 2]).astype(int)  # killed or seriously injured
    if "collision_adjusted_severity_serious" in df.columns:
        adj = pd.to_numeric(df["collision_adjusted_severity_serious"], errors="coerce")
        adj = adj.where(adj >= 0)
        df["KSI_adj"] = np.where(df["collision_severity"] == 1, 1.0, adj)
    else:
        df["KSI_adj"] = np.nan
    df["Day"] = df["day_of_week"].map(DAYS)
    df["Light"] = df["light_conditions"].map(LIGHT).fillna("Unknown")
    df["Weather"] = df["weather_conditions"].map(WEATHER).fillna("Unknown")
    df["Surface"] = df["road_surface_conditions"].map(SURFACE).fillna("Unknown")
    df["Road type"] = df["road_type"].map(ROAD_TYPE).fillna("Unknown")
    df["Area"] = df["urban_or_rural_area"].map(AREA).fillna("Unknown")
    sl = df["speed_limit"].where(df["speed_limit"].isin([20, 30, 40, 50, 60, 70]))
    df["Speed limit"] = sl.map(lambda v: f"{int(v)} mph" if pd.notna(v) else "Unknown")
    return df, log


@st.cache_resource(show_spinner="Loading and cleaning casualties...")
def load_casualties():
    df = _read("casualty", CAS_COLS)
    if df is None:
        return None, {}
    log = {"Rows read from the casualty file(s)": len(df)}
    n = len(df)
    key = [c for c in ["collision_index", "vehicle_reference", "casualty_reference"] if c in df.columns]
    df = df.drop_duplicates(key)
    log["Duplicate casualty records removed"] = n - len(df)
    log["Casualties kept for analysis"] = len(df)
    df["Severity"] = df["casualty_severity"].map(SEVERITY)
    df["KSI"] = df["casualty_severity"].isin([1, 2]).astype(int)
    df["Sex"] = df["sex_of_casualty"].map(SEX)  # unknown / not recorded codes become missing
    df["Age band"] = df["age_band_of_casualty"].map(AGE_BAND)
    df["Road user"] = df["casualty_type"].map(CASUALTY_TYPE)
    imd = df["casualty_imd_decile"].where(df["casualty_imd_decile"].between(1, 10))
    df["IMD decile"] = imd.round().map(IMD_LABELS)
    return df, log


coll, coll_log = load_collisions()
cas, cas_log = load_casualties()


# ---------------------------------------------------------------- shared helpers
def effect_word(v):
    """Rule of thumb after Cohen (1988); thresholds are lower for larger tables, so these
    labels, if anything, understate the strength of association."""
    if v < 0.05:
        return "negligible"
    if v < 0.10:
        return "very small"
    if v < 0.30:
        return "small"
    if v < 0.50:
        return "medium"
    return "large"


def cramers_table(d):
    rows = []
    for name, col in FACTORS.items():
        x = d[d[col] != "Unknown"]
        ct = pd.crosstab(x[col], x["KSI"])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        v = float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))
        rows.append({"Factor": name, "Collisions": int(ct.values.sum()), "chi2": float(chi2),
                     "df": int(dof), "p": float(p), "V": v})
    return pd.DataFrame(rows)


def group_table(c, dim):
    d = c.dropna(subset=[dim])
    g = d.groupby(dim, observed=True).agg(KSI_share=("KSI", "mean"), n=("KSI", "size")).reset_index()
    return d, g


def group_order(dim, g):
    if dim == "Age band":
        return [a for a in AGE_ORDER if a in set(g[dim])]
    if dim == "IMD decile":
        return [a for a in IMD_ORDER if a in set(g[dim])]
    return list(g.sort_values("KSI_share", ascending=False)[dim])


def hour_label(h):
    return f"{int(h):02d}:00"


@st.cache_data(show_spinner="Fitting models (first time only)...")
def fit_models(d):
    """Logistic regression (main model) and gradient boosting (comparison) for KSI."""
    try:
        m = d.copy()
        for k in MODEL_REFS:
            m = m[m[k] != "Unknown"]
        m = m[m["Surface"].isin(["Dry", "Wet or damp", "Frost or ice", "Snow"])]  # rare levels dropped
        if len(m) > 300_000:
            m = m.sample(300_000, random_state=42)
        if len(m) < 500:
            return {"error": "Not enough rows left after filtering to fit a model."}
        used, refs, names = [], {}, {}
        for k, ref in MODEL_REFS.items():
            if m[k].nunique() < 2:
                continue  # a factor with one level cannot be modelled
            if ref not in set(m[k]):
                ref = m[k].mode()[0]
            refs[k] = ref
            names[k] = k.replace(" ", "_").lower()
            levels = [ref] + sorted(x for x in m[k].unique() if x != ref)
            m[names[k]] = pd.Categorical(m[k], categories=levels)
            used.append(k)
        if not used:
            return {"error": "Filters leave every factor with only one level."}
        xcols = [names[k] for k in used]
        train = m.sample(frac=0.7, random_state=1)
        test = m.drop(train.index)
        model = smf.logit("KSI ~ " + " + ".join(xcols), data=train).fit(disp=False, maxiter=100)
        auc = roc_auc_score(test["KSI"], model.predict(test))
        ci = model.conf_int()
        res = pd.DataFrame({"term": model.params.index, "OR": np.exp(model.params.values),
                            "lo": np.exp(ci[0].values), "hi": np.exp(ci[1].values)})
        res = res[res["term"] != "Intercept"].copy()
        pretty = {names[k]: k for k in used}

        def nice(t):
            mt = re.match(r"^(\w+)\[T\.(.*)\]$", t)
            return f"{pretty[mt.group(1)]}: {mt.group(2)}" if mt else t

        res["label"] = res["term"].map(nice)
        res["factor"] = res["term"].map(lambda t: pretty.get(t.split("[")[0], ""))
        out = {"res": res.sort_values("OR"), "auc": float(auc), "prsq": float(model.prsquared),
               "base": float(test["KSI"].mean()), "refs": refs, "n_train": len(train),
               "n_test": len(test), "auc_gb": None}
        try:
            gb = HistGradientBoostingClassifier(categorical_features="from_dtype",
                                                max_iter=150, random_state=0)
            gb.fit(train[xcols], train["KSI"])
            out["auc_gb"] = float(roc_auc_score(test["KSI"], gb.predict_proba(test[xcols])[:, 1]))
        except Exception:
            pass
        return out
    except Exception as e:  # e.g. singular matrix after heavy filtering
        return {"error": str(e)}


@st.cache_data(show_spinner="Summarising the full dataset...")
def headline():
    h = {"n": len(coll), "fatal": int((coll["collision_severity"] == 1).sum()),
         "ksi": float(coll["KSI"].mean()), "cas": int(coll["number_of_casualties"].sum())}
    h["cramers"] = cramers_table(coll)
    h["hr"] = coll.groupby("hour").agg(n=("KSI", "size"), ksi=("KSI", "mean"))
    h["monthly"] = coll.set_index("date").resample("MS").size()
    h["yearly"] = coll.groupby("collision_year").agg(
        n=("KSI", "size"), Reported=("KSI", "mean"), Adjusted=("KSI_adj", "mean"))
    if cas is not None:
        h["groups"] = {dim: group_table(cas, dim)[1] for dim in CAS_DIMS}
        h["missing"] = {dim: float(cas[dim].isna().mean()) for dim in CAS_DIMS}
        h["v_group"] = {}
        for dim in CAS_DIMS:
            d_, _ = group_table(cas, dim)
            ct_ = pd.crosstab(d_[dim], d_["KSI"])
            if ct_.shape[0] > 1 and ct_.shape[1] > 1:
                c2_ = stats.chi2_contingency(ct_)[0]
                h["v_group"][dim] = float(np.sqrt(c2_ / (ct_.values.sum() * (min(ct_.shape) - 1))))
    return h


# ---------------------------------------------------------------- page header
st.title("🚦 What makes a road collision serious?")
st.caption("Great Britain, police-reported injury collisions 2021-2025 (STATS19). "
           "Source: Department for Transport, Open Government Licence v3.0. "
           "KSI = killed or seriously injured.")

if coll is None:
    st.error("No collision data found. Put the DfT CSVs in a folder called `data/` next to "
             "`app.py` (file names must contain 'collision' and 'casualty'). See README.md.")
    st.stop()

# ---------------------------------------------------------------- sidebar filters
st.sidebar.header("Filters")
years = sorted(coll["collision_year"].unique())
sel_years = st.sidebar.multiselect("Year", years, default=years)
sel_area = st.sidebar.multiselect("Area", ["Urban", "Rural"], default=["Urban", "Rural"])
speeds = sorted(coll["Speed limit"].unique())
sel_speed = st.sidebar.multiselect("Speed limit", speeds, default=speeds)
lights = sorted(coll["Light"].unique())
sel_light = st.sidebar.multiselect("Light conditions", lights, default=lights)
st.sidebar.caption("Filters apply to the Overview, When, Conditions, Model, Who is affected "
                   "and Map tabs. The Conclusions and Methods tabs always use the full dataset.")

f = coll[coll["collision_year"].isin(sel_years) & coll["Area"].isin(sel_area)
         & coll["Speed limit"].isin(sel_speed) & coll["Light"].isin(sel_light)]
if f.empty:
    st.warning("No collisions match these filters.")
    st.stop()

(tab_over, tab_when, tab_cond, tab_model, tab_who, tab_map,
 tab_concl, tab_meth, tab_ethics, tab_refs) = st.tabs(
    ["Overview", "When", "Conditions (tests)", "Model", "Who is affected", "Map",
     "Conclusions", "Methods & data", "Legal & ethics", "References"])

# ---------------------------------------------------------------- overview
with tab_over:
    st.markdown("**Three questions:** (1) Do light, weather, road surface, speed limit and road "
                "type change how serious a collision is? (2) When do collisions and serious "
                "collisions happen? (3) Who ends up seriously hurt? The **Conclusions** tab "
                "answers each one.")
    fatal_n = int((f["collision_severity"] == 1).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Collisions", f"{len(f):,}")
    c2.metric("Fatal", f"{fatal_n:,}", help=f"{fatal_n / len(f):.1%} of collisions")
    c3.metric("Killed or seriously injured", f"{f['KSI'].mean():.1%}",
              help="Share of collisions where at least one person was killed or seriously injured")
    c4.metric("Casualties", f"{int(f['number_of_casualties'].sum()):,}")

    by_year = f.groupby(["collision_year", "Severity"]).size().reset_index(name="Collisions")
    fig = px.bar(by_year, x="collision_year", y="Collisions", color="Severity",
                 category_orders={"Severity": ["Fatal", "Serious", "Slight"]},
                 color_discrete_map={"Fatal": "#7f1d1d", "Serious": "#d97706", "Slight": "#94a3b8"},
                 title="Collisions per year by severity")
    fig.update_xaxes(type="category", title="Year")
    st.plotly_chart(fig, width="stretch")
    yr = f.groupby("collision_year").size()
    slight_share = (f["collision_severity"] == 3).mean()
    steady = ", so the level is steady" if len(yr) > 1 and (yr.max() - yr.min()) / yr.mean() < 0.10 else ""
    st.caption(f"{len(f):,} injury collisions. Yearly totals range from {yr.min():,} ({yr.idxmin()}) "
               f"to {yr.max():,} ({yr.idxmax()}){steady}. Slight injuries make up "
               f"{slight_share:.0%} of collisions and fatal ones {fatal_n / len(f):.1%}, which is "
               "why the fatal band is almost invisible: hover over it or read the Fatal tile.")

    ky = f.groupby("collision_year").agg(Reported=("KSI", "mean"), Adjusted=("KSI_adj", "mean")).reset_index()
    if len(ky) > 1:
        long = ky.melt("collision_year", var_name="Basis", value_name="KSI share").dropna()
        fig = px.line(long, x="collision_year", y="KSI share", color="Basis", markers=True,
                      title="Share of collisions that are fatal or serious: reported vs DfT-adjusted")
        fig.update_xaxes(type="category", title="Year")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        last, first = ky.iloc[-1], ky.iloc[0]
        txt = (f"As published, the KSI share moved from {first['Reported']:.1%} ({int(first['collision_year'])}) "
               f"to {last['Reported']:.1%} ({int(last['collision_year'])}).")
        if ky["Adjusted"].notna().all():
            txt += (f" On the DfT's severity-adjusted basis, which corrects for police forces switching to "
                    f"injury-based severity recording, it moved from {first['Adjusted']:.1%} to "
                    f"{last['Adjusted']:.1%}. Trends in reported severity should be read with that "
                    "recording change in mind (see Legal & ethics).")
        st.caption(txt)

# ---------------------------------------------------------------- when
with tab_when:
    heat = f.groupby(["Day", "hour"]).size().reset_index(name="n")
    pivot = heat.pivot(index="Day", columns="hour", values="n").reindex(DAY_ORDER).fillna(0)
    fig = px.imshow(pivot, aspect="auto", color_continuous_scale="Blues",
                    labels=dict(x="Hour of day", y="", color="Collisions"),
                    title="Collisions by day of week and hour")
    st.plotly_chart(fig, width="stretch")
    top = heat.loc[heat["n"].idxmax()]
    st.caption(f"The busiest slot is {top['Day']} at {hour_label(top['hour'])} ({int(top['n']):,} collisions "
               "over the selected years). In the full dataset, weekdays show a morning peak and a longer afternoon "
               "peak that follow commuting, while weekends are flatter with more collisions in the early hours.")

    hr = f.groupby("hour").agg(n=("KSI", "size"), ksi=("KSI", "mean")).reset_index()
    fig2 = px.line(hr, x="hour", y="ksi", markers=True, hover_data=["n"],
                   title="Share of collisions that are fatal or serious, by hour",
                   labels={"hour": "Hour of day", "ksi": "KSI share", "n": "Collisions"})
    fig2.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig2, width="stretch")
    pk, lo, busy = hr.loc[hr["ksi"].idxmax()], hr.loc[hr["ksi"].idxmin()], hr.loc[hr["n"].idxmax()]
    apart = ", but that is not when they are most severe" if busy["hour"] != pk["hour"] else ""
    st.caption(f"Most collisions happen around {hour_label(busy['hour'])} ({int(busy['n']):,}){apart}. "
               f"The KSI share is highest at {hour_label(pk['hour'])} "
               f"({pk['ksi']:.1%}) and lowest at {hour_label(lo['hour'])} ({lo['ksi']:.1%}). Night hours have "
               "few collisions, so their rates are less stable. Possible explanations such as speed, "
               "fatigue or alcohol are not measured here, so they are not tested.")

    monthly = f.set_index("date").resample("MS").size().reset_index(name="Collisions")
    fig3 = px.line(monthly, x="date", y="Collisions", title="Collisions per month",
                   labels={"date": "Month"})
    if monthly["date"].min() <= pd.Timestamp("2021-03-29"):
        fig3.add_shape(type="rect", xref="x", yref="paper", x0="2021-01-06", x1="2021-03-29",
                       y0=0, y1=1, fillcolor="grey", opacity=0.18, line_width=0, layer="below")
        fig3.add_annotation(x="2021-02-15", y=1, yref="paper", text="Lockdown", showarrow=False,
                            yanchor="bottom", font=dict(size=11, color="grey"))
    st.plotly_chart(fig3, width="stretch")
    lowm = monthly.loc[monthly["Collisions"].idxmin()]
    cap = (f"The quietest month is {lowm['date']:%B %Y} ({int(lowm['Collisions']):,} collisions) and the "
           f"busiest is {monthly.loc[monthly['Collisions'].idxmax(), 'date']:%B %Y} "
           f"({int(monthly['Collisions'].max()):,}).")
    if lowm["date"].year == 2021 and lowm["date"].month <= 3:
        cap += (" The low start to 2021 matches the COVID-19 lockdown, when there was much less traffic "
                "(shaded). Collisions then recover and stay broadly level.")
    st.caption(cap)

# ---------------------------------------------------------------- conditions + tests
with tab_cond:
    st.markdown("**Question 1:** do road and environment conditions change the chance a collision "
                "is serious or fatal? Each chi-square test asks whether severity is *independent* "
                "of the factor. Cramér's V measures how strong the link is (0 = none, 1 = perfect).")
    ct_tab = cramers_table(f)
    show = pd.DataFrame({
        "Factor": ct_tab["Factor"], "Collisions used": ct_tab["Collisions"].map("{:,}".format),
        "Chi-square": ct_tab["chi2"].round(1), "df": ct_tab["df"],
        "p-value": ct_tab["p"].map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"),
        "Cramér's V": ct_tab["V"].round(3), "Effect size": ct_tab["V"].map(effect_word)})
    st.dataframe(show, hide_index=True, width="stretch")
    if not ct_tab.empty:
        s, w = ct_tab.loc[ct_tab["V"].idxmax()], ct_tab.loc[ct_tab["V"].idxmin()]
        nsig = int((ct_tab["p"] < 0.05).sum())
        st.caption(f"{nsig} of {len(ct_tab)} factors are statistically significant, but with this many rows "
                   f"almost anything is, so p-values alone say little. The effect sizes matter: the strongest "
                   f"link is {s['Factor'].lower()} (V = {s['V']:.3f}, {effect_word(s['V'])}) and the weakest is "
                   f"{w['Factor'].lower()} (V = {w['V']:.3f}, {effect_word(w['V'])}). Effect-size labels follow "
                   "Cohen's (1988) rules of thumb. Rows with unknown values are left out of each test.")

    pick = st.selectbox("Show the KSI share for", list(FACTORS))
    d = f[f[FACTORS[pick]] != "Unknown"]
    g = d.groupby(FACTORS[pick]).agg(KSI_share=("KSI", "mean"), n=("KSI", "size")).reset_index()
    g = g[g["n"] >= 30].sort_values("KSI_share", ascending=False)
    fig = px.bar(g, x=FACTORS[pick], y="KSI_share", text="n",
                 title=f"Share of collisions that are fatal/serious by {pick.lower()}")
    fig.update_traces(texttemplate="n=%{text:,}", textposition="outside", cliponaxis=False)
    fig.update_yaxes(tickformat=".0%", title="KSI share")
    st.plotly_chart(fig, width="stretch")
    if len(g) > 1:
        a, b = g.iloc[0], g.iloc[-1]
        st.caption(f"Highest: {a[FACTORS[pick]]} ({a['KSI_share']:.1%}); lowest: {b[FACTORS[pick]]} "
                   f"({b['KSI_share']:.1%}). n is the number of collisions in each group; groups with fewer "
                   "than 30 are hidden because their rates are unreliable. Small groups can swing a lot.")

# ---------------------------------------------------------------- model
with tab_model:
    st.markdown("**Logistic regression** estimates how each condition changes the *odds* that a collision "
                "is fatal or serious, holding the other conditions constant. An odds ratio (OR) above 1 "
                "means higher odds than the reference group; below 1 means lower. It is fitted on 70% of "
                "the data and scored on the other 30%, which the model has never seen.")
    M = fit_models(f[MODEL_COLS])
    if "error" in M:
        st.warning(f"Model could not be fitted with the current filters: {M['error']}")
    else:
        res = M["res"]
        sig = (res["lo"] > 1) | (res["hi"] < 1)
        fig = go.Figure()
        for flag, colour, name in [(True, "#0b5cab", "95% CI excludes 1"), (False, "#9aa5b1", "95% CI includes 1")]:
            r = res[sig == flag]
            if r.empty:
                continue
            fig.add_trace(go.Scatter(
                x=r["OR"], y=r["label"], mode="markers", name=name, marker=dict(color=colour, size=8),
                error_x=dict(type="data", symmetric=False, color=colour,
                             array=r["hi"] - r["OR"], arrayminus=r["OR"] - r["lo"])))
        fig.add_vline(x=1, line_dash="dash")
        fig.update_yaxes(type="category", dtick=1, automargin=True,
                         categoryorder="array", categoryarray=list(res["label"]))
        fig.update_xaxes(type="log", title="Odds ratio (log scale)",
                         tickvals=[0.25, 0.5, 0.75, 1, 1.5, 2, 3], ticktext=["0.25", "0.5", "0.75", "1", "1.5", "2", "3"])
        fig.update_layout(title="Odds ratios with 95% confidence intervals",
                          height=max(520, 28 * len(res)), legend=dict(orientation="h", y=-0.12))
        st.plotly_chart(fig, width="stretch")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Logistic regression AUC", f"{M['auc']:.3f}",
                  help="Area under the ROC curve on unseen data. 0.5 = no better than guessing, 1 = perfect.")
        c2.metric("Gradient-boosting AUC", f"{M['auc_gb']:.3f}" if M["auc_gb"] else "n/a",
                  help="A more flexible model on the same inputs, for comparison.")
        c3.metric("Baseline KSI rate", f"{M['base']:.1%}")
        c4.metric("Pseudo R-squared", f"{M['prsq']:.3f}")

        up = res[(res["lo"] > 1)].sort_values("OR", ascending=False).head(3)
        dn = res[(res["hi"] < 1)].sort_values("OR").head(3)
        fmt = lambda r: ", ".join(f"{x.label} (OR {x.OR:.2f})" for x in r.itertuples())
        txt = ("Reference groups: " + ", ".join(f"{k} = {v}" for k, v in M["refs"].items()) + ". ")
        if len(up):
            txt += f"Clearly higher odds of a serious outcome: {fmt(up)}. "
        if len(dn):
            txt += f"Clearly lower odds: {fmt(dn)}. "
        verdict = ("barely better than guessing" if M["auc"] < 0.6 else
                   "a modest improvement on guessing" if M["auc"] < 0.7 else "a useful improvement on guessing")
        txt += (f"The model's AUC of {M['auc']:.3f} is {verdict} (0.5 would be guessing) and it explains very "
                f"little of the variation (pseudo R-squared {M['prsq']:.3f}). ")
        if M["auc_gb"]:
            txt += (f"A more flexible gradient-boosting model reaches {M['auc_gb']:.3f}, so the weak result is "
                    "not caused by choosing a simple model: these six conditions simply do not carry much "
                    "information about severity. ")
        wx = res[(res["hi"] < 1) & res["factor"].isin(["Weather", "Surface"])]
        if len(wx):
            txt += ("Some bad-weather or poor-surface conditions show lower odds of a serious outcome. That "
                    "does not make them safer: drivers tend to slow down in them (risk compensation, Wilde, "
                    "1982) and we only see collisions that happened, not how often they were avoided. ")
        txt += "Wide intervals belong to rare conditions, so treat those estimates as uncertain."
        st.caption(txt)

# ---------------------------------------------------------------- who is affected
with tab_who:
    if cas is None:
        st.info("Add the casualty CSV to the `data/` folder to see this tab.")
    else:
        c = cas[cas["collision_index"].isin(f["collision_index"])]
        st.warning("**Read with care:** this shows how *severe* injuries are for each group, "
                   "not how *risky* travel is. We have no data on how much each group travels "
                   "(exposure), so a group with more casualties may simply travel more. Slight "
                   "injuries are also less likely to reach police records, which can inflate the "
                   "serious share for groups such as cyclists and pedestrians.")
        dim = st.selectbox("Break down severity by", CAS_DIMS)
        d, g = group_table(c, dim)
        order = group_order(dim, g)
        fig = px.bar(g, x=dim, y="KSI_share", text="n", category_orders={dim: order},
                     title=f"Share of casualties killed or seriously injured, by {dim.lower()}")
        fig.update_traces(texttemplate="n=%{text:,}", textposition="outside", cliponaxis=False)
        fig.update_xaxes(type="category")
        fig.update_yaxes(tickformat=".0%", title="KSI share")
        st.plotly_chart(fig, width="stretch")

        ct = pd.crosstab(d[dim], d["KSI"])
        if ct.shape[0] > 1 and ct.shape[1] > 1:
            chi2, p, dof, _ = stats.chi2_contingency(ct)
            v = float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))
            st.write(f"Chi-square test of {dim.lower()} vs severity: chi2({dof}) = {chi2:,.1f}, "
                     f"p {'< 0.001' if p < 0.001 else '= ' + format(p, '.3f')}, Cramér's V = {v:.3f} "
                     f"({effect_word(v)}).")
        miss = c[dim].isna().mean()
        by_year = c.groupby("collision_year")[dim].apply(lambda s: s.isna().mean())
        cap = f"{miss:.1%} of casualties have no usable value for this field and are left out."
        if miss > 0.02 and len(by_year) > 1:
            cap += " Share missing by year: " + ", ".join(f"{int(y)}: {x:.0%}" for y, x in by_year.items()) + "."
        if dim == "IMD decile":
            cap += " Decile 1 = the most deprived 10% of areas, 10 = the least deprived, based on where the casualty lives, not where the collision happened."
        st.caption(cap)
        st.caption("Not recorded in STATS19: ethnicity, disability, income, or whether the casualty was "
                   "travelling for work, so we cannot say anything about those groups. Casualties from the "
                   "same collision are not independent, which makes p-values look stronger than they are.")

# ---------------------------------------------------------------- map
with tab_map:
    sev_pick = st.multiselect("Severity to plot", ["Fatal", "Serious", "Slight"], default=["Fatal"])
    mp = f[f["Severity"].isin(sev_pick)].dropna(subset=["latitude", "longitude"])
    total = len(mp)
    if total > 10_000:
        mp = mp.sample(10_000, random_state=0)
    if mp.empty:
        st.info("Nothing to plot.")
    else:
        fig = px.scatter_map(mp, lat="latitude", lon="longitude", color="Severity",
                             hover_data={"collision_year": True, "Speed limit": True, "Light": True,
                                         "latitude": False, "longitude": False},
                             zoom=5, height=650, map_style="carto-positron",
                             color_discrete_map={"Fatal": "#7f1d1d", "Serious": "#d97706", "Slight": "#6b7a90"})
        st.plotly_chart(fig, width="stretch")
        note = (f"Showing {len(mp):,} of {total:,} collisions" +
                (" (a random sample of 10,000 for speed). " if total > 10_000 else ". ") +
                "Hovering shows the year, speed limit and light conditions only. Exact dates and times are "
                "deliberately not shown so that individual incidents cannot easily be matched to news reports. "
                "Most collisions cluster around cities and major roads, which largely reflects where people travel.")
        st.caption(note)

# ---------------------------------------------------------------- conclusions
with tab_concl:
    H = headline()
    M0 = fit_models(coll[MODEL_COLS])
    st.caption("This tab always uses the full 2021-2025 dataset and ignores the sidebar filters.")
    vmax = H["cramers"]["V"].max()
    overall = (f"Across {H['n']:,} injury collisions ({H['fatal']:,} fatal), **{H['ksi']:.1%} involved someone "
               f"killed or seriously injured**. Road and weather *conditions* say little about whether a collision "
               f"is serious (strongest link: Cramér's V = {vmax:.3f}).")
    vru = H.get("v_group", {}).get("Road user")
    if vru is not None:
        if vru > vmax:
            overall += (f" *Who* is involved says more: road-user type has V = {vru:.3f}, stronger than any "
                        "road or weather condition, so the people and vehicles in a collision matter more than the weather.")
        else:
            overall += f" Road-user type is not stronger (V = {vru:.3f}), so no single factor here explains severity well."
    st.markdown("### Overall answer\n" + overall)

    st.markdown("### Question 1: do conditions change how serious a collision is?")
    ct0 = H["cramers"].sort_values("V", ascending=False)
    top2 = ", ".join(f"{r.Factor.lower()} (V = {r.V:.3f})" for r in ct0.head(2).itertuples())
    lines = [f"- **Tests:** {int((ct0['p'] < 0.05).sum())} of {len(ct0)} factors are statistically significant and the "
             f"effect sizes are {effect_word(ct0['V'].max())} at most. The strongest links are {top2}; the weakest is "
             f"{ct0.iloc[-1]['Factor'].lower()} (V = {ct0.iloc[-1]['V']:.3f})."]
    if "error" not in M0:
        met = "met" if M0["auc"] > 0.5 else "not met"
        only = ", but only just" if 0.5 < M0["auc"] < 0.6 else ""
        gb = f" A gradient-boosting model reaches {M0['auc_gb']:.3f}." if M0["auc_gb"] else ""
        lines.append(f"- **Model:** logistic regression scores AUC {M0['auc']:.3f} on unseen data (0.5 = guessing), "
                     f"so the success criterion of beating the baseline is **{met}**{only}.{gb} "
                     f"Pseudo R-squared is {M0['prsq']:.3f}.")
        r0 = M0["res"]
        up = r0[r0["lo"] > 1].sort_values("OR", ascending=False).head(2)
        dn = r0[r0["hi"] < 1].sort_values("OR").head(2)
        if len(up):
            lines.append("- **Biggest increases in odds:** " + ", ".join(f"{x.label} (OR {x.OR:.2f})" for x in up.itertuples()) + ".")
        if len(dn):
            lines.append("- **Biggest decreases in odds:** " + ", ".join(f"{x.label} (OR {x.OR:.2f})" for x in dn.itertuples()) + ".")
    top_names = " and ".join(ct0.head(2)["Factor"].str.lower())
    lines.append(f"- **So what:** {top_names} show the clearest links to severity among the conditions we can see, "
                 "but none is a strong predictor on its own.")
    st.markdown("\n".join(lines))

    st.markdown("### Question 2: when do collisions and serious collisions happen?")
    hr0 = H["hr"]
    pk, lo, busy = hr0.loc[hr0["ksi"].idxmax()], hr0.loc[hr0["ksi"].idxmin()], hr0.loc[hr0["n"].idxmax()]
    mo = H["monthly"]
    q2 = [f"- **Volume vs severity:** the most collisions happen around {hour_label(hr0['n'].idxmax())} "
          f"({int(busy['n']):,}), while the share that are serious is lowest at {hour_label(hr0['ksi'].idxmin())} "
          f"({lo['ksi']:.1%}) and highest at {hour_label(hr0['ksi'].idxmax())} ({pk['ksi']:.1%})."
          + (" Busy periods are not the most dangerous ones." if hr0["n"].idxmax() != hr0["ksi"].idxmax() else ""),
          "- **Weekly pattern:** weekdays peak with commuting in the morning and afternoon; weekends are flatter "
          "with more collisions in the early hours."]
    if mo.idxmin().year == 2021 and mo.idxmin().month <= 3:
        q2.append(f"- **Trend:** the lowest month is {mo.idxmin():%B %Y} ({int(mo.min()):,}), during the COVID-19 "
                  "lockdown. After that, monthly totals stay broadly level to 2025, so there is no sign of a lasting change.")
    else:
        q2.append(f"- **Trend:** monthly totals range from {int(mo.min()):,} to {int(mo.max()):,} with no single dramatic shift.")
    ys = H["yearly"]
    if ys["Adjusted"].notna().all():
        q2.append(f"- **Caution:** the reported KSI share went from {ys.iloc[0]['Reported']:.1%} to "
                  f"{ys.iloc[-1]['Reported']:.1%}, but on the DfT-adjusted basis it went from {ys.iloc[0]['Adjusted']:.1%} "
                  f"to {ys.iloc[-1]['Adjusted']:.1%}. Part of any change in reported severity reflects how police record injuries.")
    st.markdown("\n".join(q2))

    st.markdown("### Question 3: who ends up seriously hurt?")
    if cas is None:
        st.info("Add the casualty CSV to see this part.")
    else:
        G = H["groups"]
        q3 = []
        ru = G["Road user"][G["Road user"]["n"] >= 1000].sort_values("KSI_share", ascending=False)
        if len(ru) > 1:
            car = G["Road user"].set_index("Road user")["KSI_share"].get("Car / taxi occupant")
            txt = (f"- **Road user:** {ru.iloc[0]['Road user'].lower()} casualties have the highest serious share "
                   f"({ru.iloc[0]['KSI_share']:.0%}), then {ru.iloc[1]['Road user'].lower()} casualties "
                   f"({ru.iloc[1]['KSI_share']:.0%}); the lowest is {ru.iloc[-1]['Road user'].lower()} "
                   f"({ru.iloc[-1]['KSI_share']:.0%}).")
            exposed = {"Motorcyclist", "Pedestrian", "Cyclist", "Mobility scooter / other"}
            if ru.iloc[0]["Road user"] in exposed and car is not None and ru.iloc[0]["KSI_share"] > car + 0.05:
                txt += " People with no car body around them are the most likely to be seriously hurt once a collision happens."
            q3.append(txt)
        ag = G["Age band"][G["Age band"]["n"] >= 1000].sort_values("KSI_share", ascending=False)
        if len(ag) > 1:
            q3.append(f"- **Age:** the serious share is highest for ages {ag.iloc[0]['Age band']} ({ag.iloc[0]['KSI_share']:.0%}) "
                      f"and lowest for {ag.iloc[-1]['Age band']} ({ag.iloc[-1]['KSI_share']:.0%}).")
        sx = G["Sex"].set_index("Sex")["KSI_share"]
        if {"Male", "Female"} <= set(sx.index):
            q3.append(f"- **Sex:** {sx['Male']:.0%} of male casualties and {sx['Female']:.0%} of female casualties were "
                      "killed or seriously injured. This is about severity, not who is more at risk of crashing.")
        im = G["IMD decile"].set_index("IMD decile")["KSI_share"]
        if IMD_ORDER[0] in im.index and IMD_ORDER[-1] in im.index:
            q3.append(f"- **Deprivation:** {im[IMD_ORDER[0]]:.0%} for casualties from the most deprived areas versus "
                      f"{im[IMD_ORDER[-1]]:.0%} for the least deprived. IMD is missing for {H['missing']['IMD decile']:.0%} "
                      "of casualties and describes the home area, not the person.")
        q3.append("- **Limits:** no travel-distance data, so these are severity shares, not risk. Police records "
                  "under-record minor injuries, especially for cyclists and pedestrians. Ethnicity and disability are not recorded.")
        st.markdown("\n".join(q3))

    st.markdown("""
### What I would do next
Add **exposure** data (for example distance travelled by mode from the National Travel Survey) so that groups can be
compared on risk, not just severity; add collision-level factors that STATS19 does not publish openly, such as speed
at impact and contributory factors (available from the DfT on request); and model collisions per kilometre of road
rather than only severity once a collision has happened.
""")

# ---------------------------------------------------------------- methods & data
with tab_meth:
    st.caption("This tab always describes the full dataset and ignores the sidebar filters.")
    st.markdown("""
### Success criteria for each question
| Question | What counts as success |
|---|---|
| 1. Do conditions change severity? | Chi-square test and effect size for each factor; a logistic regression that beats the 0.5 no-skill baseline on unseen data, with odds ratios and 95% confidence intervals |
| 2. When do serious collisions happen? | Clear hourly, weekly and monthly patterns; hours with the highest and lowest KSI share identified; effect of the 2021 lockdown checked |
| 3. Who is seriously hurt? | KSI share by road user, age, sex and deprivation with group sizes shown; sex and other differences tested; exposure and under-reporting limits stated |

### Dataset
Department for Transport *Road Safety Data* (STATS19), the "last 5 years" collision and casualty files covering
2021-2025, published under the Open Government Licence v3.0. Collisions and casualties are joined on `collision_index`.
The files hold coded numbers rather than text, so every code was decoded with the DfT data guide.
""")
    log_rows = [{"Step": k, "Rows": f"{v:,}"} for k, v in {**coll_log, **cas_log}.items()]
    st.markdown("**Cleaning log (generated from the data loaded)**")
    st.dataframe(pd.DataFrame(log_rows), hide_index=True, width="stretch")
    st.markdown("""
Other cleaning decisions:
- Only the columns needed were loaded; collisions with no readable date or time were dropped.
- Codes meaning "unknown" or "data missing" (for example -1 and 9) became *Unknown* and are left out of each test and model.
- Speed limits other than 20, 30, 40, 50, 60 and 70 mph were treated as Unknown.
- For the model, rare road surfaces (flood, oil or diesel, mud) were dropped and 300,000 rows were sampled at random for speed.
- Casualty types were grouped into seven road-user groups; sex is limited to the male and female codes in the data.
- KSI (killed or seriously injured) = collision (or casualty) severity of fatal or serious.
""")
    st.markdown("**How much is missing or unknown, by year**")
    rows = []
    for label, col in [(k, k) for k in FACTORS]:
        s = (coll[col] == "Unknown")
        row = {"Field": label}
        for y, v in s.groupby(coll["collision_year"]).mean().items():
            row[str(int(y))] = f"{v:.1%}"
        row["All years"] = f"{s.mean():.1%}"
        rows.append(row)
    if cas is not None:
        for col in CAS_DIMS:
            s = cas[col].isna()
            row = {"Field": f"{col} (casualties)"}
            for y, v in s.groupby(cas["collision_year"]).mean().items():
                row[str(int(y))] = f"{v:.1%}"
            row["All years"] = f"{s.mean():.1%}"
            rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("""
### Techniques, why they were chosen and what else was considered
| Technique | Why it fits | Strengths | Weaknesses | Alternative considered |
|---|---|---|---|---|
| Chi-square test + Cramér's V | Severity (serious or not) and each condition are both categories, so a test of independence is the standard first check | Simple, no distribution assumptions, effect size handles the "everything is significant" problem | Looks at one factor at a time; cannot control for the others; very large samples make tiny effects significant | Fisher's exact test (needs small samples) |
| Logistic regression | Outcome is yes/no; gives odds ratios with confidence intervals that a non-specialist can read | Interpretable, controls for all factors together, quantifies uncertainty | Assumes effects add up on the log-odds scale; ignores interactions such as speed limit x road type | Gradient boosting (shown on the Model tab) |
| Gradient boosting | Flexible comparison model that can find non-linear patterns and interactions | Tests whether a weak result is just a limitation of the simple model | Hard to explain, no confidence intervals | Random forest (similar idea) |
| Descriptive charts and map | Show patterns in time, place and groups that tests would hide | Quick for any reader to grasp | Easy to over-read; counts are not risks | Interactive tables only |

**Limitations that apply to all of it:** the data are observational, so we find associations, not causes. They only
cover collisions the police recorded and they only describe collisions that happened, so everything here is
about severity *given* a collision, not the chance of having one. Casualties from the same collision are not
independent, which makes casualty-level p-values look stronger than they are.
""")

# ---------------------------------------------------------------- legal & ethics
with tab_ethics:
    miss_imd = f"{H['missing']['IMD decile']:.0%}" if cas is not None else "a large share"
    st.markdown(f"""
### Data source and licence
Department for Transport, *Road Safety Data* (STATS19). Contains public sector information licensed under the
**Open Government Licence v3.0**, which allows reuse with attribution; the source is credited on every page of this
dashboard and in the References tab.

### Legal (UK GDPR and Data Protection Act 2018)
The open files contain **no names, addresses or vehicle registrations**; age is banded and location is a
coordinate and small-area code. Properly anonymised data falls outside UK GDPR, but anonymisation is judged on how
easily a person could be identified. A date, time and place for a rare event, such as a local fatal collision that
was reported in the news, could identify the people involved. This dashboard therefore:
- shows **only the year**, never the exact date or time, on the map;
- shows no case-level table and makes no attempt to link the data to any other source;
- loads only the fields needed for the analysis (data minimisation).

### Ethics
This is open, anonymised government data, with no contact with or intervention on any person. The assessment brief asks for
ethical-approval evidence only when data is sensitive and this data is published for public reuse as non-sensitive,
so no Research Ethics Committee approval was sought. Behind every record is a real person and fatal
collisions are presented as numbers and patterns, never as stories. The findings describe populations and
must not be used to judge, insure or police any individual.

### Equality and diversity: what the data leaves out and how that changes the findings
- **Who gets counted.** Only collisions reported to the police are included. Slight injuries are the least likely to
  be reported, which probably **inflates the serious share** for cyclists, pedestrians and mobility-scooter users
  on the *Who is affected* tab. Those percentages are shares of *recorded* casualties, not of all injured people.
- **Protected characteristics.** The Equality Act 2010 protects age, sex, disability and race, among others. STATS19
  records only age (in bands) and sex (male or female only). With no ethnicity or disability data, **Question 3 cannot
  say anything about racial or disability inequality** and non-binary people are invisible in the sex results.
- **Deprivation is an area measure.** The IMD decile describes where the casualty lives, not their income and it is
  missing for {miss_imd} of casualties. Reading it as a statement about individuals would be an ecological
  fallacy (Robinson, 1950).
- **Exposure bias.** Counts are not risk: a group with more casualties may simply travel more. We have no
  distance-travelled data, so we report severity shares and do not rank groups by danger.
- **Recording changes.** Some police forces moved to injury-based severity recording, which shifts injuries from
  slight to serious. The Overview tab shows both the reported and the DfT-adjusted trend and the conclusions are
  drawn from patterns that do not depend on that change.
- **Coverage.** STATS19 covers Great Britain only, so Northern Ireland is excluded.
- **Causation and confounding.** Fast roads are also more likely to be rural and unlit, so conditions overlap. The
  regression controls for this only partly and nothing here proves that a condition *causes* serious outcomes.
""")

# ---------------------------------------------------------------- references
with tab_refs:
    st.markdown(f"""
### References


Cohen, J. (1988). *Statistical power analysis for the behavioral sciences* (2nd ed.). Lawrence Erlbaum Associates.

Cramér, H. (1946). *Mathematical methods of statistics*. Princeton University Press.

Data Protection Act 2018, c. 12. https://www.legislation.gov.uk/ukpga/2018/12

Department for Transport. (2026a). *Guide to severity adjustments for reported road casualty statistics*. https://www.gov.uk/government/publications/guide-to-severity-adjustments-for-reported-road-casualty-statistics

Department for Transport. (2026b). *Road safety open data*. https://www.gov.uk/government/statistical-data-sets/road-safety-open-data

Department for Transport. (2026c). *Road safety open dataset data guide 2025*. https://assets.publishing.service.gov.uk/media/6ab2a71d997a4b2950cced58/dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx

Department for Transport. (2026d). *Road safety statistics: Data tables*. https://www.gov.uk/government/statistical-data-sets/road-safety-statistics-data-tables

Equality Act 2010, c. 15. https://www.legislation.gov.uk/ukpga/2010/15

Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied logistic regression* (3rd ed.). Wiley. https://doi.org/10.1002/9781118548387

Information Commissioner's Office. (n.d.). *Anonymisation*. https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/data-sharing/anonymisation/

National Archives. (n.d.). *Open Government Licence v3.0*. https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html

Plotly. (n.d.). *Plotly Python graphing library* [Computer software]. https://plotly.com/python/

Robinson, W. S. (1950). Ecological correlations and the behavior of individuals. *American Sociological Review, 15*(3), 351–357. https://doi.org/10.2307/2087176

Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. In *Proceedings of the 9th Python in Science Conference* (pp. 92–96). https://doi.org/10.25080/Majora-92bf1922-011

Streamlit. (n.d.). *Streamlit documentation*. https://docs.streamlit.io/

UK Government. (2021, January 4). *Prime Minister's statement on coronavirus (COVID-19): 4 January 2021*. https://www.gov.uk/government/speeches/prime-ministers-statement-on-coronavirus-covid-19-4-january-2021

Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., Burovski, E., Peterson, P., Weckesser, W., Bright, J., van der Walt, S. J., Brett, M., Wilson, J., Millman, K. J., Mayorov, N., Nelson, A. R. J., Jones, E., Kern, R., ... van Mulbregt, P. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods, 17*, 261–272. https://doi.org/10.1038/s41592-019-0686-2

Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., Fernández del Río, J., Wiebe, M., Peterson, P., ... Oliphant, T. E. (2020). Array programming with NumPy. *Nature, 585*(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2

McKinney, W. (2010). Data structures for statistical computing in Python. In S. van der Walt & J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference* (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-011
""")
