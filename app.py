"""
UK Road Collisions Dashboard (STATS19) - COM6103 Data Science Presentation
Data: Department for Transport, Road Safety Data, Open Government Licence v3.0
Run:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st
from scipy import stats
from sklearn.metrics import roc_auc_score

st.set_page_config(page_title="UK Road Collisions", page_icon="🚦", layout="wide")

DATA_DIR = Path(__file__).parent / "data"

# ---------------------------------------------------------------- code labels
# Based on the DfT STATS19 data guide. Check against the guide before submitting.
SEVERITY = {1: "Fatal", 2: "Serious", 3: "Slight"}
DAYS = {1: "Sunday", 2: "Monday", 3: "Tuesday", 4: "Wednesday",
        5: "Thursday", 6: "Friday", 7: "Saturday"}
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
LIGHT = {1: "Daylight", 4: "Dark - lit", 5: "Dark - unlit",
         6: "Dark - no lighting", 7: "Dark - lighting unknown"}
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
CASUALTY_CLASS = {1: "Driver / rider", 2: "Passenger", 3: "Pedestrian"}
CASUALTY_TYPE = {0: "Pedestrian", 1: "Cyclist", 2: "Motorcyclist", 3: "Motorcyclist",
                 4: "Motorcyclist", 5: "Motorcyclist", 23: "Motorcyclist", 97: "Motorcyclist",
                 8: "Car / taxi occupant", 9: "Car / taxi occupant",
                 10: "Bus / coach occupant", 11: "Bus / coach occupant",
                 19: "Van / goods vehicle", 20: "Van / goods vehicle",
                 21: "Van / goods vehicle", 98: "Van / goods vehicle",
                 22: "Mobility scooter / other", 90: "Mobility scooter / other"}

COLL_COLS = ["collision_index", "collision_year", "latitude", "longitude", "collision_severity",
             "number_of_vehicles", "number_of_casualties", "date", "day_of_week", "time",
             "road_type", "speed_limit", "light_conditions", "weather_conditions",
             "road_surface_conditions", "urban_or_rural_area"]
CAS_COLS = ["collision_index", "casualty_class", "sex_of_casualty", "age_band_of_casualty",
            "casualty_severity", "casualty_type", "casualty_imd_decile"]


# ---------------------------------------------------------------- data loading
def _read(pattern, cols):
    files = sorted(DATA_DIR.glob(pattern))
    if not files:
        return None
    frames = [pd.read_csv(f, usecols=lambda c: c in cols, low_memory=False) for f in files]
    return pd.concat(frames, ignore_index=True)


@st.cache_data(show_spinner="Loading and cleaning collisions...")
def load_collisions():
    df = _read("*collision*.csv", COLL_COLS)
    if df is None:
        return None
    df = df.drop_duplicates("collision_index")
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
    df["hour"] = pd.to_numeric(df["time"].astype(str).str[:2], errors="coerce")
    df = df.dropna(subset=["date", "hour"])
    df["hour"] = df["hour"].astype(int)
    df["month"] = df["date"].dt.month
    df["Severity"] = df["collision_severity"].map(SEVERITY)
    df["KSI"] = df["collision_severity"].isin([1, 2]).astype(int)  # killed or seriously injured
    df["Day"] = df["day_of_week"].map(DAYS)
    df["Light"] = df["light_conditions"].map(LIGHT).fillna("Unknown")
    df["Weather"] = df["weather_conditions"].map(WEATHER).fillna("Unknown")
    df["Surface"] = df["road_surface_conditions"].map(SURFACE).fillna("Unknown")
    df["Road type"] = df["road_type"].map(ROAD_TYPE).fillna("Unknown")
    df["Area"] = df["urban_or_rural_area"].map(AREA).fillna("Unknown")
    df["Speed limit"] = df["speed_limit"].where(df["speed_limit"].isin([20, 30, 40, 50, 60, 70]))
    df["Speed limit"] = df["Speed limit"].map(lambda v: f"{int(v)} mph" if pd.notna(v) else "Unknown")
    return df


@st.cache_data(show_spinner="Loading and cleaning casualties...")
def load_casualties():
    df = _read("*casualty*.csv", CAS_COLS)
    if df is None:
        return None
    df["Severity"] = df["casualty_severity"].map(SEVERITY)
    df["KSI"] = df["casualty_severity"].isin([1, 2]).astype(int)
    df["Sex"] = df["sex_of_casualty"].map(SEX)  # codes 9 / -1 become NaN (not reported)
    df["Age band"] = df["age_band_of_casualty"].map(AGE_BAND)
    df["Road user"] = df["casualty_type"].map(CASUALTY_TYPE)
    df["IMD decile"] = df["casualty_imd_decile"].where(df["casualty_imd_decile"].between(1, 10))
    return df


coll = load_collisions()
cas = load_casualties()

st.title("🚦 What makes a road collision serious?")
st.caption("Great Britain, police-reported injury collisions (STATS19). "
           "Source: Department for Transport, Open Government Licence v3.0.")

if coll is None:
    st.error("No collision data found. Put the DfT CSVs in a folder called `data/` next to "
             "`app.py` (file names must contain 'collision' and 'casualty'). See README.md.")
    st.stop()

# ---------------------------------------------------------------- sidebar filters
st.sidebar.header("Filters")
years = sorted(coll["collision_year"].unique())
sel_years = st.sidebar.multiselect("Year", years, default=years)
sel_area = st.sidebar.multiselect("Area", ["Urban", "Rural"], default=["Urban", "Rural"])
sel_speed = st.sidebar.multiselect(
    "Speed limit", sorted(coll["Speed limit"].unique()), default=sorted(coll["Speed limit"].unique()))
sel_light = st.sidebar.multiselect(
    "Light conditions", sorted(coll["Light"].unique()), default=sorted(coll["Light"].unique()))

f = coll[coll["collision_year"].isin(sel_years) & coll["Area"].isin(sel_area)
         & coll["Speed limit"].isin(sel_speed) & coll["Light"].isin(sel_light)]
if f.empty:
    st.warning("No collisions match these filters.")
    st.stop()

tab_over, tab_when, tab_cond, tab_model, tab_who, tab_map, tab_ethics = st.tabs(
    ["Overview", "When", "Conditions (tests)", "Model", "Who is affected", "Map", "Legal & ethics"])

# ---------------------------------------------------------------- overview
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Collisions", f"{len(f):,}")
    c2.metric("Fatal", f"{(f['collision_severity'] == 1).sum():,}")
    c3.metric("Killed or seriously injured", f"{f['KSI'].mean():.1%} of collisions")
    c4.metric("Casualties", f"{int(f['number_of_casualties'].sum()):,}")

    by_year = f.groupby(["collision_year", "Severity"]).size().reset_index(name="Collisions")
    fig = px.bar(by_year, x="collision_year", y="Collisions", color="Severity",
                 category_orders={"Severity": ["Fatal", "Serious", "Slight"]},
                 color_discrete_map={"Fatal": "#7f1d1d", "Serious": "#d97706", "Slight": "#94a3b8"},
                 title="Collisions per year by severity")
    fig.update_xaxes(type="category", title="Year")
    st.plotly_chart(fig, width="stretch")
    st.caption("Severity is the worst injury in the collision. Slight collisions dominate; "
               "fatal ones are a small share, so check the y-axis before comparing years.")

# ---------------------------------------------------------------- when
with tab_when:
    heat = f.groupby(["Day", "hour"]).size().reset_index(name="n")
    pivot = heat.pivot(index="Day", columns="hour", values="n").reindex(DAY_ORDER).fillna(0)
    fig = px.imshow(pivot, aspect="auto", color_continuous_scale="Blues",
                    labels=dict(x="Hour of day", y="", color="Collisions"),
                    title="Collisions by day of week and hour")
    st.plotly_chart(fig, width="stretch")

    hr = f.groupby("hour").agg(n=("KSI", "size"), ksi=("KSI", "mean")).reset_index()
    fig2 = px.line(hr, x="hour", y="ksi", markers=True,
                   title="Share of collisions that are fatal or serious, by hour",
                   labels={"hour": "Hour of day", "ksi": "KSI share"})
    fig2.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig2, width="stretch")
    st.caption("The busiest hours (commuting) are not the most dangerous: "
               "the KSI share peaks late at night when traffic is lighter.")

    monthly = f.set_index("date").resample("MS").size().reset_index(name="Collisions")
    fig3 = px.line(monthly, x="date", y="Collisions", title="Collisions per month")
    st.plotly_chart(fig3, width="stretch")

# ---------------------------------------------------------------- conditions + tests
FACTORS = {"Light": "Light", "Weather": "Weather", "Surface": "Surface",
           "Speed limit": "Speed limit", "Road type": "Road type", "Area": "Area"}

with tab_cond:
    st.markdown("**Question:** do road and environment conditions change the chance a collision "
                "is serious or fatal? Each test asks whether severity is *independent* of the factor.")
    rows = []
    for name, col in FACTORS.items():
        d = f[f[col] != "Unknown"]
        ct = pd.crosstab(d[col], d["KSI"])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        rows.append({"Factor": name, "Chi-square": round(chi2, 1), "df": dof,
                     "p-value": "<0.001" if p < 0.001 else f"{p:.3f}", "Cramer's V": round(v, 3)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("With hundreds of thousands of rows almost everything is 'significant', so "
               "look at Cramer's V (effect size: ~0.1 small, ~0.3 medium) rather than p alone.")

    pick = st.selectbox("Show the KSI share for", list(FACTORS))
    d = f[f[FACTORS[pick]] != "Unknown"]
    g = d.groupby(FACTORS[pick]).agg(KSI_share=("KSI", "mean"), n=("KSI", "size")).reset_index()
    g = g[g["n"] >= 30].sort_values("KSI_share", ascending=False)
    fig = px.bar(g, x=FACTORS[pick], y="KSI_share", hover_data=["n"],
                 title=f"Share of collisions that are fatal/serious by {pick.lower()}")
    fig.update_yaxes(tickformat=".0%", title="KSI share")
    st.plotly_chart(fig, width="stretch")
    st.caption("Groups with fewer than 30 collisions are hidden because their rates are unreliable.")

# ---------------------------------------------------------------- model
with tab_model:
    st.markdown("**Logistic regression** predicts the odds a collision is fatal/serious from "
                "conditions. An odds ratio above 1 means *higher* odds than the reference group.")
    REFS = {"Light": "Daylight", "Weather": "Fine", "Surface": "Dry",
            "Speed limit": "30 mph", "Road type": "Single carriageway", "Area": "Urban"}
    m = f.copy()
    for k in REFS:
        m = m[m[k] != "Unknown"]
    m = m[m["Surface"].isin(["Dry", "Wet or damp", "Frost or ice", "Snow"])]  # rare levels dropped
    if len(m) > 300_000:
        m = m.sample(300_000, random_state=42)
    if len(m) < 500:
        st.info("Not enough rows after filtering to fit a model.")
    else:
        names = {k: k.replace(" ", "_").lower() for k in REFS}
        for k, ref in REFS.items():
            levels = [ref] + sorted(x for x in m[k].unique() if x != ref)
            m[names[k]] = pd.Categorical(m[k], categories=levels)
        formula = "KSI ~ " + " + ".join(names.values())
        train = m.sample(frac=0.7, random_state=1)
        test = m.drop(train.index)
        try:
            model = smf.logit(formula, data=train).fit(disp=False, maxiter=100)
            auc = roc_auc_score(test["KSI"], model.predict(test))
            ci = model.conf_int()
            res = pd.DataFrame({"term": model.params.index, "OR": np.exp(model.params.values),
                                "lo": np.exp(ci[0].values), "hi": np.exp(ci[1].values)})
            res = res[res["term"] != "Intercept"].copy()
            res["label"] = res["term"].str.replace(r"\[T\.", ": ", regex=True).str.rstrip("]")
            res = res.sort_values("OR")
            fig = go.Figure(go.Scatter(
                x=res["OR"], y=res["label"], mode="markers",
                error_x=dict(type="data", symmetric=False,
                             array=res["hi"] - res["OR"], arrayminus=res["OR"] - res["lo"])))
            fig.add_vline(x=1, line_dash="dash")
            fig.update_layout(title="Odds ratios with 95% confidence intervals",
                              xaxis_title="Odds ratio (log scale)", xaxis_type="log",
                              height=max(450, 22 * len(res)))
            st.plotly_chart(fig, width="stretch")
            base = test["KSI"].mean()
            c1, c2, c3 = st.columns(3)
            c1.metric("Test-set AUC", f"{auc:.3f}", help="0.5 = no better than guessing")
            c2.metric("Baseline KSI rate", f"{base:.1%}")
            c3.metric("Pseudo R-squared", f"{model.prsquared:.3f}")
            st.caption("Reference groups: " + ", ".join(f"{k} = {v}" for k, v in REFS.items()) +
                       ". Model fitted on 70% of the data and scored on the unseen 30%. "
                       "A modest AUC means conditions explain only part of severity: "
                       "who is involved (e.g. pedestrians, motorcyclists) matters a lot.")
        except Exception as e:  # singular matrix etc. after heavy filtering
            st.warning(f"Model could not be fitted with the current filters: {e}")

# ---------------------------------------------------------------- who is affected
with tab_who:
    if cas is None:
        st.info("Add the casualty CSV to the `data/` folder to see this tab.")
    else:
        c = cas[cas["collision_index"].isin(f["collision_index"])]
        st.warning("**Read with care:** this shows how *severe* injuries are for each group, "
                   "not how *risky* travel is. We have no data on how much each group travels "
                   "(exposure), so a group with more casualties may simply travel more.")
        dim = st.selectbox("Break down severity by", ["Road user", "Age band", "Sex", "IMD decile"])
        d = c.dropna(subset=[dim])
        g = d.groupby(dim).agg(KSI_share=("KSI", "mean"), n=("KSI", "size")).reset_index()
        order = AGE_ORDER if dim == "Age band" else None
        fig = px.bar(g, x=dim, y="KSI_share", hover_data=["n"],
                     category_orders={dim: order} if order else None,
                     title=f"Share of casualties killed or seriously injured, by {dim.lower()}")
        fig.update_yaxes(tickformat=".0%", title="KSI share")
        st.plotly_chart(fig, width="stretch")
        missing = c[dim].isna().mean()
        st.caption(f"{missing:.1%} of casualties have no recorded value for this field and are excluded. "
                   "IMD decile 1 = most deprived 10% of areas, 10 = least deprived (where the casualty lives).")
        if dim == "Sex":
            ct = pd.crosstab(d["Sex"], d["KSI"])
            chi2, p, _, _ = stats.chi2_contingency(ct)
            st.write(f"Chi-square test of sex vs severity: chi2 = {chi2:.1f}, "
                     f"p {'< 0.001' if p < 0.001 else '= ' + format(p, '.3f')}")
        st.caption("Not recorded in STATS19: ethnicity, disability, income, or whether the "
                   "casualty was travelling for work. We cannot say anything about those groups.")

# ---------------------------------------------------------------- map
with tab_map:
    sev_pick = st.multiselect("Severity to plot", ["Fatal", "Serious", "Slight"], default=["Fatal"])
    mp = f[f["Severity"].isin(sev_pick)].dropna(subset=["latitude", "longitude"])
    if len(mp) > 10_000:
        mp = mp.sample(10_000, random_state=0)
        st.caption("Showing a random sample of 10,000 points for speed.")
    if mp.empty:
        st.info("Nothing to plot.")
    else:
        fig = px.scatter_map(mp, lat="latitude", lon="longitude", color="Severity",
                             hover_data=["date", "Speed limit", "Light"], zoom=5,
                             height=650, map_style="carto-positron")
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- legal & ethics
with tab_ethics:
    st.markdown("""
### Data source and licence
Department for Transport, *Road Safety Data* (STATS19), published under the
**Open Government Licence v3.0**. Attribution is required and is given on this page.

### Legal (UK GDPR / Data Protection Act 2018)
The open files contain **no names, addresses or vehicle registrations**. Location is
given as coordinates and a small-area code, and age as a band. The DfT withholds
sensitive fields (e.g. contributory factors). Re-identification risk is low but not zero for
rare events in small areas, so the map shows a sample and no individual narratives.

### Ethics
Open, anonymised government data about people, with no contact or intervention,
so no Research Ethics Committee approval was needed (confirmed with module leader: **TODO**).
Results describe patterns, not blame: fatal collisions involve real people, so they are
presented respectfully and without sensationalising.

### Equality and diversity: who the data leaves out
- **Under-reporting:** only collisions reported to the police are included. Cyclist and
  minor injuries are heavily under-reported, so cyclists and pedestrians are under-counted.
- **Missing characteristics:** no ethnicity, disability or income recorded. Deprivation is
  only an area-level proxy (IMD decile of home address).
- **Exposure bias:** casualty counts are not risk. Without distance travelled per group we
  cannot say who is *more at risk*.
- **Severity definition changed:** some police forces moved to injury-based severity reporting,
  which shifted reported severity. This analysis uses the reported severity as published and
  does not apply the DfT adjustment, so trends across years should be read cautiously.
- **Observational data:** associations are not causes; confounding (e.g. fast roads are
  also rural and unlit) is only partly controlled by the regression.
""")
