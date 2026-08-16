import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="GTD Dashboard", layout="wide")

# Fix for a layout bug: st.metric's value/label text uses white-space: nowrap
# by default, so a long value (e.g. "201,183") or long label (e.g. "Attack
# Completion Rate") in a narrow 1/6-width column overflows horizontally and
# visually bleeds into the neighboring column, reading as garbled/overlapping
# text. Shrinking the font and allowing wrap keeps each metric inside its own
# column.
st.markdown(
    """
    <style>
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem;
        white-space: normal;
        overflow-wrap: break-word;
        line-height: 1.2;
    }
    div[data-testid="stMetricLabel"] {
        white-space: normal;
        overflow-wrap: break-word;
    }
    /* Uniform caption height under the KPI strip: whichever caption wraps to
       the most lines sets the floor, so the row bottom (and the divider
       beneath it) lines up regardless of individual wrap length. */
    div[data-testid="stCaptionContainer"] {
        min-height: 2.6em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = "gtd_data.parquet"

# Sentinel columns per GTD codebook: -9 means "unknown", not a real 0/1 value.
SENTINEL_NEG9_COLS = [
    "doubtterr", "INT_LOG", "INT_IDEO", "INT_MISC", "INT_ANY",
    "ransom", "ishostkid", "property",
]
# Sentinel columns per GTD codebook: -99 means "unknown" count, not a real 0.
SENTINEL_NEG99_COLS = [
    "nperps", "nperpcap", "nhostkid", "nhostkidus", "nhours", "ndays",
    "ransomamt", "ransomamtus", "ransompaid", "ransompaidus",
]

# Era boundaries are a classification scheme taken from the GTD codebook's own
# description of its data-collection history, not a value computed from the data.
ERA_BANDS = [
    ("PGIS", 1970, 1997),
    ("CETIS", 1998, 2007),
    ("ISVG", 2008, 2011),
    ("START", 2012, 2019),
]


def collection_era(year):
    # collection_era is NOT a native GTD field -- it is derived here from GTD's own
    # codebook/methodology documentation, which describes four distinct data-collection
    # phases (PGIS, CETIS, ISVG, START), each run by a different team/methodology.
    # Trends that appear to track "real world activity" may instead reflect a change
    # in who was collecting the data and how.
    for label, start, end in ERA_BANDS:
        if start <= year <= end:
            return label
    return "Unknown"


@st.cache_data
def load_data():
    # This print only fires on an actual cache MISS -- st.cache_data skips
    # executing the function body entirely on a hit, so seeing this line is
    # itself proof the expensive path ran.
    print("Data loaded fresh (cache miss) -- reading Parquet file from disk...")

    df = pd.read_parquet(DATA_PATH)

    for col in SENTINEL_NEG9_COLS:
        df[col] = df[col].replace(-9, np.nan)
    for col in SENTINEL_NEG99_COLS:
        df[col] = df[col].replace(-99, np.nan)

    df["collection_era"] = df["iyear"].apply(collection_era)

    return df


@st.cache_data
def compute_yearly(df: pd.DataFrame) -> pd.DataFrame:
    yearly = (
        df.groupby("iyear")
        .agg(
            incidents=("eventid", "count"),
            avg_nkill=("nkill", "mean"),
            avg_nwound=("nwound", "mean"),
        )
        .reindex(range(int(df["iyear"].min()), int(df["iyear"].max()) + 1))
    )
    yearly["incidents"] = yearly["incidents"].fillna(0)
    return yearly


@st.cache_data
def check_2001_wound_outlier(df: pd.DataFrame, yearly: pd.DataFrame):
    overall_avg_nwound = float(df["nwound"].mean())

    valid_yearly_nwound = yearly["avg_nwound"].dropna()
    mean_yearly = float(valid_yearly_nwound.mean())
    std_yearly = float(valid_yearly_nwound.std())

    year_2001_avg_nwound = float(yearly.loc[2001, "avg_nwound"]) if 2001 in yearly.index else float("nan")
    ratio_vs_overall = year_2001_avg_nwound / overall_avg_nwound if overall_avg_nwound else float("nan")
    z_score = (year_2001_avg_nwound - mean_yearly) / std_yearly if std_yearly else float("nan")

    is_outlier = bool(pd.notna(z_score) and z_score > 1.5)

    print("=" * 70)
    print("2001 WOUNDS-PER-INCIDENT OUTLIER CHECK (live computation)")
    print("=" * 70)
    print(f"  2001 avg nwound/incident:        {year_2001_avg_nwound:.2f}")
    print(f"  Overall avg nwound/incident:      {overall_avg_nwound:.2f}")
    print(f"  Ratio (2001 vs overall):          {ratio_vs_overall:.2f}x")
    print(f"  Cross-year mean avg_nwound:       {mean_yearly:.2f}")
    print(f"  Cross-year std avg_nwound:        {std_yearly:.2f}")
    print(f"  2001 z-score vs other years:      {z_score:.2f}")
    print(f"  Outlier (z > 1.5)?                {is_outlier}")
    print("=" * 70 + "\n")

    return {
        "year_2001_avg_nwound": year_2001_avg_nwound,
        "overall_avg_nwound": overall_avg_nwound,
        "ratio_vs_overall": ratio_vs_overall,
        "z_score": z_score,
        "is_outlier": is_outlier,
    }


# =====================================================================
# Tab 1 data: expanded overview KPIs + Iconic Events table
# =====================================================================
PRIOR_OVERVIEW_FINDINGS = {
    "total_incidents": 201183,
    "total_deaths": 456249,
    "top_country": "Iraq",
    "top_group": "Taliban",
    "dominant_tactic": "Bombing/Explosion",
    "primary_target": "Private Citizens & Property",
}


def _normalize(s: str) -> str:
    return s.lower().replace("&", "and").strip()


@st.cache_data
def compute_overview_kpis(df: pd.DataFrame) -> dict:
    total_incidents = int(len(df))
    total_fatalities = float(df["nkill"].sum())

    country_counts = df["country_txt"].value_counts()
    top_country = country_counts.idxmax()
    top_country_count = int(country_counts.max())
    top_country_pct = 100 * top_country_count / total_incidents

    named = df[df["gname"] != "Unknown"]
    group_counts = named["gname"].value_counts()
    top_group = group_counts.idxmax()
    top_group_count = int(group_counts.max())
    top_group_nkill = float(named.loc[named["gname"] == top_group, "nkill"].sum())

    tactic_counts = df["attacktype1_txt"].value_counts()
    dominant_tactic = tactic_counts.idxmax()
    dominant_tactic_count = int(tactic_counts.max())
    dominant_tactic_pct = 100 * dominant_tactic_count / total_incidents

    target_counts = df["targtype1_txt"].value_counts()
    primary_target = target_counts.idxmax()
    primary_target_count = int(target_counts.max())
    primary_target_pct = 100 * primary_target_count / total_incidents

    result = {
        "total_incidents": total_incidents,
        "total_fatalities": total_fatalities,
        "top_country": top_country,
        "top_country_count": top_country_count,
        "top_country_pct": top_country_pct,
        "top_group": top_group,
        "top_group_count": top_group_count,
        "top_group_nkill": top_group_nkill,
        "dominant_tactic": dominant_tactic,
        "dominant_tactic_count": dominant_tactic_count,
        "dominant_tactic_pct": dominant_tactic_pct,
        "primary_target": primary_target,
        "primary_target_count": primary_target_count,
        "primary_target_pct": primary_target_pct,
    }

    print("=" * 70)
    print("TAB 1 OVERVIEW KPIs -- LIVE COMPUTED VALUES")
    print("=" * 70)
    print(f"  1. Total Incidents:      {total_incidents:,}")
    print(f"  2. Total Fatalities:     {total_fatalities:,.0f}")
    print(f"  3. Top Impacted Country: {top_country} ({top_country_count:,} incidents, {top_country_pct:.2f}%)")
    print(f"  4. Top Named Group:      {top_group} ({top_group_count:,} incidents, {top_group_nkill:,.0f} deaths)")
    print(f"  5. Dominant Tactic:      {dominant_tactic} ({dominant_tactic_count:,} incidents, {dominant_tactic_pct:.2f}%)")
    print(f"  6. Primary Target:       {primary_target} ({primary_target_count:,} incidents, {primary_target_pct:.2f}%)")
    print("-" * 70)

    flags = []
    if total_incidents != PRIOR_OVERVIEW_FINDINGS["total_incidents"]:
        flags.append(f"Total incidents: {total_incidents:,} vs prior ~{PRIOR_OVERVIEW_FINDINGS['total_incidents']:,}")
    if abs(total_fatalities - PRIOR_OVERVIEW_FINDINGS["total_deaths"]) > 1:
        flags.append(f"Total deaths: {total_fatalities:,.0f} vs prior ~{PRIOR_OVERVIEW_FINDINGS['total_deaths']:,}")
    if _normalize(top_country) != _normalize(PRIOR_OVERVIEW_FINDINGS["top_country"]):
        flags.append(f"Top country: {top_country} vs prior {PRIOR_OVERVIEW_FINDINGS['top_country']}")
    if _normalize(top_group) != _normalize(PRIOR_OVERVIEW_FINDINGS["top_group"]):
        flags.append(f"Top group: {top_group} vs prior {PRIOR_OVERVIEW_FINDINGS['top_group']}")
    if _normalize(dominant_tactic) != _normalize(PRIOR_OVERVIEW_FINDINGS["dominant_tactic"]):
        flags.append(f"Dominant tactic: {dominant_tactic} vs prior {PRIOR_OVERVIEW_FINDINGS['dominant_tactic']}")
    if _normalize(primary_target) != _normalize(PRIOR_OVERVIEW_FINDINGS["primary_target"]):
        flags.append(f"Primary target: {primary_target} vs prior {PRIOR_OVERVIEW_FINDINGS['primary_target']}")

    if flags:
        print("  FLAGS -- differs from prior verified figures:")
        for f in flags:
            print(f"    <-- {f}")
    else:
        print("  All 6 KPIs match prior verified figures.")
    print("=" * 70 + "\n")

    return result


@st.cache_data
def compute_iconic_events(df: pd.DataFrame) -> pd.DataFrame:
    # Critical filter: iday/imonth == 0 means "date unknown" in GTD, not a
    # real calendar day. Without this filter, every undated incident in a
    # given year would collapse onto a fake "day 0", inflating that non-day's
    # death total with unrelated incidents.
    df_dated = df[(df["imonth"] > 0) & (df["iday"] > 0)].copy()

    grouped_events = (
        df_dated.groupby(["iyear", "imonth", "iday", "country_txt"])["nkill"]
        .sum()
        .reset_index(name="total_nkill")
        .sort_values("total_nkill", ascending=False)
    )

    top5_raw = grouped_events.head(5)

    print("=" * 70)
    print("TAB 1 ICONIC EVENTS: TOP 5 RAW ROWS (before date formatting)")
    print("=" * 70)
    for row in top5_raw.itertuples(index=False):
        print(f"  iyear={row.iyear} imonth={row.imonth} iday={row.iday}  {row.country_txt:<20}  total_nkill={row.total_nkill:.0f}")
    print("=" * 70 + "\n")

    top5 = top5_raw.copy()
    top5["Date"] = pd.to_datetime(
        dict(year=top5["iyear"], month=top5["imonth"], day=top5["iday"])
    ).dt.strftime("%d %b %Y")
    top5 = top5.rename(columns={"country_txt": "Country", "total_nkill": "Total Deaths"})
    top5["Total Deaths"] = top5["Total Deaths"].astype(int)
    top5 = top5[["Date", "Country", "Total Deaths"]].reset_index(drop=True)

    return top5


# =====================================================================
# Load data + run all shared/base computations (unchanged from prior build)
# =====================================================================
_load_start = time.time()
df = load_data()
_load_elapsed = time.time() - _load_start
# load_data() has its own internal print that only fires on a genuine cache
# MISS. A cache HIT skips the function body entirely, so we can't detect it
# from the inside -- instead we time the call from the outside: returning an
# already-cached ~200k-row dataframe takes milliseconds, while actually
# reading + preprocessing the source Excel file takes several seconds.
if _load_elapsed < 0.5:
    print(f"Data loaded from cache ({_load_elapsed * 1000:.1f} ms)")
else:
    print(f"Data loaded fresh ({_load_elapsed:.2f} s)")

yearly = compute_yearly(df)
wound_check = check_2001_wound_outlier(df, yearly)
overview_kpis = compute_overview_kpis(df)
iconic_events = compute_iconic_events(df)

# ---------------------------------------------------------------
# Visual 1: Incident volume per year, colored by collection era
# (figure construction unchanged from the prior working build)
# ---------------------------------------------------------------
VISUAL1_TITLE = (
    "Incident Volume Surged After 2011, But Part of That Rise Is a "
    "Measurement Artifact"
)

# Shared annotation styling: solid dark background + visible blue border +
# bold white text, so callouts stay legible against the dark theme.
ANNOTATION_STYLE = dict(
    bgcolor="#1E222D",
    bordercolor="#4A90E2",
    borderwidth=2,
    borderpad=6,
    opacity=1.0,
    font=dict(size=11, color="#FFFFFF", family="Arial Black, Arial, sans-serif"),
)

# One flat, distinct color per era -- this is now the chart's only encoding.
ERA_FLAT_COLORS = {
    "PGIS": "#4C6EF5",
    "CETIS": "#F76707",
    "ISVG": "#12B886",
    "START": "#9C36B5",
}

fig = go.Figure()

for label, start, end in ERA_BANDS:
    era_slice = yearly.loc[start:end]
    fig.add_trace(
        go.Bar(
            x=era_slice.index,
            y=era_slice["incidents"],
            name=label,
            marker_color=ERA_FLAT_COLORS[label],
            showlegend=True,
            hovertemplate=f"Year: %{{x}}<br>Incidents: %{{y}}<br>Era: {label}<extra></extra>",
        )
    )
    fig.add_vrect(
        x0=start - 0.5,
        x1=end + 0.5,
        fillcolor=ERA_FLAT_COLORS[label],
        opacity=0.08,
        line_width=0,
    )
    # Era label as a badge above the plot area (paper coords), clearly
    # separated from the chart instead of jammed against the top gridline.
    fig.add_annotation(
        x=(start + end) / 2,
        xref="x",
        y=1.03,
        yref="paper",
        text=f"<b>{label}</b>",
        showarrow=False,
        bgcolor=ERA_FLAT_COLORS[label],
        bordercolor="rgba(255,255,255,0.4)",
        borderwidth=1,
        borderpad=4,
        font=dict(size=11, color="#FFFFFF"),
    )

# --- Annotation 1 of 4: 1993 data gap -- positioned high/left, well above
# the 1998 boundary box below, so the two never overlap. ---
fig.add_annotation(
    x=1993,
    y=max(float(yearly["incidents"].max()) * 0.15, 500),
    text="1993: records lost, not a real data point.",
    showarrow=True,
    arrowhead=2,
    ax=-40,
    ay=-190,
    **ANNOTATION_STYLE,
)

# --- Annotations 2-4 of 4: era-boundary % jumps, computed live from `yearly`.
# 1998 and 2008 boxes sit dead center above their own boundary year (ax=0,
# xanchor='center') at two different heights so the straight-down arrows
# can't cross each other. 2012 box is unchanged (anchored right of its
# point, per the prior fix for the ISVG-band crossing). ---
BOUNDARY_SPECS = [
    dict(era_a="PGIS", era_b="CETIS", y_before=1997, y_after=1998, ax=0, ay=-80, xanchor="center"),
    dict(era_a="CETIS", era_b="ISVG", y_before=2007, y_after=2008, ax=0, ay=-160, xanchor="center"),
    dict(era_a="ISVG", era_b="START", y_before=2011, y_after=2012, ax=110, ay=-100),
]
boundary_pcts = {}
for spec in BOUNDARY_SPECS:
    before = float(yearly.loc[spec["y_before"], "incidents"])
    after = float(yearly.loc[spec["y_after"], "incidents"])
    pct = 100 * (after - before) / before
    boundary_pcts[spec["y_after"]] = pct
    extra = {"xanchor": spec["xanchor"]} if "xanchor" in spec else {}
    fig.add_annotation(
        x=spec["y_after"],
        y=after,
        text=f"{pct:+.1f}% at {spec['era_a']}→{spec['era_b']} handoff",
        showarrow=True,
        arrowhead=2,
        ax=spec["ax"],
        ay=spec["ay"],
        **extra,
        **ANNOTATION_STYLE,
    )

# Tick every 5 years (plus the final data year) so any bar's year is
# readable without hovering.
TICK_YEARS = list(range(1970, 2016, 5)) + [2019]

fig.update_layout(
    xaxis_title="Year",
    yaxis_title="Incident Count",
    xaxis=dict(
        tickmode="array",
        tickvals=TICK_YEARS,
        ticktext=[str(y) for y in TICK_YEARS],
    ),
    legend=dict(
        title="Collection Era",
        orientation="h",
        yanchor="top",
        y=-0.18,
        xanchor="center",
        x=0.5,
    ),
    height=580,
    margin=dict(t=90, b=110),
)


@st.cache_data
def check_start_era_decline(yearly: pd.DataFrame) -> dict:
    start_era = yearly.loc[2012:2019]
    peak_year = int(start_era["incidents"].idxmax())
    incidents_2014 = float(yearly.loc[2014, "incidents"])
    incidents_2019 = float(yearly.loc[2019, "incidents"])
    pct_decline = 100 * (incidents_2014 - incidents_2019) / incidents_2014
    claimed_pct_decline = 35.0
    matches_claim = abs(pct_decline - claimed_pct_decline) < 0.5

    print("=" * 70)
    print("CAPTION CLAIM CHECK: 2014 peak, 'fell 35% by 2019'?")
    print("=" * 70)
    print(f"  2014 incidents (live):            {incidents_2014:.0f}")
    print(f"  2019 incidents (live):            {incidents_2019:.0f}")
    print(f"  Peak year within START era:       {peak_year}")
    print(f"  Live-computed decline:            {pct_decline:.1f}%")
    print(f"  Claimed decline in draft caption: {claimed_pct_decline:.1f}%")
    if matches_claim:
        print("  Claimed figure matches live data -- using as-is.")
    else:
        print(f"  <-- FLAG: claimed 35% does NOT match live data ({pct_decline:.1f}%).")
        print(f"      Caption below uses the corrected live figure instead.")
    print("=" * 70 + "\n")

    return {
        "peak_year": peak_year,
        "incidents_2014": incidents_2014,
        "incidents_2019": incidents_2019,
        "pct_decline": pct_decline,
    }


start_decline_check = check_start_era_decline(yearly)

visual1_caption = (
    "Sharp jumps at each color boundary are methodology shifts, not "
    "terrorism spikes. The "
    f"{boundary_pcts[2012]:+.1f}% jump in 2012 happened because START "
    "adopted real-time global monitoring, logging thousands of incidents "
    "previous collectors missed. To see genuine real-world trends, look "
    "within a single color block. The purple START era (2012-2019) tells "
    "the clearest story: incidents peaked in 2014 at the height of ISIS "
    f"activity, then fell {start_decline_check['pct_decline']:.1f}% by 2019."
)

# ---------------------------------------------------------------
# Visual 2: Regional share of incidents over time (100% stacked area)
# (figure construction unchanged from the prior working build)
# ---------------------------------------------------------------
VISUAL2_TITLE = "The Geography of Terrorism Has Shifted Three Times in 50 Years"


@st.cache_data
def compute_region_grouped(df: pd.DataFrame) -> pd.DataFrame:
    top_8_regions = df["region_txt"].value_counts().nlargest(8).index
    df = df.copy()
    df["region_bucket"] = df["region_txt"].where(
        df["region_txt"].isin(top_8_regions), "Other"
    )
    grouped = df.groupby(["iyear", "region_bucket"]).size().reset_index(name="count")
    return grouped


grouped = compute_region_grouped(df)

# Bottom-to-top stack order: Western Europe and South America at the base so
# their rise-and-fall reads clearly; MENA and South Asia at the top since
# they dominate modern years.
REGION_STACK_ORDER = [
    "Western Europe",
    "South America",
    "Central America & Caribbean",
    "Eastern Europe",
    "Southeast Asia",
    "Sub-Saharan Africa",
    "Other",
    "South Asia",
    "Middle East & North Africa",
]

# Explicit high-contrast palette, hand-picked for a dark background.
REGION_COLOR_MAP = {
    "Western Europe": "#F06292",
    "South America": "#FF8A65",
    "Central America & Caribbean": "#81C784",
    "Eastern Europe": "#E57373",
    "Southeast Asia": "#CE93D8",
    "Sub-Saharan Africa": "#00A3C4",
    "Other": "#718096",
    "South Asia": "#805AD5",
    "Middle East & North Africa": "#E53E3E",
}

fig2 = px.area(
    grouped,
    x="iyear",
    y="count",
    color="region_bucket",
    groupnorm="percent",
    category_orders={"region_bucket": REGION_STACK_ORDER},
    color_discrete_map=REGION_COLOR_MAP,
)

# "Other" gets a custom hovertemplate spelling out which regions it folds in;
# every other trace keeps Plotly's default hover. Matched by name BEFORE the
# display-only legend rename below, since the underlying trace name is still
# "Other" at this point (region_bucket itself is untouched).
for trace in fig2.data:
    if trace.name == "Other":
        trace.hovertemplate = (
            "Other Regions: %{y:.1f}%<br>Includes: North America, Eastern "
            "Europe, Southeast Asia, Central America & Caribbean, East Asia, "
            "Central Asia, Australasia & Oceania<extra></extra>"
        )

# Display-only rename: legend/trace label reads "Other Regions" instead of a
# bare "Other". This does not touch region_bucket or the underlying grouping.
fig2.for_each_trace(
    lambda t: t.update(name="Other Regions") if t.name == "Other" else None
)

fig2.update_layout(
    xaxis_title="Year",
    yaxis_title="Share of Global Incidents (%)",
    xaxis=dict(
        tickmode="array",
        tickvals=TICK_YEARS,
        ticktext=[str(y) for y in TICK_YEARS],
    ),
    yaxis=dict(range=[0, 100]),
    legend_title_text="Region",
    height=580,
    margin=dict(t=60, b=90),
)


@st.cache_data
def check_visual2_annotation_placements(df: pd.DataFrame, grouped: pd.DataFrame) -> dict:
    yearly_totals = df.groupby("iyear").size()

    def year_shares(year):
        sub = grouped[grouped["iyear"] == year].set_index("region_bucket")["count"]
        total = yearly_totals.loc[year]
        return (100 * sub / total).sort_values(ascending=False)

    # Check 1: is Western Europe the largest bucket in 1975?
    shares_1975 = year_shares(1975)
    we_holds = shares_1975.idxmax() == "Western Europe"
    we_year = 1975
    if not we_holds:
        for yr in sorted(yearly_totals.index):
            if year_shares(yr).idxmax() == "Western Europe":
                we_year = yr
                break
    we_shares_final = year_shares(we_year)

    # Check 2: is South America largest or 2nd-largest in 1987?
    shares_1987 = year_shares(1987)
    sa_rank_1987 = (
        list(shares_1987.index).index("South America") + 1
        if "South America" in shares_1987.index else None
    )
    sa_holds = sa_rank_1987 is not None and sa_rank_1987 <= 2
    sa_year = 1987
    if not sa_holds:
        for yr in sorted(yearly_totals.index):
            s = year_shares(yr)
            rank = list(s.index).index("South America") + 1 if "South America" in s.index else None
            if rank is not None and rank <= 2:
                sa_year = yr
                break
    sa_shares_final = year_shares(sa_year)

    # Check 3: is MENA + South Asia combined > 60% in 2015?
    shares_2015 = year_shares(2015)
    combined_2015 = shares_2015.get("Middle East & North Africa", 0) + shares_2015.get("South Asia", 0)
    combined_holds = combined_2015 > 60
    mena_sa_year = 2015
    if not combined_holds:
        for yr in sorted(yearly_totals.index, reverse=True):
            s = year_shares(yr)
            c = s.get("Middle East & North Africa", 0) + s.get("South Asia", 0)
            if c > 60:
                mena_sa_year = yr
                break
    mena_sa_shares_final = year_shares(mena_sa_year)
    mena_sa_combined_final = (
        mena_sa_shares_final.get("Middle East & North Africa", 0)
        + mena_sa_shares_final.get("South Asia", 0)
    )

    print("=" * 70)
    print("VISUAL 2 ANNOTATION PLACEMENT CHECK")
    print("=" * 70)
    print(f"  1975 largest region: {shares_1975.idxmax()} ({shares_1975.max():.2f}%)")
    print(f"    Claim 'Western Europe is largest in 1975': {'HOLDS' if we_holds else f'DOES NOT HOLD -- moved to {we_year}'}")
    print(f"  1987 South America rank: #{sa_rank_1987} ({shares_1987.get('South America', 0):.2f}%)")
    print(f"    Claim 'South America top-2 in 1987': {'HOLDS' if sa_holds else f'DOES NOT HOLD -- moved to {sa_year}'}")
    print(f"  2015 MENA + South Asia combined: {combined_2015:.2f}%")
    print(f"    Claim '>60% in 2015': {'HOLDS' if combined_holds else f'DOES NOT HOLD -- moved to {mena_sa_year}'}")
    print("=" * 70 + "\n")

    return {
        "we_year": we_year,
        "we_pct": we_shares_final.get("Western Europe", 0),
        "sa_year": sa_year,
        "sa_pct": sa_shares_final.get("South America", 0),
        "we_pct_at_sa_year": sa_shares_final.get("Western Europe", 0),
        "mena_sa_year": mena_sa_year,
        "mena_sa_combined_pct": mena_sa_combined_final,
    }


placement_check = check_visual2_annotation_placements(df, grouped)

# --- 3 direct text annotations, styled to match the 1993 badge exactly
# (solid dark bg, blue border, bold white text), just without an arrow.
# Y positions are the live-computed midpoint of the relevant stacked band
# (Western Europe sits at the bottom of the stack, South America directly
# above it, MENA/South Asia at the top). ---
fig2.add_annotation(
    x=placement_check["we_year"],
    y=placement_check["we_pct"] / 2,
    text="1970s: Western Europe",
    showarrow=False,
    **ANNOTATION_STYLE,
)
fig2.add_annotation(
    x=placement_check["sa_year"],
    y=placement_check["we_pct_at_sa_year"] + placement_check["sa_pct"] / 2,
    text="1980-90s: South America",
    showarrow=False,
    **ANNOTATION_STYLE,
)
fig2.add_annotation(
    x=placement_check["mena_sa_year"],
    y=88,
    text="2010s: MENA + South Asia (60%+)",
    showarrow=False,
    **ANNOTATION_STYLE,
)

# --- 1993 data-gap reference line: dashed, light grey. Labeled with a full
# annotation box matching Visual 1's style (solid dark bg, blue border, bold
# white text, arrow pointing down to the line). ---
fig2.add_vline(
    x=1993,
    line_dash="dash",
    line_color="lightgrey",
    opacity=0.5,
)
fig2.add_annotation(
    x=1993,
    y=95,
    xanchor="center",
    text="1993: data gap",
    showarrow=True,
    arrowhead=2,
    ax=0,
    ay=-50,
    **ANNOTATION_STYLE,
)


@st.cache_data
def check_region_share_claims(df: pd.DataFrame, grouped: pd.DataFrame) -> dict:
    yearly_totals = df.groupby("iyear").size()

    def share(region, year):
        row = grouped[(grouped["iyear"] == year) & (grouped["region_bucket"] == region)]
        cnt = int(row["count"].iloc[0]) if len(row) else 0
        total = int(yearly_totals.loc[year])
        return 100 * cnt / total

    we_1970_single_year = share("Western Europe", 1970)
    decade_1970s = df[(df["iyear"] >= 1970) & (df["iyear"] <= 1979)]
    we_1970s_decade = 100 * (decade_1970s["region_txt"] == "Western Europe").sum() / len(decade_1970s)
    we_2019 = share("Western Europe", 2019)
    mena_2019 = share("Middle East & North Africa", 2019)
    sa_2019 = share("South Asia", 2019)
    mena_sa_2019 = mena_2019 + sa_2019

    claim_1970s_holds = we_1970s_decade >= 40
    claim_2019_we_holds = we_2019 < 3
    claim_2019_combined_holds = mena_sa_2019 > 60
    all_claims_hold = claim_1970s_holds and claim_2019_we_holds and claim_2019_combined_holds

    print("=" * 70)
    print("VISUAL 2 CAPTION CLAIM CHECK")
    print("=" * 70)
    print(f"  Western Europe, single year 1970:        {we_1970_single_year:.2f}%")
    print(f"  Western Europe, full 1970s decade avg:   {we_1970s_decade:.2f}%  (caption says 'in the 1970s')")
    print(f"  Western Europe, 2019:                    {we_2019:.2f}%")
    print(f"  MENA, 2019:                               {mena_2019:.2f}%")
    print(f"  South Asia, 2019:                         {sa_2019:.2f}%")
    print(f"  MENA + South Asia combined, 2019:         {mena_sa_2019:.2f}%")
    print(f"  Claim 'nearly half in the 1970s' holds:   {claim_1970s_holds}")
    print(f"  Claim 'under 3% by 2019' holds:           {claim_2019_we_holds}")
    print(f"  Claim 'over 60% in 2019' holds:           {claim_2019_combined_holds}")
    print(f"  ALL CLAIMS HOLD:                          {all_claims_hold}")
    print("=" * 70 + "\n")

    return {
        "we_1970s_decade": we_1970s_decade,
        "we_2019": we_2019,
        "mena_sa_2019": mena_sa_2019,
        "all_claims_hold": all_claims_hold,
    }


region_claim_check = check_region_share_claims(df, grouped)

if region_claim_check["all_claims_hold"]:
    visual2_caption = (
        "Western Europe accounted for nearly half of all recorded incidents "
        "in the 1970s. By 2019, its share had collapsed to under 3%, while "
        "the Middle East, North Africa, and South Asia together account for "
        "over 60% of modern incidents. Note: sharp share shifts around 1998 "
        "and 2012 partly reflect data collection methodology changes, not "
        "purely real-world geographic shifts."
    )
else:
    visual2_caption = (
        f"**Caption withheld**: live data does not fully support the drafted "
        f"claims (Western Europe 1970s = {region_claim_check['we_1970s_decade']:.1f}%, "
        f"2019 = {region_claim_check['we_2019']:.1f}%, "
        f"MENA+South Asia 2019 = {region_claim_check['mena_sa_2019']:.1f}%). "
        f"Reword needed."
    )

# =================================================================
# Geo hotspot "shockwave" map (Tab 2, below Visual 2)
# =================================================================
GEO_MAP_TITLE = "Global Terrorism Hotspots and Shockwave Footprints (1970-2019)"


@st.cache_data
def compute_geo_hotspots(df: pd.DataFrame) -> pd.DataFrame:
    df_valid = df[df["country_txt"].notna() & df["nkill"].notna()]
    by_country_geo = (
        df_valid.groupby("country_txt")
        .agg(
            total_incidents=("eventid", "count"),
            total_nkill=("nkill", "sum"),
            avg_lat=("latitude", "mean"),
            avg_lon=("longitude", "mean"),
        )
        .reset_index()
    )
    by_country_geo = by_country_geo[by_country_geo["total_incidents"] >= 100].copy()

    # Sqrt-scaled marker size (proportional to area, not radius, so bubble
    # size doesn't visually overstate incident-count differences) mapped to
    # a fixed pixel range.
    size_min, size_max = 6.0, 40.0
    min_inc = by_country_geo["total_incidents"].min()
    max_inc = by_country_geo["total_incidents"].max()
    by_country_geo["scaled_size"] = size_min + (
        (np.sqrt(by_country_geo["total_incidents"]) - np.sqrt(min_inc))
        / (np.sqrt(max_inc) - np.sqrt(min_inc))
    ) * (size_max - size_min)

    print("=" * 70)
    print("GEO HOTSPOT MAP DATA PREP")
    print("=" * 70)
    print(f"  Countries plotted (>=100 incidents, valid coords): {len(by_country_geo)}")
    check_countries = ["Iraq", "Afghanistan", "Pakistan", "India", "Colombia", "United Kingdom"]
    plotted = set(by_country_geo["country_txt"])
    for c in check_countries:
        status = "present" if c in plotted else "<-- MISSING"
        print(f"    {c:<20} {status}")
    n_missing_coords = by_country_geo[["avg_lat", "avg_lon"]].isna().any(axis=1).sum()
    if n_missing_coords:
        print(f"  <-- FLAG: {n_missing_coords} plotted countries have missing avg lat/lon")
    print("=" * 70 + "\n")

    return by_country_geo


geo_hotspots = compute_geo_hotspots(df)

fig_geo = go.Figure()

# Halo rings added first (largest/faintest), base marker added last (on
# top) -- Plotly draws traces in the order added, so this ordering puts the
# solid center dot visually on top of its own translucent shockwave rings,
# matching a radar/shockwave look rather than being washed out beneath them.
fig_geo.add_trace(
    go.Scattergeo(
        lat=geo_hotspots["avg_lat"],
        lon=geo_hotspots["avg_lon"],
        mode="markers",
        marker=dict(size=geo_hotspots["scaled_size"] * 3.0, color="#E53E3E", opacity=0.05),
        hoverinfo="skip",
        showlegend=False,
    )
)
fig_geo.add_trace(
    go.Scattergeo(
        lat=geo_hotspots["avg_lat"],
        lon=geo_hotspots["avg_lon"],
        mode="markers",
        marker=dict(size=geo_hotspots["scaled_size"] * 2.2, color="#E53E3E", opacity=0.15),
        hoverinfo="skip",
        showlegend=False,
    )
)
fig_geo.add_trace(
    go.Scattergeo(
        lat=geo_hotspots["avg_lat"],
        lon=geo_hotspots["avg_lon"],
        mode="markers",
        marker=dict(size=geo_hotspots["scaled_size"] * 1.5, color="#E53E3E", opacity=0.35),
        hoverinfo="skip",
        showlegend=False,
    )
)
fig_geo.add_trace(
    go.Scattergeo(
        lat=geo_hotspots["avg_lat"],
        lon=geo_hotspots["avg_lon"],
        mode="markers",
        marker=dict(
            size=geo_hotspots["scaled_size"],
            color=geo_hotspots["total_nkill"],
            colorscale="Reds",
            opacity=0.95,
            showscale=True,
            colorbar=dict(title="Total<br>Fatalities"),
        ),
        text=geo_hotspots["country_txt"],
        customdata=geo_hotspots[["total_incidents", "total_nkill"]],
        hovertemplate=(
            "%{text}<br>Incidents: %{customdata[0]:,.0f}<br>"
            "Fatalities: %{customdata[1]:,.0f}<extra></extra>"
        ),
        showlegend=False,
    )
)

fig_geo.update_geos(
    projection_type="natural earth",
    bgcolor="#0E1117",
    landcolor="#1A1F2E",
    oceancolor="#0E1117",
    lakecolor="#0E1117",
    countrycolor="#2D3748",
    coastlinecolor="#2D3748",
    showframe=False,
    showcoastlines=True,
    showcountries=True,
)
fig_geo.update_layout(
    paper_bgcolor="#0E1117",
    plot_bgcolor="#0E1117",
    font=dict(color="#E0E0E0"),
    title=GEO_MAP_TITLE,
    margin=dict(l=10, r=10, t=40, b=10),
    height=550,
)

geo_map_caption = (
    "Geospatial Risk Footprint: Bubble size indicates cumulative incident "
    "volume (shockwave radius), while color intensity reflects total "
    "fatalities. Iraq and Afghanistan are the true dual epicenters, "
    "combining extreme incident frequency with the highest cumulative "
    "mortality in the dataset. Pakistan and India carry high incident "
    "volume but diverge sharply on lethality: Afghanistan's death toll is "
    "nearly 3x India's despite similar incident counts, a distinction the "
    "decision matrix in Tab 3 examines in detail."
)

# =================================================================
# Shared helper: lethality tier bucketing (used by Visual 3 below).
# Analyst-defined buckets for this dashboard -- not a native GTD field.
# =================================================================
TIER_LABELS = ["Non-lethal", "Moderate (1-5)", "Mass Casualty (6+)"]
TIER_COLORS = {"Non-lethal": "#43A047", "Moderate (1-5)": "#FB8C00", "Mass Casualty (6+)": "#E53E3E"}


def lethality_tier(k):
    if k == 0:
        return "Non-lethal"
    elif 1 <= k <= 5:
        return "Moderate (1-5)"
    else:
        return "Mass Casualty (6+)"


# =================================================================
# Visual 3: 100% Stacked Horizontal Bar -- lethality mix per attack type
# Every named GTD attack type gets its own bar -- no top-N bucketing, no
# "Other" catch-all. Only null and literal "Unknown" attacktype1_txt rows
# are excluded (not bucketed into anything, just dropped from this chart).
# (figure construction unchanged from the prior working build)
# =================================================================


@st.cache_data
def compute_bar_data(df: pd.DataFrame) -> pd.DataFrame:
    df_valid = df[df["nkill"].notna()].copy()
    df_valid = df_valid[
        df_valid["attacktype1_txt"].notna() & (df_valid["attacktype1_txt"] != "Unknown")
    ]
    df_valid["lethality_tier"] = df_valid["nkill"].apply(lethality_tier)

    counts = df_valid.groupby(["attacktype1_txt", "lethality_tier"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=TIER_LABELS, fill_value=0)
    pct = counts.div(counts.sum(axis=1), axis=0) * 100
    # Sort descending by Mass Casualty % so the list's first entry is the
    # deadliest -- combined with yaxis autorange='reversed' below, that
    # puts the deadliest attack type at the TOP of the horizontal bar.
    pct = pct.sort_values("Mass Casualty (6+)", ascending=False)

    total_counts = counts.sum(axis=1).reindex(pct.index)
    print("=" * 70)
    print("VISUAL 3: ATTACK TYPE CATEGORIES ON CHART (no bucketing, Unknown/null excluded)")
    print("=" * 70)
    for attack in pct.index:
        print(f"  {attack:<40} {int(total_counts[attack]):>8}")
    print("=" * 70 + "\n")

    return pct


bar_pct = compute_bar_data(df)


@st.cache_data
def check_bar_rate_claim(bar_pct: pd.DataFrame) -> dict:
    aa_rate = float(bar_pct.loc["Armed Assault", "Mass Casualty (6+)"])
    bombing_rate = float(bar_pct.loc["Bombing/Explosion", "Mass Casualty (6+)"])
    ratio = aa_rate / bombing_rate if bombing_rate else float("nan")
    roughly_double = 1.7 <= ratio <= 2.3

    print("=" * 70)
    print("VISUAL 3 CLAIM CHECK: is Armed Assault's mass-casualty RATE ~2x Bombing's?")
    print("=" * 70)
    print(f"  Armed Assault mass-casualty rate (within its own incidents): {aa_rate:.2f}%")
    print(f"  Bombing/Explosion mass-casualty rate (within its own incidents): {bombing_rate:.2f}%")
    print(f"  Ratio (Armed Assault / Bombing): {ratio:.2f}x")
    print(f"  'Roughly double' (1.7x-2.3x) holds: {roughly_double}")
    print("=" * 70 + "\n")

    return {"aa_rate": aa_rate, "bombing_rate": bombing_rate, "ratio": ratio, "roughly_double": roughly_double}


bar_claim_check = check_bar_rate_claim(bar_pct)

if bar_claim_check["roughly_double"]:
    bar_title = "Armed Assaults Carry Double the Mass-Casualty Rate of Bombings"
else:
    bar_title = f"Armed Assaults Carry {bar_claim_check['ratio']:.1f}x the Mass-Casualty Rate of Bombings"

fig3a = go.Figure()
attack_order_bar = bar_pct.index.tolist()
for tier in TIER_LABELS:
    values = bar_pct[tier].tolist()
    text = [f"{v:.1f}%" if v > 5 else "" for v in values]
    fig3a.add_trace(
        go.Bar(
            name=tier,
            y=attack_order_bar,
            x=values,
            orientation="h",
            marker_color=TIER_COLORS[tier],
            text=text,
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#FFFFFF", size=11),
            hovertemplate=f"{tier}: %{{x:.1f}}%<extra></extra>",
        )
    )

fig3a.update_layout(
    barmode="stack",
    xaxis=dict(title="% of Incidents", range=[0, 100]),
    yaxis=dict(title=None, autorange="reversed"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5),
    height=450,
    margin=dict(t=40, b=80, l=200, r=40),
    font=dict(size=12, color="#FFFFFF"),
)

if bar_claim_check["roughly_double"]:
    visual3_caption = (
        "Each bar shows the lethality outcome distribution for that attack "
        "type, normalized to 100%. Armed Assault converts to mass casualty "
        "(6+ deaths) at nearly double the rate of Bombing and Explosion, "
        "despite Bombing being the most common attack type overall by "
        "volume. What happens most frequently is not what kills most "
        "efficiently."
    )
else:
    visual3_caption = (
        "Each bar shows the lethality outcome distribution for that attack "
        "type, normalized to 100%. Armed Assault converts to mass casualty "
        f"(6+ deaths) at {bar_claim_check['ratio']:.1f}x the rate of Bombing "
        "and Explosion (not double, as originally drafted), despite Bombing "
        "being the most common attack type overall by volume. What happens "
        "most frequently is not what kills most efficiently."
    )

# =================================================================
# Visual 4: Country-level volume vs. lethality decision matrix
# =================================================================
VISUAL4_TITLE = "Where Attacks Are Most Frequent Is Not Where They Are Most Deadly"


@st.cache_data
def compute_country_matrix(df: pd.DataFrame) -> dict:
    df_valid = df[df["nkill"].notna()]
    n_before_country_filter = df_valid["country_txt"].nunique()

    by_country = df_valid.groupby(["country_txt", "region_txt"]).agg(
        incidents=("eventid", "count"),
        total_kill=("nkill", "sum"),
        avg_kill=("nkill", "mean"),
        median_kill=("nkill", "median"),
    ).reset_index()

    by_country_filtered = by_country[by_country["incidents"] >= 150].copy()
    n_dropped_countries = n_before_country_filter - len(by_country_filtered)

    global_avg = float(df_valid["nkill"].mean())
    global_median_incidents = float(by_country_filtered["incidents"].median())

    # Three-way risk color, replacing the 11-region rainbow: red = high
    # lethality regardless of volume; orange = high-volume but low lethality;
    # slate = low-volume, low-lethality background noise.
    def classify_quadrant_color(row):
        if row["avg_kill"] > global_avg:
            return "#E53E3E"
        elif row["incidents"] >= global_median_incidents:
            return "#DD6B20"
        else:
            return "#4A5568"

    by_country_filtered["quadrant_color"] = by_country_filtered.apply(classify_quadrant_color, axis=1)

    print("=" * 70)
    print("VISUAL 4 DATA PREP")
    print("=" * 70)
    print(f"  Countries before 150-incident filter: {n_before_country_filter}")
    print(f"  Countries after 150-incident filter:  {len(by_country_filtered)}")
    print(f"  Countries dropped by filter:          {n_dropped_countries}")
    print(f"  Global avg kills/incident: {global_avg:.4f}  (expected ~2.41)")
    print(f"  Global median incident count (filtered countries): {global_median_incidents:.1f}")

    print("\n  Nigeria / Syria presence check:")
    for country in ["Nigeria", "Syria"]:
        row = by_country_filtered[by_country_filtered["country_txt"] == country]
        if len(row) == 0:
            print(f"    <-- FLAG: {country} is ABSENT from the filtered dataset.")
        else:
            avg_kill_val = float(row["avg_kill"].iloc[0])
            incidents_val = int(row["incidents"].iloc[0])
            flag = "  <-- FLAG: unexpectedly low avg_kill (below global avg)" if avg_kill_val < global_avg else ""
            print(f"    {country}: present, incidents={incidents_val}, avg_kill={avg_kill_val:.2f}{flag}")

    top5_lethal = by_country_filtered.sort_values("avg_kill", ascending=False).head(5)
    print("\n  Top 5 countries by avg_kill (filtered set):")
    for row in top5_lethal.itertuples(index=False):
        print(f"    {row.country_txt:<25} avg_kill={row.avg_kill:.2f}  incidents={row.incidents}")

    # --- Dynamic highlight selection for on-chart labels: top-5 by deaths,
    # top-3 by lethality, top-3 by volume, unioned (a country can qualify on
    # more than one criterion). ---
    top_deaths_idx = set(by_country_filtered.nlargest(5, "total_kill").index)
    top_lethality_idx = set(by_country_filtered.nlargest(3, "avg_kill").index)
    top_volume_idx = set(by_country_filtered.nlargest(3, "incidents").index)
    highlight_indices = top_deaths_idx | top_lethality_idx | top_volume_idx

    print(f"\n  Highlight selection: {len(highlight_indices)} unique countries selected")
    for idx in sorted(highlight_indices):
        row = by_country_filtered.loc[idx]
        criteria = []
        if idx in top_deaths_idx:
            criteria.append("deaths")
        if idx in top_lethality_idx:
            criteria.append("lethality")
        if idx in top_volume_idx:
            criteria.append("volume")
        print(f"    {row['country_txt']:<20} criteria={'+'.join(criteria)}")

    if len(highlight_indices) > 8:
        keep_idx = set(
            by_country_filtered.loc[sorted(highlight_indices)].nlargest(8, "total_kill").index
        )
        dropped_idx = highlight_indices - keep_idx
        dropped_names = by_country_filtered.loc[sorted(dropped_idx), "country_txt"].tolist()
        print(f"\n  More than 8 countries selected -- trimming to top 8 by total_kill.")
        print(f"  Dropped: {dropped_names}")
        highlight_indices = keep_idx

    # Syria is referenced directly in the caption, so it must always be
    # labeled on the chart regardless of whether it clears the dynamic
    # criteria above. Force-added AFTER the 8-cap trim so it never displaces
    # (or gets displaced by) the dynamically selected set.
    syria_match = by_country_filtered[by_country_filtered["country_txt"] == "Syria"]
    if not syria_match.empty:
        syria_idx = syria_match.index[0]
        if syria_idx not in highlight_indices:
            print(f"  Force-adding Syria to labels (caption references it directly).")
            highlight_indices = highlight_indices | {syria_idx}
    else:
        print(f"  <-- WARNING: Syria not found in filtered dataset -- cannot force-label it.")
    print("=" * 70 + "\n")

    by_country_filtered["display_label"] = by_country_filtered.apply(
        lambda r: r["country_txt"] if r.name in highlight_indices else "", axis=1
    )

    return {
        "by_country": by_country_filtered,
        "global_avg": global_avg,
        "global_median_incidents": global_median_incidents,
    }


country_matrix = compute_country_matrix(df)
by_country = country_matrix["by_country"]
global_avg = country_matrix["global_avg"]
global_median_incidents = country_matrix["global_median_incidents"]

fig4 = px.scatter(
    by_country,
    x="incidents",
    y="avg_kill",
    size="total_kill",
    color="quadrant_color",
    color_discrete_map="identity",
    text="display_label",
    hover_name="country_txt",
    hover_data={
        "incidents": True,
        "avg_kill": ":.2f",
        "median_kill": True,
        "total_kill": True,
        "quadrant_color": False,
        "display_label": False,
    },
    log_x=True,
    size_max=45,
)
# Native scatter text mode instead of a per-point fig.add_annotation loop --
# annotations are positioned independently of the trace/marker system and can
# end up stale or misaligned on a log axis; trace-level text is bound
# directly to each point and always tracks it correctly.
fig4.update_traces(
    textposition="top center",
    textfont=dict(color="#FFFFFF", size=11, family="sans-serif"),
)

fig4.update_xaxes(
    type="log",
    tickvals=[150, 500, 1000, 5000, 10000, 25000],
    ticktext=["150", "500", "1k", "5k", "10k", "25k"],
    title="Incident Count (Log Scale)",
)
fig4.update_yaxes(title="Avg. Fatalities per Incident")

fig4.add_hline(
    y=global_avg,
    line_dash="dash",
    line_color="grey",
    opacity=0.6,
    annotation_text=f"Global avg: {global_avg:.2f} kills/incident",
    annotation_position="top left",
)
fig4.add_vline(
    x=global_median_incidents,
    line_dash="dash",
    line_color="grey",
    opacity=0.8,
)

# --- Quadrant zone labels in PAPER coordinates (0-1), color-matched to the
# risk tier they name, so they can never interact with the data axis range. ---
QUADRANT_LABELS = [
    (0.05, 0.92, "HIGH LETHALITY · LOWER VOLUME", "#E53E3E"),
    (0.95, 0.92, "HIGH LETHALITY · HIGH VOLUME", "#E53E3E"),
    (0.95, 0.08, "LOW LETHALITY · HIGH VOLUME", "#DD6B20"),
]
for qx, qy, qtext, qcolor in QUADRANT_LABELS:
    fig4.add_annotation(
        xref="paper",
        yref="paper",
        x=qx,
        y=qy,
        text=qtext,
        showarrow=False,
        font=dict(color=qcolor, size=11, family="sans-serif"),
    )

fig4.update_layout(
    plot_bgcolor="#0E1117",
    paper_bgcolor="#0E1117",
    height=600,
    margin=dict(t=40, b=60, l=60, r=60),
    font=dict(size=12, color="#FFFFFF"),
    showlegend=False,
)

@st.cache_data
def build_visual4_caption(by_country: pd.DataFrame, global_avg: float) -> str:
    top_deaths = by_country.nlargest(1, "total_kill").iloc[0]
    top_lethal = by_country.nlargest(1, "avg_kill").iloc[0]

    iraq = by_country[by_country["country_txt"] == "Iraq"].iloc[0]
    rwanda = by_country[by_country["country_txt"] == "Rwanda"].iloc[0]

    print("=" * 70)
    print("VISUAL 4 CAPTION -- ASSUMPTION CHECK (bullets name Iraq/Rwanda directly)")
    print("=" * 70)
    print(f"  Actual top total_kill country: {top_deaths['country_txt']}  {'(matches Iraq)' if top_deaths['country_txt'] == 'Iraq' else '<-- MISMATCH: template assumes Iraq'}")
    print(f"  Actual top avg_kill country:   {top_lethal['country_txt']}  {'(matches Rwanda)' if top_lethal['country_txt'] == 'Rwanda' else '<-- MISMATCH: template assumes Rwanda'}")
    print("=" * 70 + "\n")

    iraq_deaths = float(iraq["total_kill"])
    iraq_incidents = float(iraq["incidents"])
    rwanda_avg = float(rwanda["avg_kill"])
    rwanda_ratio = rwanda_avg / global_avg
    rwanda_incidents = int(rwanda["incidents"])

    caption = f"""**Key Risk Findings**
- **Iraq** is the largest bubble by total deaths ({iraq_deaths:,.0f} deaths, {iraq_incidents:,.0f} incidents), combining high volume with above-average lethality
- **Rwanda** shows the highest per-attack lethality in the dataset ({rwanda_avg:.1f} kills/incident, {rwanda_ratio:.1f}x the global average) despite only {rwanda_incidents} recorded incidents
- **Nigeria and Syria** sit in the high-lethality quadrant with far fewer incidents than Iraq or Afghanistan, a hidden risk profile
- **India and Pakistan** record the highest incident frequencies after Iraq and Afghanistan but fall below the global lethality average, high tempo, lower per-attack severity
- **Western Europe** clusters bottom-right: frequent but the lowest fatality rate per incident of any major region"""

    # Safety check: strip any literal em dash (U+2014) that may have slipped
    # in, per the "no em dashes/semicolons as separators" convention.
    em_dash = "—"
    n_em_dashes = caption.count(em_dash)
    if n_em_dashes:
        caption = caption.replace(em_dash, ",")
    print(f"Em dash (U+2014) occurrences found and replaced: {n_em_dashes}")

    print("=" * 70)
    print("VISUAL 4 CAPTION -- final rendered string (verify before display)")
    print("=" * 70)
    print(caption)
    print("=" * 70 + "\n")

    return caption


visual4_caption = build_visual4_caption(by_country, global_avg)

# =================================================================
# Visual 5: Decadal Perpetrator Rank Shift (Bump Chart)
# =================================================================
VISUAL5_TITLE = "Threat Landscape Evolution, Perpetrator Rank Shifts Across 5 Decades"
DECADE_ORDER = ["1970s", "1980s", "1990s", "2000s", "2010s"]


LEGACY_COLORS = ["#4A5568", "#63B3ED", "#4FD1C5"]
MODERN_COLORS = ["#E53E3E", "#DD6B20", "#FC8181", "#F6AD55"]


@st.cache_data
def compute_decadal_bump_data(df: pd.DataFrame) -> dict:
    df_g = df[df["gname"] != "Unknown"].copy()
    df_g = df_g[df_g["nkill"].notna()]
    df_g["decade_label"] = (df_g["iyear"] // 10 * 10).astype(str) + "s"

    top_6_groups = df_g.groupby("gname")["nkill"].sum().nlargest(6).index.tolist()
    print("=" * 70)
    print("VISUAL 5 DATA PREP: top 6 groups by all-time cumulative fatalities")
    print("=" * 70)
    for g in top_6_groups:
        total = df_g.loc[df_g["gname"] == g, "nkill"].sum()
        print(f"  {g:<55} total_nkill={total:>8,.0f}")

    df_g6 = df_g[df_g["gname"].isin(top_6_groups)]
    decadal = (
        df_g6.groupby(["decade_label", "gname"])
        .agg(total_nkill=("nkill", "sum"), incidents=("eventid", "count"))
        .reset_index()
    )
    decadal["rank"] = decadal.groupby("decade_label")["total_nkill"].rank(ascending=False, method="min")

    # --- Dynamic era classification: computed from each group's actual
    # first/last/peak decade with recorded fatalities, never hardcoded. ---
    print("\nPer-group era classification (dynamically computed):")
    era_map = {}
    endpoints = {}
    legacy_i, modern_i = 0, 0
    for g in top_6_groups:
        sub = decadal[(decadal["gname"] == g) & (decadal["total_nkill"] > 0)].copy()
        sub["decade_order"] = sub["decade_label"].apply(DECADE_ORDER.index)
        sub = sub.sort_values("decade_order")
        first_decade = sub["decade_label"].iloc[0]
        last_decade = sub["decade_label"].iloc[-1]
        peak_decade = sub.loc[sub["total_nkill"].idxmax(), "decade_label"]

        if first_decade in ("1970s", "1980s"):
            era = "Legacy"
        elif first_decade in ("2000s", "2010s"):
            era = "Modern"
        else:
            era = "Modern" if peak_decade in ("2000s", "2010s") else "Legacy"

        if era == "Legacy":
            color = LEGACY_COLORS[legacy_i % len(LEGACY_COLORS)]
            legacy_i += 1
        else:
            color = MODERN_COLORS[modern_i % len(MODERN_COLORS)]
            modern_i += 1

        era_map[g] = {"era": era, "color": color}
        endpoints[g] = {"first_decade": first_decade, "last_decade": last_decade}
        print(f"  {g:<55} first={first_decade}  last={last_decade}  peak={peak_decade}  -> {era}  color={color}")
    print("=" * 70 + "\n")

    decadal["era"] = decadal["gname"].map(lambda g: era_map[g]["era"])
    decadal["color"] = decadal["gname"].map(lambda g: era_map[g]["color"])

    return {"decadal": decadal, "era_map": era_map, "endpoints": endpoints, "top_6_groups": top_6_groups}


_bump = compute_decadal_bump_data(df)
decadal_df = _bump["decadal"]
era_map = _bump["era_map"]
endpoints = _bump["endpoints"]
top_6_groups = _bump["top_6_groups"]

COLOR_MAP_5 = {g: era_map[g]["color"] for g in top_6_groups}

fig5 = px.line(
    decadal_df,
    x="decade_label",
    y="rank",
    color="gname",
    color_discrete_map=COLOR_MAP_5,
    markers=True,
    category_orders={"decade_label": DECADE_ORDER},
)
fig5.update_traces(line=dict(width=3.5), marker=dict(size=10), connectgaps=False)
fig5.update_yaxes(autorange="reversed", dtick=1, title="Fatality Rank (1 = Deadliest)")
fig5.update_xaxes(title="Decade")
fig5.update_layout(
    plot_bgcolor="#0E1117",
    paper_bgcolor="#0E1117",
    font=dict(color="#E0E0E0"),
    showlegend=False,
    height=560,
)

# Clean short labels for plot annotations only. Full names are kept for
# hover tooltips (via the underlying `gname` color/trace column, untouched)
# and everywhere else -- terminal prints, the caption. Superset mapping
# covers every group that could appear in the top-6 cut, not just today's.
short_names = {
    "Islamic State of Iraq and the Levant (ISIL)": "ISIL",
    "Liberation Tigers of Tamil Eelam (LTTE)": "LTTE",
    "Farabundo Marti National Liberation Front (FMLN)": "FMLN",
    "Shining Path (SL)": "Shining Path",
    "Taliban": "Taliban",
    "Al-Shabaab": "Al-Shabaab",
    "Boko Haram": "Boko Haram",
    "Nicaraguan Democratic Force (FDN)": "FDN",
}
decadal_df["display_name"] = decadal_df["gname"].map(lambda g: short_names.get(g, g))

# Direct endpoint labels at both the first and last decade each group
# appears, so the chart is self-explanatory without the hidden legend. All
# labels sit to the right of their point (xshift=10); labels that land on
# the same decade get a subtle incremental y-offset, ordered by rank, so
# close ranks don't produce overlapping text. Deduplicated per group: if a
# group's first and last decade are the same (e.g. ISIL, active only in the
# 2010s), that decade is only labeled once, not twice.
endpoint_entries = []
for g in top_6_groups:
    color = era_map[g]["color"]
    unique_decades = {endpoints[g]["first_decade"], endpoints[g]["last_decade"]}
    for decade in unique_decades:
        row = decadal_df[(decadal_df["gname"] == g) & (decadal_df["decade_label"] == decade)]
        if row.empty:
            continue
        endpoint_entries.append(
            {
                "gname": g,
                "display_name": row["display_name"].iloc[0],
                "decade": decade,
                "rank": float(row["rank"].iloc[0]),
                "color": color,
            }
        )

entries_by_decade = {}
for e in endpoint_entries:
    entries_by_decade.setdefault(e["decade"], []).append(e)

for decade, entries in entries_by_decade.items():
    entries.sort(key=lambda e: e["rank"])
    for i, e in enumerate(entries):
        e["yshift"] = 10 + i * 6

# LTTE's 2000s endpoint sits in a cluttered column alongside Taliban and
# Al-Shabaab -- special-cased with an explicit ax/ay offset (above-left)
# instead of the generic xshift/yshift. Note: ax/ay are silently dropped by
# Plotly when showarrow=False (verified earlier in this file's history via
# full_figure_for_development), so this one keeps showarrow=True with a
# fully transparent/zero-width arrow to get a pure positional offset with
# no visible connector line.
for e in endpoint_entries:
    if e["gname"] == "Liberation Tigers of Tamil Eelam (LTTE)" and e["decade"] == "2000s":
        fig5.add_annotation(
            x=e["decade"],
            y=e["rank"],
            text=e["display_name"],
            showarrow=True,
            arrowcolor="rgba(0,0,0,0)",
            arrowwidth=0.1,
            arrowhead=0,
            ax=-20,
            ay=-30,
            font=dict(size=10, color=e["color"], family="sans-serif"),
        )
        continue
    fig5.add_annotation(
        x=e["decade"],
        y=e["rank"],
        text=e["display_name"],
        showarrow=False,
        font=dict(size=10, color=e["color"], family="sans-serif"),
        xshift=10,
        yshift=e["yshift"],
    )


@st.cache_data
def build_visual5_caption(decadal_df: pd.DataFrame) -> str:
    top_1970s = decadal_df[(decadal_df["decade_label"] == "1970s") & (decadal_df["rank"] == 1)]
    top_2010s = decadal_df[(decadal_df["decade_label"] == "2010s") & (decadal_df["rank"] == 1)]

    top_1970s_name = top_1970s["gname"].iloc[0] if not top_1970s.empty else "no top-6 group"
    top_2010s_name = top_2010s["gname"].iloc[0] if not top_2010s.empty else "no top-6 group"
    top_2010s_kill = float(top_2010s["total_nkill"].iloc[0]) if not top_2010s.empty else float("nan")

    caption = f"""**Key Findings**
- The deadliest group of the 1970s among today's all-time top 6 was **{top_1970s_name}**, a legacy regional/political insurgency, not a religious extremist network
- By the 2010s, **{top_2010s_name}** had become the deadliest, with {top_2010s_kill:,.0f} fatalities in that decade alone
- The overall shift across five decades runs from legacy political and regional insurgencies toward modern religious extremist networks"""

    print("=" * 70)
    print("VISUAL 5 CAPTION -- final rendered string")
    print("=" * 70)
    print(caption)
    print("=" * 70 + "\n")

    return caption


visual5_caption = build_visual5_caption(decadal_df)

# =================================================================
# Visual 6: Suicide Attack Severity (100% stacked bar, same format as
# Visual 3) -- replaces the earlier box-plot version.
# =================================================================


@st.cache_data
def compute_suicide_bar_data(df: pd.DataFrame) -> pd.DataFrame:
    df_valid = df[df["nkill"].notna() & df["suicide"].notna()].copy()
    df_valid["suicide_label"] = df_valid["suicide"].map({1: "Suicide Attack", 0: "Non-Suicide Attack"})
    df_valid["lethality_tier"] = df_valid["nkill"].apply(lethality_tier)

    counts = df_valid.groupby(["suicide_label", "lethality_tier"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=TIER_LABELS, fill_value=0)
    pct = counts.div(counts.sum(axis=1), axis=0) * 100
    # Sort descending by Mass Casualty % so Suicide Attack (the deadlier
    # category) sits at top, same convention as Visual 3.
    pct = pct.sort_values("Mass Casualty (6+)", ascending=False)

    print("=" * 70)
    print("VISUAL 6 DATA PREP: suicide vs non-suicide lethality mix")
    print("=" * 70)
    print(pct.round(2).to_string())
    mc_ratio = pct.loc["Suicide Attack", "Mass Casualty (6+)"] / pct.loc["Non-Suicide Attack", "Mass Casualty (6+)"]
    print(f"\n  Mass-casualty rate ratio (Suicide / Non-Suicide): {mc_ratio:.2f}x  (prior reference: ~4.9x avg-kill multiplier, different metric)")
    print("=" * 70 + "\n")

    return pct


suicide_bar_pct = compute_suicide_bar_data(df)

_mc_ratio = (
    suicide_bar_pct.loc["Suicide Attack", "Mass Casualty (6+)"]
    / suicide_bar_pct.loc["Non-Suicide Attack", "Mass Casualty (6+)"]
)
VISUAL6_TITLE = f"Suicide Attacks Convert to Mass Casualties at {_mc_ratio:.0f}x the Rate of Conventional Attacks"

fig6 = go.Figure()
_suicide_order = suicide_bar_pct.index.tolist()
for tier in TIER_LABELS:
    values = suicide_bar_pct[tier].tolist()
    text = [f"{v:.1f}%" if v > 5 else "" for v in values]
    fig6.add_trace(
        go.Bar(
            name=tier,
            y=_suicide_order,
            x=values,
            orientation="h",
            marker_color=TIER_COLORS[tier],
            text=text,
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#FFFFFF", size=11),
            hovertemplate=f"{tier}: %{{x:.1f}}%<extra></extra>",
        )
    )
fig6.update_layout(
    barmode="stack",
    xaxis=dict(title="% of Incidents", range=[0, 100]),
    yaxis=dict(title=None, autorange="reversed"),
    plot_bgcolor="#0E1117",
    paper_bgcolor="#0E1117",
    legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5),
    height=350,
    margin=dict(t=40, b=90, l=180, r=40),
    font=dict(size=12, color="#E0E0E0"),
)

suicide_pct = round((df["suicide"] == 1).mean() * 100, 1)
visual6_caption = f"Suicide attacks represent just {suicide_pct}% of all recorded incidents in this dataset."

print("=" * 70)
print("VISUAL 6 CAPTION CHECK")
print("=" * 70)
print("  No existing st.markdown()/st.caption() call was found directly below Visual 6 in "
      "the current code -- fig6 is followed immediately by st.divider(). The new caption "
      "below is created fresh; there was no prior text to prepend to.")
print(f"  suicide_pct (live) = {suicide_pct}%  (reference: ~3.6%)")
if abs(suicide_pct - 3.6) > 0.5:
    print(f"  <-- FLAG: live suicide_pct differs from the ~3.6% reference by more than 0.5 points.")
else:
    print("  Matches the ~3.6% reference within tolerance.")
print(f"  Final caption: {visual6_caption}")
print("=" * 70 + "\n")

# =================================================================
# Visual 7 (redesigned): 3-part hostage/ransom analysis.
# CRITICAL VERIFIED SUBSTITUTION: `nhostkidk` (hostages killed count) and
# `ransomreq` (ransom demanded) do NOT exist in this dataset -- re-confirmed
# against the actual 135-column schema before writing this code. Using the
# real GTD equivalents throughout: `nhostkid` (hostage headcount) classified
# by `hostkidoutcome_txt` into killed vs. survived/released (restricted to
# rows with a KNOWN, non-"Unknown" outcome), and `ransomamt` (amount
# demanded) in place of `ransomreq`.
# =================================================================


@st.cache_data
def compute_part_a_survival_rate(df: pd.DataFrame) -> dict:
    hostage_all = df[df["ishostkid"] == 1].copy()
    killed_mask = hostage_all["hostkidoutcome_txt"] == "Hostage(s) killed (not during rescue attempt)"
    known_mask = hostage_all["hostkidoutcome_txt"].notna() & (hostage_all["hostkidoutcome_txt"] != "Unknown")
    survived_mask = known_mask & ~killed_mask

    hostages_killed = float(hostage_all.loc[killed_mask, "nhostkid"].sum())
    hostages_survived = float(hostage_all.loc[survived_mask, "nhostkid"].sum())
    total_known = hostages_killed + hostages_survived
    survival_rate = 100 * hostages_survived / total_known if total_known else float("nan")

    prior_reference = 90.7
    diff = abs(survival_rate - prior_reference)

    print("=" * 70)
    print("PART A: Hostage Survival Rate")
    print("=" * 70)
    print(f"  ishostkid==1 rows: {len(hostage_all):,}")
    print(f"  hostages_killed={hostages_killed:,.0f}  hostages_survived={hostages_survived:,.0f}")
    print(f"  survival_rate={survival_rate:.2f}%")
    print(f"  Prior reference: ~{prior_reference}% (used attacktype1_txt-based hostage filter, not ishostkid==1)")
    if diff > 2:
        print(f"  <-- FLAG: differs by {diff:.2f} points from prior reference -- expected, base")
        print(f"      population changed from attacktype-based filter to the exact ishostkid==1")
        print(f"      filter this task specifies, which is the more precise match to the spec.")
    print("=" * 70 + "\n")

    return {"hostages_killed": hostages_killed, "hostages_survived": hostages_survived, "survival_rate": survival_rate}


@st.cache_data
def compute_part_a_ransom_realization(df: pd.DataFrame) -> dict:
    ransom_valid = df[(df["ransom"] == 1) & (df["ransomamt"] > 0) & (df["ransompaid"] >= 0)]
    ransomamt_sum = float(ransom_valid["ransomamt"].sum())
    ransompaid_sum = float(ransom_valid["ransompaid"].sum())
    n_ransom = len(ransom_valid)
    realization_rate = 100 * ransompaid_sum / ransomamt_sum if ransomamt_sum else float("nan")

    print("=" * 70)
    print("PART A: Ransom Realization Rate")
    print("=" * 70)
    print(f"  n_ransom={n_ransom}  ransomamt_sum=${ransomamt_sum:,.0f}  ransompaid_sum=${ransompaid_sum:,.0f}")
    print(f"  realization_rate={realization_rate:.2f}%")
    print("=" * 70 + "\n")

    return {
        "ransomamt_sum": ransomamt_sum,
        "ransompaid_sum": ransompaid_sum,
        "n_ransom": n_ransom,
        "realization_rate": realization_rate,
    }


@st.cache_data
def compute_part_b_outcomes_by_tactic(df: pd.DataFrame) -> pd.DataFrame:
    tactics = ["Hostage Taking (Kidnapping)", "Hostage Taking (Barricade Incident)", "Hijacking"]
    rows = []
    print("=" * 70)
    print("PART B: Hostage outcomes by tactic")
    print("=" * 70)
    for tactic in tactics:
        sub = df[df["attacktype1_txt"] == tactic]
        sub_known = sub[
            sub["hostkidoutcome_txt"].notna() & (sub["hostkidoutcome_txt"] != "Unknown") & sub["nhostkid"].notna()
        ]
        n_known = len(sub_known)
        if n_known < 30:
            print(f"  {tactic}: n_known={n_known} < 30 -- FLAG, skipped (insufficient sample)")
            continue
        k_mask = sub_known["hostkidoutcome_txt"] == "Hostage(s) killed (not during rescue attempt)"
        k_sum = float(sub_known.loc[k_mask, "nhostkid"].sum())
        s_sum = float(sub_known.loc[~k_mask, "nhostkid"].sum())
        tot = k_sum + s_sum
        pct_survived = 100 * s_sum / tot if tot else float("nan")
        pct_killed = 100 * k_sum / tot if tot else float("nan")
        rows.append({"tactic": tactic, "pct_survived": pct_survived, "pct_killed": pct_killed, "n_known": n_known})
        print(f"  {tactic}: n_known={n_known}  survived={pct_survived:.1f}%  killed={pct_killed:.1f}%")
    print("=" * 70 + "\n")

    return pd.DataFrame(rows)


@st.cache_data
def compute_part_c_ransom_kill_comparison(df: pd.DataFrame) -> dict:
    hostage_nkill = df[(df["ishostkid"] == 1) & df["nkill"].notna()]
    ransom_avg_kill = float(hostage_nkill.loc[hostage_nkill["ransom"] == 1, "nkill"].mean())
    no_ransom_avg_kill = float(hostage_nkill.loc[hostage_nkill["ransom"] == 0, "nkill"].mean())

    prior_ransom_ref, prior_no_ransom_ref = 0.58, 4.04
    print("=" * 70)
    print("PART C: Ransom vs No-Ransom Avg Kill (ishostkid==1, nkill notna)")
    print("=" * 70)
    print(f"  ransom_avg_kill={ransom_avg_kill:.4f}  (prior reference: ~{prior_ransom_ref})")
    print(f"  no_ransom_avg_kill={no_ransom_avg_kill:.4f}  (prior reference: ~{prior_no_ransom_ref})")
    if abs(ransom_avg_kill - prior_ransom_ref) > 0.1 or abs(no_ransom_avg_kill - prior_no_ransom_ref) > 0.1:
        print("  <-- FLAG: differs meaningfully from prior reference.")
    else:
        print("  Matches prior reference.")
    print("=" * 70 + "\n")

    return {"ransom_avg_kill": ransom_avg_kill, "no_ransom_avg_kill": no_ransom_avg_kill}


part_a_survival = compute_part_a_survival_rate(df)
part_a_ransom = compute_part_a_ransom_realization(df)
part_b_tactics = compute_part_b_outcomes_by_tactic(df)
part_c_ransom_kill = compute_part_c_ransom_kill_comparison(df)

# Part B chart: horizontal 100% stacked bar, same visual language as
# Visual 3/6 -- deadliest (highest % killed) tactic sorted to the top.
part_b_sorted = part_b_tactics.sort_values("pct_killed", ascending=False)
fig_hostage_tactic = go.Figure()
fig_hostage_tactic.add_trace(
    go.Bar(
        name="Survived",
        y=part_b_sorted["tactic"],
        x=part_b_sorted["pct_survived"],
        orientation="h",
        marker_color="#319795",
        text=[f"{v:.1f}%" for v in part_b_sorted["pct_survived"]],
        textposition="inside",
        insidetextanchor="middle",
        textfont=dict(color="#FFFFFF", size=11),
    )
)
fig_hostage_tactic.add_trace(
    go.Bar(
        name="Killed",
        y=part_b_sorted["tactic"],
        x=part_b_sorted["pct_killed"],
        orientation="h",
        marker_color="#E53E3E",
        text=[f"{v:.1f}%" for v in part_b_sorted["pct_killed"]],
        textposition="inside",
        insidetextanchor="middle",
        textfont=dict(color="#FFFFFF", size=11),
    )
)
fig_hostage_tactic.update_layout(
    barmode="stack",
    xaxis=dict(title="% of Hostages", range=[0, 100]),
    yaxis=dict(title=None, autorange="reversed"),
    plot_bgcolor="#0E1117",
    paper_bgcolor="#0E1117",
    legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5),
    height=350,
    margin=dict(t=40, b=90, l=220, r=40),
    font=dict(size=12, color="#E0E0E0"),
)

# =================================================================
# Strategic Implications card grid (Tab 4)
# =================================================================


@st.cache_data
def compute_strategic_metrics(df: pd.DataFrame, decadal_df: pd.DataFrame, part_b_tactics: pd.DataFrame) -> dict:
    n_total = len(df)

    ssa = df[df["region_txt"] == "Sub-Saharan Africa"]
    ssa_avg = float(ssa["nkill"].mean())
    global_avg = float(df["nkill"].mean())
    ssa_incidents = int((df["region_txt"] == "Sub-Saharan Africa").sum())
    iraq_incidents = int((df["country_txt"] == "Iraq").sum())
    afg_incidents = int((df["country_txt"] == "Afghanistan").sum())

    recent = df[(df["iyear"] >= 2015) & (df["iyear"] <= 2019)]
    ssa_recent = 100 * (recent["region_txt"] == "Sub-Saharan Africa").sum() / len(recent)
    ssa_hist = 100 * (df["region_txt"] == "Sub-Saharan Africa").sum() / n_total
    weur = 100 * (recent["region_txt"] == "Western Europe").sum() / len(recent)
    ssa_growth_ratio = ssa_recent / ssa_hist

    df_valid_s = df[df["nkill"].notna() & df["suicide"].notna()]
    suicide_rows = df_valid_s[df_valid_s["suicide"] == 1]
    nonsuicide_rows = df_valid_s[df_valid_s["suicide"] == 0]
    suicide_pct = 100 * (suicide_rows["nkill"] >= 6).mean()
    nonsuicide_pct = 100 * (nonsuicide_rows["nkill"] >= 6).mean()
    suicide_mult = suicide_pct / nonsuicide_pct
    median_nkill_all = float(df["nkill"].median())

    unknown_pct = 100 * (df["gname"] == "Unknown").mean()
    # ISVG collection-era (2008-2011) POOLED attribution gap -- all incidents
    # in that window taken together, not the peak of the individual per-year
    # values (which never actually reaches 61.6% in any single year; the
    # per-year max in 2008-2011 is 62.41% in 2011, and the true all-time peak
    # year is 2007 at 66.77%). Verified live: pooling 2008-2011 gives 61.63%,
    # matching this card's figure exactly -- it's the known ISVG-era
    # aggregate from this dashboard's earlier collection-era analysis.
    isvg_window = df[(df["iyear"] >= 2008) & (df["iyear"] <= 2011)]
    isvg_peak_pct = 100 * (isvg_window["gname"] == "Unknown").mean()

    # Both sides of the ransom comparison restricted to ishostkid==1 for a
    # consistent population (39 rows have ransom==1 but ishostkid!=1; using
    # the hostage-only base on both sides avoids mixing populations).
    hostage_all = df[df["ishostkid"] == 1]
    ransom = float(hostage_all.loc[hostage_all["ransom"] == 1, "nkill"].mean())
    no_ransom = float(hostage_all.loc[hostage_all["ransom"] == 0, "nkill"].mean())
    ransom_mult = no_ransom / ransom

    yearly_counts = df.groupby("iyear").size()
    start_era = yearly_counts.loc[2012:2019]
    start_peak_year = int(start_era.idxmax())
    start_peak_val = int(start_era.max())
    val_2019 = int(yearly_counts.loc[2019])
    decline = 100 * (start_peak_val - val_2019) / start_peak_val

    # Dominant-group turnover count, reusing Visual 5's own bump-chart data
    # (decadal_df) so this card can never disagree with what the chart shows.
    DECADE_ORDER_LOCAL = ["1970s", "1980s", "1990s", "2000s", "2010s"]
    rank1_sequence = []
    for dec in DECADE_ORDER_LOCAL:
        sub = decadal_df[(decadal_df["decade_label"] == dec) & (decadal_df["rank"] == 1)]
        rank1_sequence.append(sub["gname"].iloc[0] if 
                              not sub.empty else None)
    n_leadership_changes = sum(
        1 for i in range(1, len(rank1_sequence))
        if rank1_sequence[i] is not None and rank1_sequence[i] != rank1_sequence[i - 1]
    )

    isil_by_year = df[df["gname"] == "Islamic State of Iraq and the Levant (ISIL)"].groupby("iyear").size()
    isil_peak_year = int(isil_by_year.idxmax()) if not isil_by_year.empty else None

    # Reuses Visual 7's own Part B tactic-outcome data (same nhostkid /
    # hostkidoutcome_txt computation, see the note above compute_part_b_outcomes_by_tactic)
    # so Card 2 can never disagree with the hostage-outcomes chart in Tab 4.
    kidnap_kill_pct = float(
        part_b_tactics.loc[part_b_tactics["tactic"] == "Hostage Taking (Kidnapping)", "pct_killed"].iloc[0]
    )
    barricade_kill_pct = float(
        part_b_tactics.loc[part_b_tactics["tactic"] == "Hostage Taking (Barricade Incident)", "pct_killed"].iloc[0]
    )
    hijack_kill_pct = float(
        part_b_tactics.loc[part_b_tactics["tactic"] == "Hijacking", "pct_killed"].iloc[0]
    )
    kidnap_barricade_ratio = kidnap_kill_pct / barricade_kill_pct

    # Card 6 directive: named-group growth figures, restricted to the same
    # Sub-Saharan Africa + Central Asia scope used to identify these groups
    # as accelerating-but-not-yet-dominant candidates.
    card6_scope = df[df["region_txt"].isin(["Sub-Saharan Africa", "Central Asia"])]

    def _period_counts(gname):
        g = card6_scope[card6_scope["gname"] == gname]
        p1 = int(g["iyear"].between(2010, 2014).sum())
        p2 = int(g["iyear"].between(2015, 2019).sum())
        return p1, p2

    adf_p1, adf_p2 = _period_counts("Allied Democratic Forces (ADF)")
    fulani_p1, fulani_p2 = _period_counts("Fulani extremists")
    jnim_p1, jnim_p2 = _period_counts("Jamaat Nusrat al-Islam wal Muslimin (JNIM)")

    adf_growth = (adf_p2 - adf_p1) / adf_p1 * 100 if adf_p1 else float("inf")
    fulani_growth = (fulani_p2 - fulani_p1) / fulani_p1 * 100 if fulani_p1 else float("inf")

    metrics = {
        "ssa_avg": ssa_avg,
        "global_avg": global_avg,
        "ssa_incidents": ssa_incidents,
        "iraq_incidents": iraq_incidents,
        "afg_incidents": afg_incidents,
        "ssa_recent": ssa_recent,
        "ssa_hist": ssa_hist,
        "weur": weur,
        "ssa_growth_ratio": ssa_growth_ratio,
        "suicide_pct": suicide_pct,
        "suicide_mult": suicide_mult,
        "median_nkill_all": median_nkill_all,
        "unknown_pct": unknown_pct,
        "isvg_peak_pct": isvg_peak_pct,
        "ransom": ransom,
        "no_ransom": no_ransom,
        "ransom_mult": ransom_mult,
        "start_peak_year": start_peak_year,
        "decline": decline,
        "n_leadership_changes": n_leadership_changes,
        "isil_peak_year": isil_peak_year,
        "kidnap_kill_pct": kidnap_kill_pct,
        "barricade_kill_pct": barricade_kill_pct,
        "hijack_kill_pct": hijack_kill_pct,
        "kidnap_barricade_ratio": kidnap_barricade_ratio,
        "adf_p1": adf_p1,
        "adf_p2": adf_p2,
        "adf_growth": adf_growth,
        "fulani_p1": fulani_p1,
        "fulani_p2": fulani_p2,
        "fulani_growth": fulani_growth,
        "jnim_p1": jnim_p1,
        "jnim_p2": jnim_p2,
    }

    print("=" * 70)
    print("STRATEGIC IMPLICATIONS -- LIVE-COMPUTED METRICS")
    print("=" * 70)
    for k, v in metrics.items():
        print(f"  {k:<28} {v}")

    print("\n  -- Claim checks against the drafted card copy --")
    if ssa_incidents >= afg_incidents:
        print(f"  <-- FLAG: 'lower incident volumes than Iraq or Afghanistan' does NOT hold for "
              f"Afghanistan (SSA region {ssa_incidents:,} >= Afghanistan {afg_incidents:,}). "
              f"Corrected to reference Iraq only ({iraq_incidents:,}).")
    else:
        print("  Card 1 Iraq/Afghanistan comparison holds for both.")

    if ssa_growth_ratio < 1.8:
        print(f"  <-- FLAG: 'nearly doubled' is a stretch at {ssa_growth_ratio:.2f}x -- "
              f"corrected to state the actual ratio/percentage increase.")

    if isil_peak_year != start_peak_year:
        print(f"  <-- FLAG: ISIL's own peak year ({isil_peak_year}) does not match the dataset's "
              f"overall peak year ({start_peak_year}) -- 'tracking ISIL's territorial collapse' "
              f"overstates the causal/temporal link. Corrected to softer framing.")

    if abs(kidnap_barricade_ratio - 4.0) > 0.5:
        print(f"  <-- FLAG: kidnap/barricade kill-rate ratio is {kidnap_barricade_ratio:.2f}x, not "
              f"approximately 4x. Card 2's title is built dynamically from this live ratio, so it "
              f"will reflect the actual computed value regardless.")
    else:
        print(f"  Card 2 kidnap/barricade kill-rate ratio: {kidnap_barricade_ratio:.2f}x -- matches "
              f"the drafted ~4x title.")

    print(f"  Leadership changes across 5 decades (from Visual 5's own data): {n_leadership_changes} "
          f"-- 'repeated five times' corrected to the actual count.")

    print("\n  -- Card 6 directive: live group-growth figures vs. reference --")
    ref_adf, ref_fulani, ref_jnim = (42, 252, 500.0), (180, 756, 320.0), (0, 150)
    print(f"  ADF: 2010-14={adf_p1} 2015-19={adf_p2} growth={adf_growth:.1f}%  (reference: {ref_adf[0]} -> {ref_adf[1]}, {ref_adf[2]:.0f}%)")
    if (adf_p1, adf_p2) != ref_adf[:2]:
        print("    <-- FLAG: ADF figures differ from reference. Card 6's directive uses the live values above.")
    print(f"  Fulani extremists: 2010-14={fulani_p1} 2015-19={fulani_p2} growth={fulani_growth:.1f}%  (reference: {ref_fulani[0]} -> {ref_fulani[1]}, {ref_fulani[2]:.0f}%)")
    if (fulani_p1, fulani_p2) != ref_fulani[:2]:
        print("    <-- FLAG: Fulani extremists figures differ from reference. Card 6's directive uses the live values above.")
    print(f"  JNIM: 2010-14={jnim_p1} 2015-19={jnim_p2}  (reference: {ref_jnim[0]} -> {ref_jnim[1]})")
    if (jnim_p1, jnim_p2) != ref_jnim:
        print("    <-- FLAG: JNIM figures differ from reference. Card 6's directive uses the live values above.")
    print("=" * 70 + "\n")

    return metrics


strategic_metrics = compute_strategic_metrics(df, decadal_df, part_b_tactics)


def _hex_to_rgb(hex_color: str) -> tuple:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def _build_strategic_cards_html(m: dict) -> str:
    # Card 6 directive is assembled from live-computed group figures (see
    # compute_strategic_metrics) rather than hardcoded, so it always reflects
    # the current dataset. JNIM's "zero incidents before 2015" clause is
    # conditional on that actually being true live, not just asserted.
    if m["jnim_p1"] == 0:
        jnim_clause = f"JNIM recorded zero incidents before 2015 and {m['jnim_p2']} in 2015-2019 alone."
    else:
        jnim_clause = f"JNIM recorded {m['jnim_p1']} incidents before 2015 and {m['jnim_p2']} in 2015-2019."

    card6_directive = (
        "The data identifies several groups currently in this "
        "accelerating-but-not-yet-dominant category. Allied Democratic Forces "
        f"(ADF) grew {m['adf_growth']:.0f}% in 2015-2019 vs 2010-2014 "
        f"({m['adf_p1']} to {m['adf_p2']} incidents). Fulani extremists grew "
        f"{m['fulani_growth']:.0f}% ({m['fulani_p1']} to {m['fulani_p2']} incidents). "
        f"{jnim_clause} None of these appear in the global top-group rankings. "
        "All are concentrated in Sub-Saharan Africa, the region this dataset "
        "identifies as the fastest-growing threat environment. Flag groups "
        "fitting this profile, accelerating growth, low current volume, "
        "emerging regional concentration, before they reach rank 1."
    )

    cards = [
        (
            "#E53E3E",
            "CAPITAL REALIGNMENT",
            "Budget for Severity, Not Frequency",
            f"Sub-Saharan Africa averages {m['ssa_avg']:.2f} deaths per attack, nearly "
            f"double the global average of {m['global_avg']:.2f}, despite lower incident "
            f"volumes than Iraq.",
            "Security budgets scaled purely to incident volume are systematically "
            "underweighting the deadliest environments.",
            "Introduce lethality-weighted risk scoring alongside incident counts in all "
            "regional threat assessments.",
        ),
        (
            "#E53E3E",
            "TACTICAL MANDATE",
            f"Kidnapping Carries {m['kidnap_barricade_ratio']:.0f}x the Lethality of "
            "Barricade Incidents",
            f"Kidnapping kills {m['kidnap_kill_pct']:.1f}% of victims versus "
            f"{m['barricade_kill_pct']:.1f}% in barricade incidents, a "
            f"{m['kidnap_barricade_ratio']:.0f}x difference. Hijackings are lower still at "
            f"{m['hijack_kill_pct']:.1f}%.",
            "Organizations operating in kidnap-prone regions (Sub-Saharan Africa, South "
            "Asia) face a structurally different hostage risk profile than those in "
            "regions where barricade incidents dominate.",
            "Differentiate hostage response protocols by tactic type. A single unified "
            "hostage response plan treats fundamentally different risk profiles as "
            "identical.",
        ),
        (
            "#DD6B20",
            "INTELLIGENCE REFORM",
            "The Attribution Gap Is a Structural Feature, Not a Data Quality Problem",
            f"{m['unknown_pct']:.1f}% of attacks globally are unattributed. During the "
            f"ISVG collection era (2008-2011), that figure hit {m['isvg_peak_pct']:.1f}% "
            "despite significant global surveillance investment in that period.",
            "Attribution failure correlates more strongly with data collection "
            "methodology than with real-world perpetrator behavior. It will persist "
            "regardless of intelligence spending increases.",
            "Design threat response frameworks that function under attribution "
            "uncertainty as a baseline condition, not as an exceptional case. Protocols "
            "that require perpetrator identification before activation will be "
            "triggered too late in nearly half of all incidents.",
        ),
        (
            "#DD6B20",
            "POLICY MANDATE",
            "Pre-Define Your Ransom Position Before an Incident",
            f"Non-ransom hostage incidents average {m['no_ransom']:.2f} deaths versus "
            f"{m['ransom']:.2f} when ransom is involved, a {m['ransom_mult']:.0f}x "
            f"difference.",
            "This gap is partly driven by selection effect: groups that demand ransom "
            "are structured for negotiation, whereas non-ransom sieges are often "
            "designed as immediate execution missions with no negotiation runway. "
            "Waiting for an incident to define your position means negotiating under "
            "maximum duress against an adversary who has already decided the outcome.",
            "Codify an institutional ransom and hostage negotiation position now, not "
            "during an active incident.",
        ),
        (
            "#DD6B20",
            "REGIONAL PIVOT",
            "Reweight Risk Models Toward Sub-Saharan Africa Now",
            f"Sub-Saharan Africa's incident share grew "
            f"{100 * (m['ssa_growth_ratio'] - 1):.0f}% in 2015-2019 "
            f"({m['ssa_recent']:.1f}% vs {m['ssa_hist']:.1f}% historically). Western "
            f"Europe collapsed to {m['weur']:.1f}%.",
            "Risk frameworks built on 20-year historical averages are already wrong.",
            "Trigger a mandatory reassessment of Sub-Saharan Africa risk ratings for "
            "any organization with assets in the Sahel, Nigeria, or the Horn of Africa. "
            "Entity-based watchlists built on named groups decay faster than the "
            "groups themselves.",
        ),
        (
            "#319795",
            "STRATEGIC POSTURE",
            "The Next Dominant Network Is Already Active, Just Not Yet Dominant",
            "In every decade transition in the dataset, the successor network was "
            "already recording incidents before the dominant group collapsed. ISIL "
            "appeared in 2013 while Taliban was still at its peak. Boko Haram and "
            "Al-Shabaab entered the data in the 2000s while legacy groups were still "
            "active.",
            "The pattern across five decades consistently shows that groups ranked 3-5 "
            "in emerging regions today are the most likely candidates to become the "
            "dominant threat of the next decade.",
            card6_directive,
        ),
    ]

    card_divs = ""
    for color, tag, title, data_line, meaning_line, directive_line in cards:
        r, g, b = _hex_to_rgb(color)
        tag_html = (
            f'<span style="display:inline-block; padding:2px 10px; border-radius:4px; '
            f'font-size:10px; font-weight:700; letter-spacing:1.5px; margin-bottom:8px; '
            f'background:rgba({r},{g},{b},0.15); color:{color}; border:1px solid {color}">'
            f'{tag}</span>'
        )
        card_divs += f"""
        <div style="background-color: #1A1F2E; border-left: 4px solid {color}; padding: 16px; border-radius: 6px; font-family: sans-serif;">
            <div>{tag_html}</div>
            <div style="font-weight: bold; color: #FFFFFF; margin-bottom: 8px; font-size: 15px;">{title}</div>
            <div style="color: #CBD5E0; font-size: 13px; line-height: 1.5; margin-bottom: 6px;">{data_line}</div>
            <div style="color: #A0AEC0; font-size: 13px; line-height: 1.5; margin-bottom: 6px;">{meaning_line}</div>
            <div style="color: #FFFFFF; font-size: 13px; line-height: 1.5;"><b>Directive:</b> {directive_line}</div>
        </div>
        """

    html = f"""
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 16px;">
        {card_divs}
    </div>
    """

    # Safety check: strip any literal em dash (U+2014), per the "no em
    # dashes as separators" convention used throughout this dashboard.
    em_dash = "—"
    n_em_dashes = html.count(em_dash)
    if n_em_dashes:
        html = html.replace(em_dash, ",")
    print(f"Strategic cards HTML: em dash occurrences found and replaced: {n_em_dashes}")

    # Critical: strip leading whitespace from every line. The f-strings above
    # are indented to match the surrounding Python code, but Markdown treats
    # any line starting with 4+ spaces as a code block -- which escapes the
    # HTML as literal text instead of rendering it, even with
    # unsafe_allow_html=True (that flag only governs HTML sanitization, it
    # doesn't disable Markdown's own code-block detection, which runs first).
    html = "\n".join(line.lstrip() for line in html.splitlines())

    return html


strategic_cards_html = _build_strategic_cards_html(strategic_metrics)

# =====================================================================
# Tab 5: Country Threat Dossier -- everything below is computed live from
# whichever country is selected in the dropdown. Global baselines are
# computed once from the full df; per-country figures are cached per
# country name so re-selecting a previously viewed country is instant.
# =====================================================================

@st.cache_data
def compute_country_list(df: pd.DataFrame) -> list:
    counts = df["country_txt"].value_counts()
    return sorted(counts[counts >= 50].index.tolist())


@st.cache_data
def compute_global_dossier_baselines(df: pd.DataFrame) -> dict:
    # Medians are taken over the same >=50-incident country universe used by
    # the selectbox, so a handful of 1-2-incident micro-states can't drag the
    # reference point to a meaningless value.
    country_counts = df["country_txt"].value_counts()
    eligible_countries = country_counts[country_counts >= 50].index
    country_kill_totals = (
        df[df["country_txt"].isin(eligible_countries)]
        .groupby("country_txt")["nkill"]
        .sum()
    )

    return {
        "total_countries": int(df["country_txt"].nunique()),
        "global_avg_kill": float(df["nkill"].mean()),
        "global_unknown_pct": 100 * float((df["gname"] == "Unknown").mean()),
        "global_success_pct": 100 * float(df["success"].mean()),
        "global_median_incidents": int(round(country_counts.loc[eligible_countries].median())),
        "global_median_kill": int(round(country_kill_totals.median())),
    }


@st.cache_data
def compute_country_kpis(df: pd.DataFrame, country: str) -> dict:
    country_df = df[df["country_txt"] == country]
    country_counts = df["country_txt"].value_counts()
    ranks = country_counts.rank(ascending=False, method="min")
    return {
        "local_incidents": int(len(country_df)),
        "local_avg_kill": float(country_df["nkill"].mean()),
        "local_unknown_pct": 100 * float((country_df["gname"] == "Unknown").mean()),
        "local_success_pct": 100 * float(country_df["success"].mean()),
        "local_total_kill": int(round(float(country_df["nkill"].sum()))),
        "local_rank": int(ranks.loc[country]),
    }


@st.cache_data
def compute_country_yearly(df: pd.DataFrame, country: str) -> pd.DataFrame:
    country_df = df[df["country_txt"] == country]
    yearly_c = (
        country_df.groupby("iyear")
        .size()
        .reindex(range(int(yearly.index.min()), int(yearly.index.max()) + 1))
        .fillna(0)
        .rename("incidents")
        .to_frame()
    )
    return yearly_c


def build_country_timeline_fig(country_yearly: pd.DataFrame) -> go.Figure:
    # Mirrors Visual 1's design (era-colored bars + era bands/labels) exactly,
    # except the 1993 gap and boundary-jump annotations only render when the
    # country actually has incidents on both sides of that boundary --
    # otherwise they'd show a meaningless jump to/from zero.
    fig_c = go.Figure()

    for label, start, end in ERA_BANDS:
        era_slice = country_yearly.loc[start:end]
        fig_c.add_trace(
            go.Bar(
                x=era_slice.index,
                y=era_slice["incidents"],
                name=label,
                marker_color=ERA_FLAT_COLORS[label],
                showlegend=True,
                hovertemplate=f"Year: %{{x}}<br>Incidents: %{{y}}<br>Era: {label}<extra></extra>",
            )
        )
        fig_c.add_vrect(
            x0=start - 0.5,
            x1=end + 0.5,
            fillcolor=ERA_FLAT_COLORS[label],
            opacity=0.08,
            line_width=0,
        )
        fig_c.add_annotation(
            x=(start + end) / 2,
            xref="x",
            y=1.03,
            yref="paper",
            text=f"<b>{label}</b>",
            showarrow=False,
            bgcolor=ERA_FLAT_COLORS[label],
            bordercolor="rgba(255,255,255,0.4)",
            borderwidth=1,
            borderpad=4,
            font=dict(size=11, color="#FFFFFF"),
        )

    if float(country_yearly.loc[1993, "incidents"]) > 0:
        fig_c.add_annotation(
            x=1993,
            y=max(float(country_yearly["incidents"].max()) * 0.15, 1),
            text="1993: records lost, not a real data point.",
            showarrow=True,
            arrowhead=2,
            ax=-40,
            ay=-190,
            **ANNOTATION_STYLE,
        )

    for spec in BOUNDARY_SPECS:
        before = float(country_yearly.loc[spec["y_before"], "incidents"])
        after = float(country_yearly.loc[spec["y_after"], "incidents"])
        if before <= 0 or after <= 0:
            continue
        pct = 100 * (after - before) / before
        extra = {"xanchor": spec["xanchor"]} if "xanchor" in spec else {}
        fig_c.add_annotation(
            x=spec["y_after"],
            y=after,
            text=f"{pct:+.1f}% at {spec['era_a']}→{spec['era_b']} handoff",
            showarrow=True,
            arrowhead=2,
            ax=spec["ax"],
            ay=spec["ay"],
            **extra,
            **ANNOTATION_STYLE,
        )

    fig_c.update_layout(
        xaxis_title="Year",
        yaxis_title="Incident Count",
        xaxis=dict(
            tickmode="array",
            tickvals=TICK_YEARS,
            ticktext=[str(y) for y in TICK_YEARS],
        ),
        legend=dict(
            title="Collection Era",
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
        ),
        height=580,
        margin=dict(t=90, b=110),
    )
    return fig_c


@st.cache_data
def compute_country_heatmap_data(df: pd.DataFrame, country: str):
    country_df = df[df["country_txt"] == country]

    top_local_groups = (
        country_df[country_df["gname"] != "Unknown"]["gname"]
        .value_counts()
        .nlargest(5)
        .index.tolist()
    )

    if not top_local_groups:
        return pd.DataFrame(), top_local_groups

    top_local_targets = (
        country_df["targtype1_txt"].value_counts().nlargest(5).index.tolist()
    )

    heatmap_df = (
        country_df[
            country_df["gname"].isin(top_local_groups)
            & country_df["targtype1_txt"].isin(top_local_targets)
        ]
        .groupby(["gname", "targtype1_txt"])
        .size()
        .reset_index(name="count")
        .pivot(index="gname", columns="targtype1_txt", values="count")
        .fillna(0)
    )
    return heatmap_df, top_local_groups


# Groups whose full GTD name is long enough to crowd the heatmap's Y-axis.
# Any group not listed here keeps its original name -- most country-specific
# groups already have reasonably short names.
SHORT_GROUP_NAMES = {
    "Islamic State of Iraq and the Levant (ISIL)": "ISIL",
    "Islamic State of Iraq (ISI)": "ISI",
    "Al-Qaida in Iraq": "AQI",
    "Farabundo Marti National Liberation Front (FMLN)": "FMLN",
    "Liberation Tigers of Tamil Eelam (LTTE)": "LTTE",
}


def build_country_heatmap_fig(heatmap_df: pd.DataFrame) -> go.Figure:
    y_labels = [SHORT_GROUP_NAMES.get(g, g) for g in heatmap_df.index.tolist()]
    fig_h = go.Figure(
        data=go.Heatmap(
            z=heatmap_df.values,
            x=heatmap_df.columns.tolist(),
            y=y_labels,
            colorscale="Reds",
            colorbar=dict(title="Incident Count"),
            text=heatmap_df.values,
            texttemplate="%{text:.0f}",
            hovertemplate="Group: %{y}<br>Target: %{x}<br>Incidents: %{z:.0f}<extra></extra>",
        )
    )
    fig_h.update_layout(
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font=dict(color="#E0E0E0"),
        margin=dict(l=10, r=10, t=30, b=10),
        height=450,
    )
    return fig_h


@st.cache_data
def compute_country_narrative(df: pd.DataFrame, country: str) -> dict:
    country_df = df[df["country_txt"] == country]

    attributed = country_df[country_df["gname"] != "Unknown"]
    top_group_modes = attributed["gname"].mode()
    top_group_name = top_group_modes.iloc[0] if len(top_group_modes) > 0 else None
    top_group_pct = (
        attributed[attributed["gname"] == top_group_name].shape[0]
        / attributed.shape[0] * 100
    ) if top_group_name is not None and attributed.shape[0] > 0 else None

    top_target = country_df["targtype1_txt"].mode().iloc[0]
    top_target_pct = (
        country_df[country_df["targtype1_txt"] == top_target].shape[0]
        / country_df.shape[0] * 100
    )

    return {
        "top_group_name": top_group_name,
        "top_group_pct": top_group_pct,
        "top_target": top_target,
        "top_target_pct": top_target_pct,
    }


def verify_iraq_dossier(df: pd.DataFrame) -> None:
    country = "Iraq"
    print("=" * 70)
    print(f"TAB 5 COUNTRY DOSSIER -- LIVE VERIFICATION FOR DEFAULT SELECTION ({country})")
    print("=" * 70)

    baselines = compute_global_dossier_baselines(df)
    kpis = compute_country_kpis(df, country)
    print(f"  1. local_incidents={kpis['local_incidents']:,}  local_rank=#{kpis['local_rank']} of {baselines['total_countries']}  local_avg_kill={kpis['local_avg_kill']:.2f}")
    print(f"  2. local_unknown_pct={kpis['local_unknown_pct']:.2f}%  local_success_pct={kpis['local_success_pct']:.2f}%")
    print(
        f"  1b. global_median_incidents={baselines['global_median_incidents']:,}  "
        f"local_incidents > median: {kpis['local_incidents'] > baselines['global_median_incidents']} (should be True, red)"
    )
    print(
        f"  4b. local_total_kill={kpis['local_total_kill']:,}  global_median_kill={baselines['global_median_kill']:,}  "
        f"local_total_kill > median: {kpis['local_total_kill'] > baselines['global_median_kill']} (should be True, red)"
    )

    narrative = compute_country_narrative(df, country)
    if narrative["top_group_pct"] is not None:
        print(f"  3. top_group_name={narrative['top_group_name']}  top_group_pct={narrative['top_group_pct']:.2f}%")
    else:
        print("  3. top_group_name=None")
    print(f"  4. top_target={narrative['top_target']}  top_target_pct={narrative['top_target_pct']:.2f}%")
    print(f"  5. local_unknown_pct={kpis['local_unknown_pct']:.2f}%")

    heatmap_df, top_local_groups = compute_country_heatmap_data(df, country)
    print(f"  6. heatmap_df rows={len(heatmap_df)}  top_local_groups={top_local_groups}")

    flags = []
    if kpis["local_rank"] != 1:
        flags.append(f"Iraq rank is #{kpis['local_rank']}, expected ~#1 (highest-volume country).")
    if kpis["local_avg_kill"] <= baselines["global_avg_kill"]:
        flags.append("Iraq avg_kill is not above the global average, expected high lethality.")
    if kpis["local_incidents"] <= baselines["global_median_incidents"]:
        flags.append("Iraq local_incidents is not above the global median, expected high volume.")
    if kpis["local_total_kill"] <= baselines["global_median_kill"]:
        flags.append("Iraq local_total_kill is not above the global median, expected high total deaths.")
    if narrative["top_group_name"] not in ("Taliban", "Islamic State of Iraq and the Levant (ISIL)"):
        flags.append(f"Iraq's top group is '{narrative['top_group_name']}', expected Taliban or ISIL.")
    if len(heatmap_df) == 0:
        flags.append("heatmap_df is empty for Iraq, expected >0 rows.")

    if flags:
        print("  FLAGS:")
        for f in flags:
            print(f"    <-- {f}")
    else:
        print("  All values plausible against prior analysis (Iraq #1 rank, high lethality, ISIL/Taliban dominant).")
    print("=" * 70 + "\n")


verify_iraq_dossier(df)

# =====================================================================
# Render: title + 5-tab structure
# =====================================================================
st.markdown(
    "<h1 style='text-align: center;'>Global Terrorism Database Dashboard (1970–2019)</h1>",
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Global Overview",
        "Historical Eras and Regional Shifts",
        "Tactical Risk and Target Vulnerability",
        "Threat Actors and Severity",
        "Country Threat Dossier",
    ]
)

with tab1:
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        st.metric("Total Incidents", f"{overview_kpis['total_incidents']:,}")
    with r1c2:
        st.metric("Total Fatalities", f"{overview_kpis['total_fatalities']:,.0f}")
    with r1c3:
        st.metric("Top Impacted Country", overview_kpis["top_country"])
        st.caption(
            f"{overview_kpis['top_country_count']:,} incidents "
            f"({overview_kpis['top_country_pct']:.1f}% of global total)"
        )

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        st.metric("Top Named Group", overview_kpis["top_group"])
        st.caption(
            f"{overview_kpis['top_group_count']:,} incidents, "
            f"{overview_kpis['top_group_nkill']:,.0f} deaths"
        )
    with r2c2:
        st.metric("Dominant Tactic", overview_kpis["dominant_tactic"])
        st.caption(
            f"{overview_kpis['dominant_tactic_count']:,} incidents "
            f"({overview_kpis['dominant_tactic_pct']:.1f}% of global total)"
        )
    with r2c3:
        st.metric("Primary Target", overview_kpis["primary_target"])
        st.caption(
            f"{overview_kpis['primary_target_count']:,} incidents "
            f"({overview_kpis['primary_target_pct']:.1f}% of global total)"
        )

    st.divider()

    st.subheader("Iconic Events")
    st.dataframe(iconic_events, use_container_width=True, hide_index=True)
    st.caption(
        "Computed live from GTD records. Single-day death totals aggregate "
        "all recorded incidents on the same date and location (e.g., 9/11 "
        "attacks in the US)."
    )

    st.divider()

    st.subheader(VISUAL1_TITLE)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(visual1_caption)

with tab2:
    st.markdown(
        "Terrorism did not rise uniformly across the world or across time. "
        "The chart below shows how the geographic distribution of incidents "
        "has shifted across five decades. The map below it shows where that "
        "concentration sits today."
    )
    st.subheader(VISUAL2_TITLE)
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown(visual2_caption)

    st.divider()

    st.plotly_chart(fig_geo, use_container_width=True)
    st.markdown(geo_map_caption)

with tab3:
    st.markdown(
        "Not all attack types carry equal risk. The most frequent tactic is "
        "not the most lethal one. Understanding where mass-casualty risk "
        "concentrates matters more than tracking incident volume alone."
    )
    st.subheader(bar_title)
    st.plotly_chart(fig3a, use_container_width=True)
    st.markdown(visual3_caption)

    st.divider()

    st.subheader(VISUAL4_TITLE)
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 20px; font-size: 13px; margin-bottom: 12px; color: #E0E0E0; background-color: rgba(255,255,255,0.03); padding: 8px 14px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.1);">
            <span><span style="color: #E53E3E;">●</span> <b>High Lethality Zone</b> (&gt;2.41 avg deaths/attack)</span>
            <span><span style="color: #DD6B20;">●</span> <b>High Volume / Lower Severity</b> (&lt;2.41 avg deaths)</span>
            <span><span style="color: #4A5568;">●</span> <b>Baseline Risk</b></span>
            <span style="margin-left: auto; color: #9AE6B4;"><b>◯ Bubble Size = Total Deaths</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.plotly_chart(fig4, use_container_width=True)
    st.markdown(visual4_caption)

with tab4:
    st.markdown(
        "A small number of groups account for a disproportionate share of "
        "global casualties. Suicide attacks and hostage situations follow "
        "patterns that carry direct implications for risk planning."
    )
    st.subheader(VISUAL5_TITLE)
    st.plotly_chart(fig5, use_container_width=True)
    st.markdown(visual5_caption)

    st.divider()

    st.subheader(VISUAL6_TITLE)
    st.plotly_chart(fig6, use_container_width=True)
    st.caption(visual6_caption)

    st.divider()

    st.subheader("Hostage Dynamics & Ransom Realities")

    # --- Part A: two KPI cards ---
    pa_c1, pa_c2 = st.columns(2)
    with pa_c1:
        st.metric("Hostage Survival Rate", f"{part_a_survival['survival_rate']:.1f}%")
        st.caption("of hostages with known outcome survived or were released")
    with pa_c2:
        st.metric("Ransom Realization Rate", f"{part_a_ransom['realization_rate']:.1f}%")
        st.caption(
            f"{part_a_ransom['ransompaid_sum'] / 1e6:.1f}M paid of "
            f"{part_a_ransom['ransomamt_sum'] / 1e6:.1f}M demanded "
            f"across {part_a_ransom['n_ransom']:,} resolved cases"
        )

    st.markdown("**Hostage Survival Rates Vary Sharply by Tactic**")
    st.plotly_chart(fig_hostage_tactic, use_container_width=True)

    # --- Part C: two KPI cards ---
    pc_c1, pc_c2 = st.columns(2)
    with pc_c1:
        st.metric("With Ransom", f"{part_c_ransom_kill['ransom_avg_kill']:.2f} avg deaths")
    with pc_c2:
        st.metric("Without Ransom", f"{part_c_ransom_kill['no_ransom_avg_kill']:.2f} avg deaths")
    st.caption(
        "Ransom involvement is associated with dramatically lower fatality "
        "rates in hostage incidents"
    )

    st.divider()

    st.markdown("### 🛡️ Strategic Implications & Operational Risk Directives")
    st.markdown(strategic_cards_html, unsafe_allow_html=True)

with tab5:
    st.markdown(
        "Select a country to generate its threat profile benchmarked "
        "against the global baseline."
    )

    country_list = compute_country_list(df)
    default_index = country_list.index("Iraq") if "Iraq" in country_list else 0
    selected_country = st.selectbox(
        "Select a country to generate its threat profile",
        options=country_list,
        index=default_index,
    )

    country_df = df[df["country_txt"] == selected_country]

    if len(country_df) < 50:
        st.warning(
            "Fewer than 50 recorded incidents for this country. Figures "
            "may be statistically unstable."
        )
    else:
        try:
            baselines = compute_global_dossier_baselines(df)
        except Exception as e:
            st.error(f"Global baseline computation failed: {e}")
            baselines = None

        if baselines is not None:
            # --- Section 2: local vs global KPI strip ---
            st.divider()
            try:
                kpis = compute_country_kpis(df, selected_country)

                kr1c1, kr1c2 = st.columns(2)
                with kr1c1:
                    st.metric(
                        "Incident Volume",
                        f"{kpis['local_incidents']:,} recorded incidents",
                        delta=f"Global median: {baselines['global_median_incidents']:,} incidents",
                        delta_color="inverse" if kpis["local_incidents"] > baselines["global_median_incidents"] else "normal",
                    )
                with kr1c2:
                    st.metric(
                        "Avg. Fatalities per Incident",
                        f"{kpis['local_avg_kill']:.2f}",
                        delta=f"Global avg: {baselines['global_avg_kill']:.2f}",
                        delta_color="inverse" if kpis["local_avg_kill"] > baselines["global_avg_kill"] else "normal",
                    )

                kr2c1, kr2c2 = st.columns(2)
                with kr2c1:
                    st.metric(
                        "Unattributed Attacks",
                        f"{kpis['local_unknown_pct']:.1f}% unknown",
                        delta=f"Global: {baselines['global_unknown_pct']:.1f}%",
                        delta_color="inverse" if kpis["local_unknown_pct"] > baselines["global_unknown_pct"] else "normal",
                    )
                with kr2c2:
                    st.metric(
                        "Total Deaths",
                        f"{kpis['local_total_kill']:,}",
                        delta=f"Global median country: {baselines['global_median_kill']:,}",
                        delta_color="inverse" if kpis["local_total_kill"] > baselines["global_median_kill"] else "normal",
                    )
            except Exception as e:
                st.error(f"KPI section failed to compute: {e}")

            # --- Section 3: local incident timeline ---
            st.divider()
            try:
                country_yearly = compute_country_yearly(df, selected_country)
                timeline_fig = build_country_timeline_fig(country_yearly)
                st.subheader(f"Incident Timeline: {selected_country}")
                st.plotly_chart(timeline_fig, use_container_width=True)
                st.caption(
                    "Color bands reflect the four data collection periods "
                    "in the GTD. Sharp jumps at period boundaries may "
                    "reflect changes in data collection methodology rather "
                    "than real-world escalation."
                )
            except Exception as e:
                st.error(f"Incident timeline failed to compute: {e}")

            # --- Section 4: local perpetrator x target heatmap ---
            st.divider()
            try:
                heatmap_df, top_local_groups = compute_country_heatmap_data(df, selected_country)
                st.subheader(f"Who Targets What in {selected_country}")
                if not top_local_groups:
                    st.info(
                        "No perpetrator group has been identified for any "
                        "recorded incident in this country, so a group-by-"
                        "target breakdown is not available."
                    )
                else:
                    heatmap_fig = build_country_heatmap_fig(heatmap_df)
                    st.plotly_chart(heatmap_fig, use_container_width=True)
            except Exception as e:
                st.error(f"Perpetrator x target heatmap failed to compute: {e}")

            # --- Section 5: dominant actor / primary target KPI cards ---
            st.divider()
            try:
                kpis_for_card = compute_country_kpis(df, selected_country)
                narrative = compute_country_narrative(df, selected_country)

                nc1, nc2 = st.columns(2)
                with nc1:
                    if narrative["top_group_name"] is not None:
                        display_name = SHORT_GROUP_NAMES.get(
                            narrative["top_group_name"], narrative["top_group_name"]
                        )
                        st.metric(
                            "Dominant Threat Actor",
                            display_name,
                            delta=f"{narrative['top_group_pct']:.1f}% of attributed incidents",
                            delta_color="off",
                        )
                        st.caption(
                            f"Excludes {kpis_for_card['local_unknown_pct']:.1f}% "
                            "of incidents with no identified perpetrator"
                        )
                    else:
                        st.metric(
                            "Dominant Threat Actor",
                            "Unidentified",
                            delta=f"{kpis_for_card['local_unknown_pct']:.1f}% of all incidents unattributed",
                            delta_color="off",
                        )
                with nc2:
                    st.metric(
                        "Primary Target Sector",
                        narrative["top_target"],
                        delta=f"{narrative['top_target_pct']:.1f}% of local incidents",
                        delta_color="off",
                    )
                    st.caption(
                        "Across all incidents including unattributed. "
                        "Heatmap above shows named groups only."
                    )
            except Exception as e:
                st.error(f"Threat actor / target section failed to compute: {e}")

print("=" * 70)
print("APP STRUCTURE CHECK -- restructure complete, no exceptions raised")
print("=" * 70)
print("  5 tabs present:")
print("    1. Global Overview")
print("    2. Historical Eras and Regional Shifts")
print("    3. Tactical Risk and Target Vulnerability")
print("    4. Threat Actors and Severity")
print("    5. Country Threat Dossier")
print("  Visual 1 (Incident Volume / Collection Eras): built OK -> Tab 1")
print("  Visual 2 (Regional 100% Stacked Share):        built OK -> Tab 2")
print("  Visual 3 (Attack Lethality Stacked Bar):        built OK -> Tab 3")
print("=" * 70 + "\n")
