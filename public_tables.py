"""Build the public-case tables and vector figures from checked replication outputs."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from public_case import DATA, NODES, RESULTS, WEATHER
from report import COLORS, TABLES, figure, texnum, write_table


def result(name):
    return pd.read_csv(RESULTS / f"public_{name}.csv")


def fmt(x, places=2):
    return "---" if pd.isna(x) else f"${texnum(x, places)}$"


def interval(low, high, places=2):
    return f"$[{texnum(low, places)},\\ {texnum(high, places)}]$"


def probability(x):
    if pd.isna(x):
        return "---"
    if x >= .001:
        return f"${x:.3f}$"
    mantissa, exp = f"{x:.1e}".split("e")
    return rf"${mantissa}\times 10^{{{int(exp)}}}$"


def annual_table():
    reg = result("npl_regressions")
    rows = []
    for group, block in reg.groupby("fit", sort=False):
        for hazard in ("EHD", "DRI"):
            pair = block.loc[block.hazard.eq(hazard)]
            base = pair.loc[pair.dropped_year.eq(0)].iloc[0]
            kept = pair.loc[pair.dropped_year.ne(0)].path_product
            rows.append([
                group.capitalize(), hazard, int(base.n), fmt(base.weather_to_agr, 3),
                fmt(base.agr_to_npl, 4), fmt(base.weather_to_npl, 4),
                fmt(base.path_product, 4), interval(kept.min(), kept.max(), 4),
            ])
    group_diff = reg.pivot(index=["dropped_year", "hazard"], columns="fit", values="path_product")
    differences = group_diff["higher share"] - group_diff["lower share"]
    contrasts = []
    for hazard in ("EHD", "DRI"):
        full = differences.loc[(0, hazard)]
        loo = differences.loc[(slice(1, None), hazard)]
        contrasts.append([r"Higher $-$ lower", hazard, "---", "---", "---", "---", fmt(full, 4),
                          interval(loo.min(), loo.max(), 4)])
    write_table("public_npl", ["Fit", "Hazard", r"$n$", r"$a$", r"$b$", r"$c$", r"$ab$",
                               "Delete-one-year range for $ab$"],
                "llrrrrrr", [rows, contrasts], "Annual agriculture and NPL regressions, 2011--2017.",
                "tab:public_npl",
                r"$a$ is the hazard coefficient in the growth regression, $b$ is the growth "
                r"coefficient in the NPL regression and $c$ is the corresponding hazard "
                r"coefficient in that regression. The outcome is in percentage points. EHD is "
                r"measured in ten area-weighted days. Both equations include the four hazards "
                r"and province and year effects. The last two rows are differences of products "
                r"using the same omitted year in both groups.")
    archived = {}
    for line in (TABLES / "province_groups.tex").read_text(encoding="utf-8").splitlines():
        if line.endswith(("Northern " + r"\\" , "Southern " + r"\\")):
            province, _, geo = line.split(" & ")
            archived[province] = geo.split()[0]
    groups = result("npl_groups")
    assert set(groups.province) == set(archived)
    rows = [[g.province, f"{100*g.share:.2f}", g.group.capitalize(), archived[g.province]]
            for g in groups.itertuples()]
    write_table("public_groups", ["Province", "Primary share (\\%)", "Annual group",
                                 "Archived geography"], "lrll", [rows],
                "Province assignments for the annual agricultural comparison.",
                "tab:province_groups_A1",
                "The share averages the five annual primary-industry shares of nominal GDP over 2005--2009. "
                "Higher share means above the across-province median. Geography labels are archival.")


def market_tables():
    raw = result("lgfv_edges")
    e = raw.loc[raw.selected].sort_values(["lag", "target", "source"])
    rows = [[r.source, r.target, r.lag, fmt(r.weight, 4), f"{100*r.frequency:.1f}"]
            for r in e.itertuples()]
    write_table("public_edges", ["Source", "Target", "Lag", "Refitted weight", "Inclusion (\\%)"],
                "llrrr", [rows], "Selected edges in the quarterly public-data graph.",
                "tab:public_edges",
                r"Weights are in standardized fitted units. Inclusion is the fraction of joint "
                r"time-block draws that selected the same directed edge and lag.")
    p = result("lgfv_shapley").query("fit == 'selected'")
    rows = []
    for h, block in p.groupby("H"):
        group = []
        for hazard in WEATHER:
            pair = block.loc[block.hazard.eq(hazard)].set_index("component")
            total = pair.loc["total"]

            def component(label):
                s = pair.loc[label]
                value = "---" if pd.isna(s["share"]) else f"{100*s['share']:.0f}"
                return f"{fmt(s.signed)} ({value})"

            group.append([h, hazard, component("AGR"), component("bypass"), fmt(total.signed),
                          interval(total.low, total.high)])
        rows.append(group)
    write_table("public_shapley", [r"$H$", "Hazard", "AGR", "Bypass", "Signed total",
                                   "90\\% stability band for total"],
                "rlrrrr", rows, "Cumulative allocations to the quarterly LGFV yield spread.",
                "tab:public_shapley",
                r"Signed sums are in basis points per input unit. Units are one area-weighted day for "
                r"EHD, one log-index unit for FLD, one negative SPEI unit for DRI and one percentage "
                r"point of anomaly for PCY. Parentheses show absolute shares in percent. "
                r"A dash indicates undefined shares at zero absolute mass. $H=0$ is contemporaneous.")
    q = result("lgfv_sensitivity")
    rows = [[r.case, r.lag, r.edges, fmt(r.radius, 3), *(fmt(getattr(r, hz)) for hz in WEATHER)]
            for r in q.itertuples()]
    write_table("public_sensitivity", ["Specification", r"$p$", "Edges", r"$\rho(C)$", *WEATHER],
                "lrrrrrrr", [rows],
                "Sensitivity of the cumulative $H=8$ hazard-to-spread sums.",
                "tab:public_sensitivity",
                "All rows use the same province-quarters before lag construction. The precipitation "
                "and flood checks change the source definition. Units are basis points per input "
                "unit under the stated definition.")
    meta = json.loads((RESULTS / "public_lgfv_fit.json").read_text(encoding="utf-8"))
    oriented = result("lgfv_orientation").query("H == 8 and hazard == 'FLD'")
    fld = p.query("H == 8 and hazard == 'FLD' and component == 'total'").iloc[0]
    edge = e.query("source == 'FLD' and target == 'SPR' and lag == 0").iloc[0]
    macro = {
        "PublicNRows": meta["rows"], "PublicLag": meta["p"], "PublicPenalty": meta["penalty"],
        "PublicEdges": meta["edges"], "PublicRadius": f"{meta['radius']:.3f}",
        "PublicDraws": meta["bootstrap_draws"], "PublicFloodFrequency": f"{100*edge.frequency:.1f}",
        "PublicFloodTotal": f"{fld.signed:.2f}", "PublicEquivalent": meta["equivalent"],
        "PublicCompelled": meta["compelled"], "PublicReversible": meta["reversible"],
        "PublicOrientationLow": f"{oriented.total.min():.2f}", "PublicOrientationHigh": f"{oriented.total.max():.2f}",
        "PublicBootstrapRadiusLow": f"{meta['bootstrap_radii'][0]:.3f}",
        "PublicBootstrapRadiusHigh": f"{meta['bootstrap_radii'][1]:.3f}",
    }
    (TABLES / "public_macros.tex").write_text(
        "\n".join("\\newcommand{\\" + key + "}{" + str(value) + "}" for key, value in macro.items()) + "\n",
        encoding="utf-8"
    )

    matrix = np.zeros((3, len(NODES), len(NODES)))
    for r in e.itertuples():
        matrix[r.lag, NODES.index(r.target), NODES.index(r.source)] = r.weight
    lim = np.abs(matrix).max()
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.2), layout="constrained")
    for lag, ax in enumerate(axes):
        image = ax.imshow(matrix[lag], cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set(title=("Contemporaneous", "Lag 1", "Lag 2")[lag], xticks=range(6), yticks=range(6),
               xticklabels=NODES, yticklabels=NODES, xlabel="Source")
        ax.tick_params(axis="x", rotation=45, labelsize=8, length=0)
        ax.tick_params(axis="y", labelsize=8, length=0)
        for delim in (3.5, 4.5):
            ax.axhline(delim, color="#69737A", lw=.65)
            ax.axvline(delim, color="#69737A", lw=.65)
        for i, j in np.argwhere(matrix[lag] != 0):
            val = matrix[lag, i, j]
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(val) > .66*lim else "#121212")
    axes[0].set_ylabel("Target")
    fig.colorbar(image, ax=axes, shrink=.73, pad=.025).set_label("Coefficient")
    figure(fig, "public_heatmaps")


def descriptive_outputs():
    q, annual = result("lgfv_sample"), result("npl_sample")
    rows = []
    for frame, fields, frequency in [(q, NODES, "Quarterly"),
                                      (annual, ["AGR", "delta_NPL"], "Annual")]:
        for node in fields:
            levels = frame[node]
            name = r"$\Delta$NPL" if node == "delta_NPL" else node
            rows.append([frequency, name, levels.count(), fmt(levels.min()),
                         fmt(levels.median()), fmt(levels.max())])
    write_table("public_data_summary", ["Frequency", "Input", "Cells", "Min.", "Median", "Max."],
                "llrrrr", [rows], "Descriptive statistics of the two estimation samples.",
                "tab:public_data_summary",
                "Quarterly AGR is year-on-year log growth of the gross-output proxy in percent. "
                "Annual AGR is official primary-industry growth in percent. SPR is in basis points. "
                "The annual NPL change is in percentage points.")
    npl = pd.read_csv(DATA / "CBRC_NPL_Year_End_Benchmarks_2010_2017.csv")
    r = npl.groupby("quarter").npl_ratio_percent
    s = q.groupby("quarter").SPR
    fig, axes = plt.subplots(1, 2, figsize=(7.65, 2.6), layout="constrained")
    for ax, grouped, label, step, color in zip(
        axes, (r, s), ("Commercial-bank NPL (%)", "LGFV yield spread (bp)"), (1, 4), COLORS
    ):
        med = grouped.median()
        periods = med.index.to_list()
        time = np.arange(len(periods))
        ax.fill_between(time, grouped.quantile(.25), grouped.quantile(.75), color=color, alpha=.18)
        ax.plot(time, med, color=color, lw=1.7, marker="o", markersize=3)
        ax.set(ylabel=label, xticks=time[::step], xticklabels=[q[:4] for q in periods[::step]])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE2E5", linewidth=.7)
        ax.tick_params(axis="x", labelsize=8)
    figure(fig, "public_financial_series")

    d = result("lgfv_diagnostics")
    rows = [[z.node, fmt(z.CD_raw), probability(z.CD_raw_nominal_p), fmt(z.CD_FE),
             fmt(z.CD_factor), z.rank, fmt(z.innovation_acf1, 3)] for z in d.itertuples()]
    write_table("public_diagnostics", ["Input", "Raw CD", "Nominal $p$", "After FE", "After PCA",
                                     "Rank", "Innovation ACF(1)"], "lrrrrrr", [rows],
                "Dependence and innovation diagnostics for the public quarterly panel.",
                "tab:public_diagnostics",
                "Post-transformation CD is descriptive. A constant sample series for one or more "
                "provinces prevents a raw CD statistic for FLD. ACF(1) uses adjoining innovations "
                "within provinces on the common response window.")
    a = result("lgfv_adf")
    assert a.lag.eq(1).all() and a.nobs.eq(18).all()
    rows = []
    for node in NODES:
        b = a.loc[a.node.eq(node)]
        rows.append([node, len(b), interval(b.ADF.min(), b.ADF.max()),
                     probability(b.nominal_p.min()), probability(b.nominal_p.max()),
                     int(b.ADF.lt(b.cv05).sum())])
    write_table("public_adf", ["Input", "Provinces tested", "ADF range", "Min. $p$", "Max. $p$",
                             "Below 5\\% critical value"], "lrrrrr", [rows],
                "Per-province ADF diagnostic, one lag and a constant.", "tab:public_adf",
                r"Each regression has 18 observations. The 1\%, 5\% and 10\% critical values "
                r"are $-3.859$, $-3.042$ and $-2.661$. Nominal tail areas are per province. "
                r"Constant series are omitted. These are separate univariate diagnostics.")


if __name__ == "__main__":
    annual_table()
    market_tables()
    descriptive_outputs()

