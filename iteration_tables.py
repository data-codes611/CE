"""Build the v5 stability, claim, and prediction exhibits from the frozen result CSVs."""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from public_case import RESULTS
from public_tables import fmt, interval
from report import COLORS, TABLES, figure, write_table


def read(name):
    return pd.read_csv(RESULTS/f"iteration_{name}.csv")


def graph():
    of=lambda k: json.loads((RESULTS/f"iteration_graph_fit_{k}.json").read_text(encoding="utf-8"))
    origin=json.loads((RESULTS/"public_lgfv_fit.json").read_text(encoding="utf-8"))
    ref=pd.read_csv(RESULTS/"public_lgfv_edges.csv").query("source=='SPR' and target=='SPR'").set_index("lag")
    rows=[["Balanced original fit",origin["N"],220,origin["rows"],origin["stable_edges"],
           *(f"{100*ref.loc[l,'frequency']:.1f}" for l in (1,2))]]
    for key,label in [
        ("quarter","Observed cells, issue amount weights"),
        ("quarter_equal","Observed cells, equal bond-month weights"),
        ("quarter_3months","Three months of trading, issue amounts"),
    ]:
        q=of(key)
        b=read("graph_edges_"+key).query("source=='SPR' and target=='SPR'").set_index("lag")
        rows.append([label,q["N"],q["available_cells"],q["rows"],q["stable"],
                     *(f"{100*b.loc[l,'frequency']:.1f}" for l in (1,2))])
    write_table("iter_graph",["Quarterly design","Provinces","Cells","Lag rows","Stable",
                             "SPR(1) \\%","SPR(2) \\%"],"lrrrrrr",[rows],
                "Coverage and directed-edge stability in the provincial market graphs.",
                "tab:iter_graph",
                r"SPR($\ell$) is the yield spread's own lag-$\ell$ arrow. The two right columns "
                r"report inclusion frequencies across 199 joint eight-quarter block draws. "
                r"Stable counts require full-sample selection and frequency strictly above 0.75. "
                r"The balanced original uses variable-wise PCA, estimated separately on every draw. "
                r"The observed-cell fits project out province and quarter effects. "
                r"The lag windows use only consecutive observed cells in each province.")


def physical_and_claims():
    s=read("annual_effects")
    t=read("crop_effects")
    groups=[]
    pretty={"growth":"Primary industry","grain_yield_log_growth":"Grain yield"}
    for outcome,label,subset in [
        ("growth","All-year SPEI",s.query("outcome=='growth' and specification in ['All years','Early','Late']")),
        ("growth","All-year soil water",s.query("outcome=='growth' and specification.str.contains('CPC')",engine="python")),
    ]:
        rows=[[label,pretty[r.outcome],r.specification.replace(" CPC soil water",""),r.n,
               fmt(r.estimate),interval(r.block_low,r.block_high)]
              for r in subset.itertuples()]
        groups.append(rows)
    for dry in ["SPEI","CPC soil water"]:
        table=t.loc[t.specification.str.startswith(dry)&~t.circular_blocks]
        rows=[[dry+" Apr.--Sep.",pretty[r.outcome],r.specification.rsplit(" ",1)[1].capitalize(),
               r.n,fmt(r.estimate),interval(r.block_low,r.block_high)] for r in table.itertuples()]
        groups.append(rows)
    write_table("iter_crop",["Drought measure","Outcome","Window","Cells",
                             "Estimate","Time-block band"],"lllrrr",groups,
                "Drought, primary-industry growth and grain yield.",
                "tab:iter_crop",
                r"Full, early and late refer to 2010--2023, 2010--2017 and 2018--2023. "
                r"The estimates are in percentage points of real growth or log yield growth "
                r"per unit of the stated drought measure. The measures have different scales. "
                r"Time-block bands are the 2.5th and 97.5th percentiles of 999 joint three-year "
                r"draws. Province-cluster intervals and circular-draw checks are included in the results files.")

    r=read("realized_damage_effects")
    pretty={"ratio":"Paid / written","claims":"Paid claims","premium":"Original premiums"}
    groups=[]
    windows=["2011--2018","2019--2022"]
    area=r.loc[r.variable.eq("reported_flood_bundle")]
    for window,(_,sub) in zip(windows,area.groupby("specification",sort=False)):
        rows=[]
        for obj in ("claims","premium","ratio"):
            q=sub.loc[sub.outcome.eq(obj)].iloc[0]
            rows.append([window,pretty[obj],q.n,fmt(q.estimate),
                         interval(q.province_low,q.province_high),interval(q.block_low,q.block_high),
                         interval(q.omit_period_min,q.omit_period_max)])
        groups.append(rows)
    write_table("iter_claims",["Window","Outcome","Cells","Estimate","Province interval",
                               "Time-block band","Omit one year"],"llrrrrr",groups,
                r"Reported flood-related crop damage and property insurance accounts.",
                "tab:iter_claims",
                r"Outcomes are $100$ times the log of the amount or the paid-to-written ratio. "
                r"The regressor is $\log(1+A)$ for reported affected crop area $A$ in thousand hectares. "
                r"Both reporting bundles include typhoons and geohazards. Each window uses province and "
                r"year effects plus heat, drought and precipitation controls. The bands resample joint "
                r"two-year blocks. The shorter window contains only four years.")
    fig,axes=plt.subplots(1,2,figsize=(7.35,2.75),sharex=True,layout="constrained")
    for (_,sub),ax,window,color in zip(area.groupby("specification",sort=False),axes,windows,COLORS):
        sub=sub.set_index("outcome").loc[["ratio","premium","claims"]]
        yy=np.arange(3)
        ax.axvline(0,color="#666",lw=.85)
        ax.hlines(yy,sub.province_low,sub.province_high,color="#7B878F",lw=.9)
        ax.hlines(yy,sub.block_low,sub.block_high,color=color,lw=2.0)
        ax.scatter(sub.estimate,yy,color=color,s=22,zorder=4)
        ax.set_yticks(yy,sub.index.map(pretty))
        ax.set(title=window.replace("--","–"),xlabel="Coefficient on log reported crop area")
        ax.grid(axis="x",color="#DFE7EC",lw=.5)
    figure(fig,"iteration_claims")


def market():
    t=read("market_effects")
    blocks=[]
    names={
        "Author monthly|spread_change":"Monthly, equal bond weights",
        "Author monthly|amount_weighted":"Monthly, issue amount weights",
        "2018–20|spread_change":"Monthly 2018--2020",
        "2021–23|spread_change":"Monthly 2021--2023",
        "Lead placebo|prechange":"Pre-event change in matched placebo sample",
        "Lead placebo|post_for_placebo":"Around-event change in placebo sample",
        "2018 overlap, monthly archive|spread_change":"2018 common cells, monthly archive",
        "2018 overlap, trade-day archive|spread_change":"2018 common cells, trade-day archive",
    }
    rows=[[names[r.specification+"|"+r.outcome],r.n,fmt(r.estimate),
           interval(r.province_low,r.province_high),interval(r.block_low,r.block_high)]
          for r in t.itertuples()]
    write_table("iter_market",["Fit","Cells","Estimate","Province interval","Time-block band"],
                "lrrrr",[rows[:4],rows[4:6],rows[6:]],"Flood starts and matched-bond yield-spread changes.",
                "tab:iter_market",
                r"Coefficients are in basis points per unit of the log flood-count index. "
                r"Cells contain the same bond at both endpoints. The last two rows use the same "
                r"55 overlapping province-months and province and calendar-month effects. "
                r"Time-block bands retain estimable draws. The split periods omit 16 deficient draws "
                r"each and the overlapping sample omits 29.")
    forecast=read("prediction_errors")
    w=forecast.pivot(index="model",columns="sample",values="RMSE")
    columns=["Issue amount weights","Equal bond-month weights","All three months"]
    rows=[[label,*[f"{w.loc[label,col]:.2f}" for col in columns]]
          for label in ["Historical province mean","Lag persistence","AR(1)","AR(2)","AR(2) + weather"]]
    write_table("iter_forecast",["Forecast", "Issue amount weights","Equal bond-month weights","Three months"],
                "lrrr",[rows],"One-quarter holdout prediction of relative LGFV spreads, RMSE in basis points.",
                "tab:iter_forecast",
                "The training dates end in 2020Q4. All methods use common consecutive rows within "
                "each sample. The 2021--2023 evaluation uses 255 cells for the two broad measures "
                "and 211 for the three-month restriction. The realized quarter mean defines the "
                "scored outcome and is absent from the forecast.")


if __name__=="__main__":
    graph()
    physical_and_claims()
    market()

