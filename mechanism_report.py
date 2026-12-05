"""Generate the sixth-revision exhibits from all recorded mechanism comparisons."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from public_case import RESULTS
from public_tables import fmt, interval
from report import TABLES, figure, write_table


def main():
    inf=pd.read_csv(RESULTS/"mechanism_inference.csv")
    inf["holm_all_18"]=multipletests(inf.wild_year_p,method="holm")[1]
    assert len(inf)==18
    inf.to_csv(RESULTS/"mechanism_inference_multiplicity.csv",index=False)
    items=[("Weather to water exposure","RAIN","water_share","Rain50 to water-affected share","rain"),
           ("Weather to drought exposure","DRI","drought_share","Dryness to drought-affected share","drought"),
           ("Conditioned loss exposure","drought_share","grain_growth","Drought share to grain yield growth","loss_drought"),
           ("Change in financial accounts","drought_share","claims_change","Drought share to paid-claim growth","loss_change_drought")]
    rows=[]
    for model,term,y,label,file in items:
        a=inf.loc[inf.model.eq(model)&inf.term.eq(term)&inf.outcome.eq(y)].iloc[0]
        raw=pd.read_csv(RESULTS/f"mechanism_{file}.csv")
        b=raw.loc[raw.outcome.eq(y)].iloc[0]
        np.testing.assert_allclose(a.estimate,b.estimate,atol=1e-10)
        rows.append([label,int(a.n),fmt(a.estimate,3),interval(a.twoway_low,a.twoway_high,3),
                     interval(b.block_low,b.block_high,3),fmt(a.wild_year_p,3)])
    write_table("mechanism_links",["Conditional association",r"$n$","Estimate","Two-way interval","Time-block band",r"Wild $p$"],
                "lrrrrr",[rows],"Weather, observed crop damage and financial adjustment.","tab:mechanism_links",
                r"Rain50 is the annual sum of province area fractions with daily grid rainfall at least 50 mm. "
                r"Affected shares are percentage points of all-crop sown area. Growth is $100\Delta\log$ of "
                r"direct grain yield or property paid claims. All models include the four weather controls "
                r"and province and year effects. The last two also include both damage shares and prior "
                r"log original premiums on 261 common observed cells in 29 provinces over 2011--2022. "
                r"The first two use their available reported-area samples, 2010--2022 and 2010--2023. "
                r"Two-way intervals cluster by province and year. Bands use 999 circular three-year "
                r"joint-date draws. Wild tests use 999 null-restricted year-cluster draws. These are "
                r"exploratory nominal results; the complete 18-test Holm adjustment is in the replication files.")

    paths=pd.read_csv(RESULTS/"mechanism_fixed_paths.csv")
    paths=paths.loc[paths.circular & paths.source.eq("DRI")]
    pretty={"water_share":"Through water damage","drought_share":"Through drought damage",
            "bypass":"Bypass","total":"Total"}
    groups=[]
    fig,axes=plt.subplots(1,2,figsize=(7.35,3.0),layout="constrained")
    for ax,outcome,title in zip(axes,["grain_growth","claims_change"],["Grain yield growth","Property paid-claim growth"]):
        sub=paths.loc[paths.target.eq(outcome)].set_index("part").loc[list(pretty)]
        groups.append([[title,pretty[k],fmt(r.estimate,3),interval(r.low,r.high,3)] for k,r in sub.iterrows()])
        ax.axvline(0,color=".65",lw=.8,zorder=0)
        for i,(k,r) in enumerate(sub.iterrows()):
            color="#1b7893" if k=="drought_share" else ("#9b4229" if k=="total" else "#737373")
            ax.plot([r.low,r.high],[3-i,3-i],color=color,lw=2)
            ax.plot(r.estimate,3-i,"o",color=color,ms=4.5)
        ax.set_yticks(range(4),list(pretty.values())[::-1],fontsize=8)
        ax.set_title(title,fontsize=10)
        ax.set_xlabel(r"Log-growth points per unit of dryness",fontsize=8)
        ax.grid(axis="x",alpha=.12)
        ax.tick_params(axis="x",labelsize=8)
    figure(fig,"mechanism_paths")
    write_table("mechanism_paths",["Outcome","Component","Estimate","Time-block band"],"llrr",groups,
                "Signed conditional decomposition of annual dryness.","tab:mechanism_paths",
                r"Both recursive equations use the identical 261 observed province-years in 2011--2022, "
                r"weather controls, prior premiums and province/year effects. Water and drought damage "
                r"are parallel candidate mediators. Shapley components plus bypass equal the reduced-form "
                r"coefficient exactly. Bands jointly refit both equations in 999 circular three-year draws. "
                r"The chosen same-year ordering is an accounting model and does not identify causal mediation.")

    cmp=pd.read_csv(RESULTS/"mechanism_comparator_inference.csv")
    rows=[]
    windows={"Common reported-loss sample":"2011--2022","Early common sample":"2011--2017","Late common sample":"2018--2022"}
    labels={"claims_change":"Property","personal_change":"Personal","sector_change_gap":"Property minus personal"}
    for r in cmp.loc[cmp.term.eq("drought_share")].itertuples():
        rows.append([windows[r.model],labels[r.outcome],int(r.n),fmt(r.estimate,3),interval(r.twoway_low,r.twoway_high,3),fmt(r.wild_year_p,3)])
    write_table("mechanism_comparator",["Window","Payment growth",r"$n$","Estimate","Two-way interval",r"Wild $p$"],
                "llrrrr",[rows],"Drought exposure and the paired insurance comparison.","tab:mechanism_comparator",
                r"Coefficients are per one percentage point of drought-affected sown area. The identical "
                r"equations additionally control prior property and personal premiums. Personal payments "
                r"include health, death and annuity benefits, and are an informative comparator rather than "
                r"a sharp zero-effect placebo. The coefficient of the difference equals the difference "
                r"of the two component coefficients. Late-sample financial estimates are imprecise.")

    s=pd.concat([pd.read_csv(RESULTS/"mechanism_sensitivity.csv"),pd.read_csv(RESULTS/"mechanism_seasonal.csv")])
    # The earlier process retained the old display label while fitting the same prior log-claims level.
    s.specification=s.specification.replace({"Control lagged claim growth":"Control prior log claims"})
    s.to_csv(RESULTS/"mechanism_sensitivity_complete.csv",index=False)
    groups=[]
    for outcome in ["grain_growth","claims_change"]:
        groups.append([[r.specification,int(r.n),fmt(r.estimate,3),interval(r.province_low,r.province_high,3),
                        interval(r.block_low,r.block_high,3)] for r in s.loc[s.outcome.eq(outcome)].itertuples()])
    for outcome,rows in zip(["grain","claims"],groups):
        write_table("mechanism_robust_"+outcome,["Specification",r"$n$","Estimate","Province interval","Time-block band"],
                    "lrrrr",[rows],"Drought-area sensitivity for "+("grain yield growth." if outcome=="grain" else "paid-claim growth."),
                    "tab:mechanism_robust_"+outcome,
                    r"Each row refits the stated variant and retains its observed complete sample. The "
                    r"main exposure is affected crop area as a percentage of all-crop sown area. Damaged "
                    r"area refers to at least 30\% yield loss; total-failure area uses the separate Yearbook "
                    r"source and at least 80\% loss. Log-area and differenced-area coefficients have different "
                    r"units. The agriculture interaction is per percentage point of the presample 2005--2009 "
                    r"primary-industry share, centered across provinces. No cutpoint is searched.")

    timing=pd.read_csv(RESULTS/"mechanism_timing_inference.csv")
    rows=[[r.term.replace("_",r"\_"),"Yield" if r.outcome=="grain_growth" else "Claims",int(r.n),fmt(r.estimate,3),
           interval(r.twoway_low,r.twoway_high,3),fmt(r.wild_year_p,3)] for r in timing.itertuples()]
    write_table("mechanism_timing",["Loss-area date","Outcome",r"$n$","Estimate","Two-way interval",r"Wild $p$"],
                "llrrrr",[rows],"Common-sample lead and lag checks.","tab:mechanism_timing",
                r"The same model contains both hazards' previous, current and next-year area shares, "
                r"weather and prior premiums, with province and year effects. No missing dates are filled. "
                r"A future-loss coefficient can reveal temporal confounding, but a wide interval cannot "
                r"establish the absence of anticipatory association.")

    hold=pd.read_csv(RESULTS/"mechanism_holdout.csv")
    rows=[["Yield" if r.outcome=="grain_growth" else "Claims",r.model,int(r.train_n),int(r.test_n),fmt(r.RMSE,3),fmt(r.MAE,3)] for r in hold.itertuples()]
    write_table("mechanism_holdout",["Outcome","Fixed training model","Train","Later","RMSE","MAE"],"llrrrr",[rows],
                "Retrospective conditional comparison, trained through 2017.","tab:mechanism_holdout",
                r"Later cells are the same 103 province-years in 2018--2022. Coefficients and province "
                r"normalization are fixed from 158 training cells in 2011--2017. Outcomes are relative to "
                r"their observed-year cross-province means. Those realized target means do not enter the "
                r"predictions. Damage inputs are same-year observations, so this does not evaluate an "
                r"advance disaster forecast. Error differences from weather plus premium span zero for both outcomes.")

    meta=json.loads((RESULTS/"mechanism_graph_fit.json").read_text())
    edges=pd.read_csv(RESULTS/"mechanism_graph_edges.csv")
    rows=[[int(r.lag),r.source.replace("_",r"\_"),r.target.replace("_",r"\_"),fmt(r.input_weight,3),
           f"{100*r.frequency:.1f}","Yes" if r.stable else "No"] for r in edges.loc[edges.selected].itertuples()]
    write_table("mechanism_graph",["Lag","Source","Target","Input weight","Frequency \\%","Stable"],"rllrrl",[rows],
                "Observed-loss annual DAG and unchanged edge-stability rule.","tab:mechanism_graph",
                r"The eight nodes are heat, Rain50, dryness, precipitation anomaly, two damage shares, "
                r"grain yield growth and paid-claim growth. The fit uses genuine within-province calendar "
                rf"lags, {meta['rows']} response rows, order {meta['p']}, penalty {meta['penalty']:.2f}, "
                rf"and companion radius {meta['radius']:.3f}. Selection is repeated in 199 joint five-year "
                r"block draws. Stable requires full-sample selection and frequency strictly above 0.75. "
                r"All real/financial-to-weather arrows are excluded at all lags. Same-year directions "
                r"among damage, yield and finance are learned and retain observational ambiguity.")

    official=pd.concat([pd.read_csv(RESULTS/"mechanism_official_insurance.csv"),
                        pd.read_csv(RESULTS/"mechanism_official_insurance_sensitivity.csv")])
    labels={"Recovered official agricultural insurance":"All printed records",
            "Exclude flagged source amounts and lags":"Exclude source flags",
            "Exclude Shandong and flagged Hunan amounts":"Exclude Shandong and flags"}
    rows=[]
    oi=pd.concat([pd.read_csv(RESULTS/"mechanism_official_inference.csv"),
                  pd.read_csv(RESULTS/"mechanism_official_inference_sensitivity.csv")])
    for r in official.loc[official.outcome.eq("ag_claims_change")].itertuples():
        a=oi.loc[oi.model.eq(r.specification)&oi.term.eq(r.variable)&oi.outcome.eq(r.outcome)].iloc[0]
        rows.append([labels[r.specification],"Water" if r.variable=="water_share" else "Drought",int(r.n),
                     fmt(r.estimate,3),interval(a.twoway_low,a.twoway_high,3),f"{999-r.deficient_draws}/999"])
    write_table("mechanism_official",["Reported-source sample","Damage",r"$n$","Estimate","Two-way interval","Estimable draws"],
                "llrrrr",[rows],"Directly reported agricultural insurance payment-growth check.","tab:mechanism_official",
                r"The main printed-record fit has only 33 complete province-years in five provinces. "
                r"The specification retains weather, both damage shares, prior agricultural premiums "
                r"and province/year effects. Payments cover broad agriculture, including livestock and "
                r"forestry. The source guard excludes Shandong 2016 and Hunan 2010, including later "
                r"observations that use these amounts as lags. Printed values are never changed. "
                r"Some block or deletion designs are rank-deficient; the released files record their "
                r"counts and non-estimable cases. Conditional bands from surviving draws are kept as "
                r"diagnostics, with no nominal coverage claim. Few provinces and selective recovery limit inference.")


if __name__=="__main__":
    main()
