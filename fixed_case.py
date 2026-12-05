"""Fixed-specification annual and matched-bond checks set out in analysis_plan.md."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import t

from panel import blocks
from public_case import DATA, RESULTS

EXTRA = Path(__file__).resolve().parent / "iteration_data"
HAZARDS = ["EHD", "FLD", "DRI", "PCY"]
SEED = 20261128
B = 999


def within(values, groups):
    """Residualize on observed cells using alternating group projections."""
    x = np.array(values, dtype=float, copy=True)
    ids = [pd.factorize(g, sort=False)[0] for g in groups]
    sizes = [np.bincount(g) for g in ids]
    if not np.isfinite(x).all():
        raise ValueError("Missing or nonfinite regression input.")
    for _ in range(1000):
        largest = 0.
        for group, n in zip(ids, sizes):
            means = np.column_stack(
                [np.bincount(group, weights=x[:,j]) for j in range(x.shape[1])]
            ) / n[:,None]
            x -= means[group]
            largest = max(largest, np.max(np.abs(means)))
        if largest < 1e-10:
            return x, ids, sizes
    raise ArithmeticError("Fixed-effects projection failed its convergence check.")


def slopes(frame, exposure, outcomes, unit, clustered=False):
    """One common design for all outcomes so component slopes add up."""
    pred = len(exposure)
    raw = frame[[*exposure,*outcomes]].to_numpy()
    v, ids, sizes = within(raw,[frame[unit],frame["date_id"]])
    x,y = v[:,:pred],v[:,pred:]
    b,_,rank,_ = np.linalg.lstsq(x,y,rcond=1e-10)
    if rank != pred:
        raise ArithmeticError("Rank-deficient residualized design.")
    if not clustered:
        return b
    n1,n2 = map(len,sizes)
    adj = coo_matrix((np.ones(len(frame)),(ids[0],n1+ids[1])),shape=(n1+n2,n1+n2))
    dof = len(frame) - n1 - n2 + connected_components(adj,directed=False)[0] - pred
    province = pd.factorize(frame.province_code)[0]
    ng = np.unique(province).size
    sand = np.empty_like(b)
    xx = np.linalg.inv(x.T@x)
    for j in range(len(outcomes)):
        scores = x*(y[:,j]-x@b[:,j])[:,None]
        score_g = np.column_stack([np.bincount(province,weights=scores[:,k]) for k in range(pred)])
        covariance = xx @ (score_g.T@score_g) @ xx
        sand[:,j] = np.sqrt(np.maximum(np.diag(covariance),0)*ng/(ng-1)*(len(frame)-1)/dof)
    return b, sand, ng, dof


def describe(frame, exposure, coef, outcomes, label, unit="province_code", length=3,
             leave_out=True, circular=False):
    frame = frame.dropna(subset=[*exposure,*outcomes]).sort_values("period")
    frame = frame.assign(date_id=frame.period)
    xname = exposure[coef]
    b,se,ng,dof = slopes(frame,exposure,outcomes,unit,clustered=True)
    period = np.arange(frame.period.min(),frame.period.max()+1)
    pieces = {m:g for m,g in frame.groupby("period",sort=False)}
    rng = np.random.default_rng(SEED)
    samples = []
    deficient = 0
    for _ in range(B):
        if circular:
            starts=rng.integers(len(period),size=(len(period)+length-1)//length)
            idx=((starts[:,None]+np.arange(length))%len(period)).ravel()[:len(period)]
        else:
            idx,_ = blocks(len(period),length,rng)
        parts = [pieces[m].assign(date_id=j) for j,m in enumerate(period[idx]) if m in pieces]
        try:
            samples.append(slopes(pd.concat(parts,ignore_index=True),exposure,outcomes,unit)[coef])
        except ArithmeticError as error:
            if str(error)!="Rank-deficient residualized design.":
                raise
            deficient += 1
    if len(samples) < 2:
        raise ArithmeticError("Fewer than two estimable block draws.")
    lo,hi = np.quantile(samples,[.025,.975],axis=0)
    score=np.array(samples)
    sign=np.mean(np.sign(score)==np.sign(b[coef]),axis=0)
    dropped = {}
    if leave_out:
        for axis in ("period","province_code"):
            reps = []
            for k,g in frame.groupby(axis):
                sub = frame.loc[frame[axis]!=k]
                reps.append(slopes(sub,exposure,outcomes,unit)[coef])
            dropped[axis] = np.array(reps)
    rows = []
    for j,outcome in enumerate(outcomes):
        crit = t.ppf(.975,ng-1)
        row = {"specification":label,"variable":xname,"outcome":outcome,"n":len(frame),
               "n_provinces":ng,"n_periods":frame.period.nunique(),"residual_df":dof,
               "estimate":b[coef,j],"province_se":se[coef,j],
               "province_low":b[coef,j]-crit*se[coef,j],"province_high":b[coef,j]+crit*se[coef,j],
               "block_low":lo[j],"block_high":hi[j],"block_length":length,
               "bootstrap_draws":B,"deficient_draws":deficient,"sign_fraction":sign[j],
               "circular_blocks":circular}
        for axis,reps in dropped.items():
            row[f"omit_{axis}_min"]=reps[:,j].min()
            row[f"omit_{axis}_max"]=reps[:,j].max()
        rows.append(row)
    return rows


def annual_inputs():
    w=pd.read_csv(DATA/"China_Province_Quarter_Climate_Hazards_2010_2023.csv")
    w["period"]=w.quarter.str[:4].astype(int)
    assert w.groupby(["province_code","period"]).size().eq(4).all()
    measures={"EHD":("EHD","sum"),"DRI":("DRI","mean"),"PCY":("PCY","mean")}
    flood={"mapped_fractional_events","mapped_event_count"}
    if flood <= set(w.columns):
        measures.update(fraction=("mapped_fractional_events","sum"),count=("mapped_event_count","sum"))
    annual=w.groupby(["province_code","period"],as_index=False).agg(**measures)
    annual["EHD"]/=10
    annual["PCY"]/=10
    if flood <= set(w.columns):
        annual["FLD"]=np.log1p(annual.fraction)
        annual["FLD_full"]=np.log1p(annual["count"])
    a=pd.read_csv(DATA/"NBS_Annual_Province_Primary_Value_Added_2005_2023.csv").rename(columns={"year":"period"})
    a["growth"]=a.real_primary_value_added_index_previous_year_100-100
    i=pd.read_csv(EXTRA/"NBS_Whole_Province_Property_Insurance_Annual_2010_2023.csv").rename(columns={"year":"period"})
    assert i.region_scope.eq("whole_province").all()
    i["claims"]=100*np.log(i.property_paid_claims_100m_cny)
    i["premium"]=100*np.log(i.property_original_premium_100m_cny)
    i["ratio"]=i.claims-i.premium
    keys=["province_code","period"]
    counts={"growth":a,"insurance":i}
    sample=annual
    for g,table in counts.items():
        sample=sample.merge(table,on=keys,validate="one_to_one")
        assert len(sample)==420,g
    return sample


def annual():
    frame=annual_inputs()
    if "FLD" not in frame:
        raise FileNotFoundError("This event-count analysis requires separately obtained EM-DAT fields; see README.md.")
    cases=[("All years",frame),("Early",frame.query("period<=2017")),("Late",frame.query("period>=2018"))]
    results=[]
    for label,sample in cases:
        results.extend(describe(sample,HAZARDS,2,["growth"],label))
        results.extend(describe(sample,HAZARDS,1,["ratio","claims","premium"],label))
    results.extend(describe(frame.query("period!=2013"),HAZARDS,1,["ratio"],"Omit 2013 reporting vintage"))
    results.extend(describe(frame.assign(FLD=frame.FLD_full),HAZARDS,1,["ratio"],"Equal full flood counts"))
    alt=EXTRA/"CPC_Soil_Moisture_Drought_Annual_2010_2023.csv"
    if alt.exists():
        soil=pd.read_csv(alt,usecols=["province_code","year","dryness"]).rename(columns={"year":"period"})
        for label,sample in cases:
            sample=sample.merge(soil,on=["province_code","period"],validate="one_to_one")
            assert len(sample)==len(dict(cases)[label])
            results.extend(describe(sample.assign(DRI=sample.dryness),HAZARDS,2,["growth"],label+" CPC soil water"))
    result=pd.DataFrame(results)
    for _,g in result.query("outcome in ['ratio','claims','premium']").groupby("specification"):
        q=g.set_index("outcome").estimate
        if len(q)==3:
            np.testing.assert_allclose(q.ratio,q.claims-q.premium,atol=1e-10)
    frame.to_csv(RESULTS/"iteration_annual_input.csv",index=False)
    result.to_csv(RESULTS/"iteration_annual_effects.csv",index=False)
    bank=pd.read_csv(RESULTS/"public_npl_sample.csv").rename(columns={"year":"period"})
    bank["PCY"]/=10
    tbl=pd.DataFrame(describe(bank,HAZARDS,2,["delta_NPL"],"CBRC commercial bank 2011–2017"))
    tbl.to_csv(RESULTS/"iteration_npl_early.csv",index=False)
    print(result[["specification","outcome","n","estimate","block_low","block_high",
                  "omit_period_min","omit_period_max"]].round(3).to_string(index=False),flush=True)
    print(tbl.round(4).to_string(index=False),flush=True)


def monthly_weather():
    ledger=pd.read_csv(DATA/"EMDAT_Province_Flood_Event_Ledger.csv")
    index=pd.read_csv(EXTRA/"EMDAT_Event_Start_Months.csv")
    index["period"]=((index["Start Year"]-1970)*12+index["Start Month"]-1)
    mapped=ledger.merge(index,left_on="disaster_id",right_on="DisNo.",validate="many_to_one")
    assert len(mapped)==len(ledger)
    unmapped=pd.read_csv(DATA/"EMDAT_Unmapped_Flood_Events.csv")
    ambiguous=set(index.loc[index["DisNo."].isin(unmapped.disaster_id),"period"])
    hot=pd.read_csv(EXTRA/"NOAA_CPC_Province_Daily_EHD_Components_2010_2023.csv",parse_dates=["date"])
    hot["period"]=hot.date.dt.to_period("M").astype("int64")
    assert hot.area_share_tmax_ge_35.notna().all()
    hm=hot.groupby(["province_code","province","period"],as_index=False).area_share_tmax_ge_35.sum()
    hm["EHD"]=hm.area_share_tmax_ge_35/10
    fractions=mapped.groupby(["province","period"],as_index=False).fractional_weight.sum()
    merged=hm.merge(fractions,on=["province","period"],how="left",validate="one_to_one")
    merged["FLD"]=np.log1p(merged.fractional_weight.fillna(0))
    return merged[["province_code","period","FLD","EHD"]],ambiguous


def matched_changes(bonds):
    keys=["province_code","bond","period"]
    assert not bonds.duplicated(keys).any()
    a=bonds.assign(period=bonds.period+1).rename(columns={"spread":"pre"})
    z=bonds.assign(period=bonds.period-1).rename(columns={"spread":"post"})
    lag=bonds.assign(period=bonds.period+3).rename(columns={"spread":"pre3"})
    pairs=(a.merge(z[[*keys,"post"]],on=keys,validate="one_to_one")
           .merge(lag[[*keys,"pre3"]],on=keys,how="left",validate="one_to_one"))
    pairs["spread_change"]=pairs.post-pairs.pre
    pairs["prechange"]=pairs.pre-pairs.pre3
    return pairs


def monthly_panel(pairs):
    a=pairs.assign(weighted=pairs.spread_change*pairs.amount,
                   post_for_placebo=pairs.spread_change.where(pairs.prechange.notna()))
    ys=a.groupby(["province_code","period"],as_index=False).agg(
        spread_change=("spread_change","mean"),prechange=("prechange","mean"),
        post_for_placebo=("post_for_placebo","mean"),
        n_matched_bonds=("bond","size"),n_placebo_bonds=("prechange","count"),
        weighted=("weighted","sum"),amount=("amount","sum"))
    ys["amount_weighted"]=ys.weighted/ys.amount
    ys["season"]=ys.province_code*12+ys.period%12
    return ys


def monthly():
    w,bad=monthly_weather()
    m=pd.read_csv(DATA/"LGFV_Active_Secondary_Bond_Month_Matched_CGB_2017_2023.csv",parse_dates=["date"])
    m=m.loc[m.ytm_pct.gt(0)&m.reported_orig_issue_amount_million_cny.gt(0)].copy()
    m=(m.assign(period=m.date.dt.to_period("M").astype("int64"))
       .rename(columns={"bond_code":"bond","ytm_cgb_spread_bps":"spread",
                        "reported_orig_issue_amount_million_cny":"amount"}))
    g=pd.read_csv(EXTRA/"LGFV_Secondary_CGB_Spread_Bond_Day_2018.csv",parse_dates=["date"])
    g=g.loc[g.ytm_pct.gt(0)&g.issue_amount_100m_cny.gt(0)].copy()
    g["period"]=g.date.dt.to_period("M").astype("int64")
    g=(g.rename(columns={"bond_market_code":"bond","spread_cgb_bps":"spread",
                         "issue_amount_100m_cny":"amount"})
       .groupby(["province_code","bond","period"],as_index=False)
       .agg(spread=("spread","mean"),amount=("amount","first")))
    start,end=pd.Period("2018-01").ordinal,pd.Period("2023-12").ordinal
    split=pd.Period("2021-01").ordinal
    results=[]
    samples={}
    for label,b in [("Author monthly",m),("2018 trade-day archive",g)]:
        pairs=matched_changes(b[["province_code","bond","period","spread","amount"]])
        panel=monthly_panel(pairs).merge(w,on=["province_code","period"],validate="one_to_one")
        panel=panel.loc[~panel.period.isin(bad)&panel.period.between(start+1,end-1)].copy()
        samples[label]=panel
        panel.to_csv(RESULTS/f"iteration_market_{'month' if label=='Author monthly' else 'day'}_cells.csv",index=False)
        if label == "Author monthly":
            rows=[(label,panel,["spread_change","amount_weighted"],6),
                  ("2018–20",panel.loc[panel.period<split-1],["spread_change"],6),
                  ("2021–23",panel.loc[panel.period>split],["spread_change"],6),
                  ("Lead placebo",panel.loc[panel.prechange.notna()],["prechange","post_for_placebo"],6)]
            for case,sample,targets,length in rows:
                print(case,"rows",len(sample),flush=True)
                results.extend(describe(sample,["FLD","EHD"],0,targets,case,unit="season",
                                        length=length,leave_out=False))
    keys=["province_code","period"]
    m0,m1=samples.values()
    overlap=m0.merge(m1,on=keys,suffixes=("_month","_day"),validate="one_to_one")
    overlap.to_csv(RESULTS/"iteration_market_2018_overlap.csv",index=False)
    assert len(overlap)>0 and len(pd.PeriodIndex.from_ordinals(overlap.period,freq="M").year.unique())==1
    for tag,extra in [("month","2018 overlap, monthly archive"),("day","2018 overlap, trade-day archive")]:
        observed = overlap.rename(columns={"FLD_month":"FLD","EHD_month":"EHD",
                                           f"spread_change_{tag}":"spread_change"})
        results.extend(describe(observed,["FLD","EHD"],0,["spread_change"],extra,
                                length=3,leave_out=False))
    pd.DataFrame(results).to_csv(RESULTS/"iteration_market_effects.csv",index=False)
    for label,f in samples.items():
        print(label,len(f),"province-month cells;", f.n_matched_bonds.sum(),"matched bond windows",flush=True)
    print("2018 shared cells",len(overlap),
          "spread change correlation",overlap.spread_change_month.corr(overlap.spread_change_day),flush=True)
    print(pd.DataFrame(results).round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    import sys
    tasks={"annual":annual,"monthly":monthly}
    tasks[sys.argv[1]]()

