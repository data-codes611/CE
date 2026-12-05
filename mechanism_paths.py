"""Jointly refit fixed candidate routes and the unchanged observed-loss DAG objective."""
import json
import sys

import numpy as np
import pandas as pd

from expanded_graph import prepare_observed
from fixed_case import slopes, describe
from mechanism_case import inputs, WEATHER, LOSSES
from mechanism_inference import infer
from panel import allocate, blocks, fit_design, to_input_units, STABLE_FREQUENCY
from public_case import RESULTS

NODES=[*WEATHER,*LOSSES,"grain_growth","claims_change"]


def common():
    f=inputs()
    return f.loc[~f.water_severity_source_conflict].dropna(
        subset=[*NODES,"premium_lag"]).assign(date_id=lambda g:g.period)


def fixed_weights(f):
    first=slopes(f,[*WEATHER,"premium_lag"],LOSSES,"province_code")
    second=slopes(f,[*WEATHER,*LOSSES,"premium_lag"],NODES[6:],"province_code")
    w=np.zeros((2,8,8))
    w[0,4:6,:4]=first[:4].T
    w[0,6:8,:6]=second[:6].T
    parts=allocate(w,0,mediators=(4,5))[:,6:8,:4]
    reduced=slopes(f,[*WEATHER,"premium_lag"],NODES[6:],"province_code")
    np.testing.assert_allclose(parts[-1],reduced[:4].T,atol=1e-9)
    np.testing.assert_allclose(parts[:2],w[0,6:8,4:6].T[:,:,None]*first[:4].T[:,None,:],atol=1e-9)
    return parts


def paths():
    f=common()
    base=fixed_weights(f)
    years=np.arange(f.period.min(),f.period.max()+1)
    pieces={k:g for k,g in f.groupby("period")}
    rows=[]
    for circular in (True,False):
        rng=np.random.default_rng(20261128)
        draws=[]
        for _ in range(999):
            if circular:
                starts=rng.integers(len(years),size=(len(years)+2)//3)
                ix=((starts[:,None]+np.arange(3))%len(years)).ravel()[:len(years)]
            else:
                ix,_=blocks(len(years),3,rng)
            sample=pd.concat([pieces[y].assign(date_id=j) for j,y in enumerate(years[ix]) if y in pieces])
            draws.append(fixed_weights(sample))
        draws=np.array(draws)
        low,high=np.quantile(draws,[.025,.975],axis=0)
        for k,part in enumerate([*LOSSES,"bypass","total"]):
            for j,target in enumerate(NODES[6:]):
                for h,hazard in enumerate(WEATHER):
                    rows.append({"source":hazard,"target":target,"part":part,"n":len(f),
                                 "estimate":base[k,j,h],"low":low[k,j,h],"high":high[k,j,h],
                                 "sign_fraction":np.mean(np.sign(draws[:,k,j,h])==np.sign(base[k,j,h])),
                                 "circular":circular,"block_years":3,"draws":999})
    result=pd.DataFrame(rows)
    result.to_csv(RESULTS/"mechanism_fixed_paths.csv",index=False)
    print(result.loc[result.circular & result.source.isin(["DRI","RAIN"])].round(4).to_string(index=False),flush=True)


def graph():
    f=common()
    years=np.arange(f.period.min(),f.period.max()+1)
    index=pd.MultiIndex.from_product([sorted(f.province_code.unique()),years],names=["province_code","period"])
    panel=f.set_index(["province_code","period"])[NODES].reindex(index).to_numpy().reshape(-1,len(years),8)
    # Empty boundary dates must not enter the calendar-block sampling population.
    padded=np.pad(panel,((0,0),(1,1),(0,0)),constant_values=np.nan)
    y,lags,_=prepare_observed(panel,2)
    old_y,old_lags,_=prepare_observed(padded,2)
    np.testing.assert_allclose(y,old_y,atol=1e-12)
    np.testing.assert_allclose(lags,old_lags,atol=1e-12)

    def choose(data,seams=None):
        y,lags,scale=prepare_observed(data,2,seams)
        m=fit_design(y,lags,restricted=True,finance_nodes=(4,5,6,7),restrict_all_lags=True)
        m["scale"]=scale
        return m

    base=choose(panel)
    rng=np.random.default_rng(20261128)
    models=[]
    for i in range(199):
        ix,seams=blocks(len(years),5,rng)
        models.append(choose(panel[:,ix],seams))
        if (i+1)%25==0:
            print("Observed-loss DAG draw",i+1,flush=True)
    frequency=np.mean([m["support"] for m in models],axis=0)
    weights=to_input_units(base["weights"],base["scale"])
    rows=[]
    for lag,target,source in np.argwhere(base["support"] | (frequency>0)):
        selected=bool(base["support"][lag,target,source])
        freq=frequency[lag,target,source]
        rows.append({"lag":lag,"source":NODES[source],"target":NODES[target],
                     "selected":selected,"standardized_weight":base["weights"][lag,target,source],
                     "input_weight":weights[lag,target,source],"frequency":freq,
                     "stable":bool(selected and freq>STABLE_FREQUENCY)})
    pd.DataFrame(rows).to_csv(RESULTS/"mechanism_graph_edges.csv",index=False)
    pd.DataFrame(base["grid"]).to_csv(RESULTS/"mechanism_graph_tuning.csv",index=False)
    totals=[]
    for tag,w in [("selected",weights),("stable",np.where(frequency>STABLE_FREQUENCY,weights,0.))]:
        for h in (0,1,2):
            a=allocate(w,h,mediators=(4,5,6))[:,7,:4]
            for j,hazard in enumerate(WEATHER):
                totals.append({"support":tag,"H":h,"hazard":hazard,
                               **dict(zip([*LOSSES,"grain_growth","bypass","total"],a[:,j]))})
    pd.DataFrame(totals).to_csv(RESULTS/"mechanism_graph_paths.csv",index=False)
    meta={k:base[k] for k in ("p","penalty","rows","radius","cycle_edges_pruned","solver_warnings")}
    meta.update({"cells":len(f),"provinces":panel.shape[0],"years":len(years),"first_year":int(years[0]),
                 "last_year":int(years[-1]),"bootstrap_draws":199,
                 "strict_stability_threshold":STABLE_FREQUENCY,"selected":int(base["support"].sum()),
                 "stable":int((base["support"] & (frequency>STABLE_FREQUENCY)).sum()),
                 "bootstrap_rows_min":min(m["rows"] for m in models),
                 "bootstrap_rows_max":max(m["rows"] for m in models)})
    (RESULTS/"mechanism_graph_fit.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(meta,flush=True)
    print(pd.DataFrame(rows).query("selected").round(4).to_string(index=False),flush=True)


def timing():
    f=common().dropna(subset=[x+s for x in LOSSES for s in ("_lag","_lead")])
    x=[*WEATHER,*LOSSES,"water_share_lag","water_share_lead", "drought_share_lag","drought_share_lead","premium_lag"]
    rows=[]
    checks=[]
    for name in [x+s for x in LOSSES for s in ("_lag","","_lead")]:
        rows+=describe(f,x,x.index(name),["claims_change","grain_growth"],name,length=3,circular=True)
        checks+=infer(f,x,["claims_change","grain_growth"],name,"Common-sample lead/lag comparison")
    pd.DataFrame(rows).to_csv(RESULTS/"mechanism_change_timing.csv",index=False)
    pd.DataFrame(checks).to_csv(RESULTS/"mechanism_timing_inference.csv",index=False)
    print(pd.DataFrame(checks)[["term","outcome","n","estimate","twoway_low","twoway_high","wild_year_p"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    {"paths":paths,"graph":graph,"timing":timing}[sys.argv[1]]()
