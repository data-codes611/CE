"""Keep real calendar lags when incomplete financial panels enter the common DAG objective."""
import json
import sys

import numpy as np
import pandas as pd

from fixed_case import annual_inputs, within
from panel import (STABLE_FREQUENCY, allocate, blocks, fit, fit_design,
                   lag_design, preprocess, to_input_units)
from public_case import DATA, RESULTS, KEY, NODES, checked_array, quarterly_covariates


def prepare_observed(panel, maxlag, segments=None):
    """Two-way effects on observed cells, followed by listwise calendar lag pairing."""
    observed = np.isfinite(panel).all(axis=-1)
    region,date = np.nonzero(observed)
    residual,_,_ = within(panel[observed],[region,date])
    scale = residual.std(axis=0)
    if np.any(scale<1e-10):
        raise ValueError("A node has no variation on observed residual cells.")
    clean = np.full_like(panel,np.nan)
    clean[observed] = residual/scale
    y,lags = lag_design(clean,maxlag,2,segments)
    valid = np.isfinite(np.column_stack([y,*lags])).all(axis=1)
    return y[valid],[l[valid] for l in lags],scale


def quarter_fit(panel, segments=None, restricted=False):
    y,lags,scale = prepare_observed(panel,2,segments)
    model = fit_design(y,lags,restricted=restricted,finance_nodes=(5,),restrict_all_lags=True)
    model["scale"] = scale
    return model


def assemble(frame,quarters,columns):
    index = pd.MultiIndex.from_product([sorted(frame.province_code.unique()),quarters],names=KEY)
    panel = frame.set_index(KEY)[columns].reindex(index).to_numpy().reshape(-1,len(quarters),len(columns))
    assert not np.any(np.isfinite(panel).sum(axis=-1)%len(columns))
    assert np.isfinite(panel).all(axis=2).sum()==len(frame)
    return panel


def save_graph(label, data, fit_model, nodes, horizons, block_length, bootstrap=True):
    base=fit_model(data)
    w=to_input_units(base["weights"],base["scale"])
    graphs=[]
    nfit=None
    if bootstrap:
        rng=np.random.default_rng(20261128)
        for i in range(199):
            idx,seam=blocks(data.shape[1],block_length,rng)
            graphs.append(fit_model(data[:,idx],segments=seam))
        frequency=np.array([g["support"] for g in graphs]).mean(axis=0)
        nfit=len(graphs)
    else:
        frequency=np.full_like(w,np.nan)
    rows=[]
    for lag,dest,source in np.argwhere(base["support"] | (frequency>0)):
        rows.append({"sample":label,"lag":lag,"source":nodes[source],"target":nodes[dest],
                     "standardized_weight":base["weights"][lag,dest,source],
                     "input_weight":w[lag,dest,source],"selected":bool(base["support"][lag,dest,source]),
                     "frequency":frequency[lag,dest,source],
                     "stable":bool(base["support"][lag,dest,source] and frequency[lag,dest,source]>STABLE_FREQUENCY)})
    path=[]
    for case,weights in [("selected",w),("stable",np.where(frequency>STABLE_FREQUENCY,w,0.))]:
        if not bootstrap and case=="stable":
            continue
        for h in horizons:
            a=allocate(weights,h,mediators=(4,))[:,5,:4]
            for j,node in enumerate(nodes[:4]):
                path.append({"sample":label,"support":case,"H":h,"hazard":node,
                             "AGR":a[0,j],"bypass":a[1,j],"total":a[2,j]})
    pd.DataFrame(rows).to_csv(RESULTS/f"iteration_graph_edges_{label}.csv",index=False)
    pd.DataFrame(path).to_csv(RESULTS/f"iteration_graph_paths_{label}.csv",index=False)
    meta={key:base[key] for key in ("p","penalty","radius","rows","cycle_edges_pruned","solver_warnings")}
    meta.update({"available_cells":int(np.isfinite(data).all(axis=-1).sum()),
                 "N":len(data),"T":data.shape[1],"block_length":block_length,
                 "draws":nfit,"retained":int(base["support"].sum()),
                 "stable":int((base["support"]&(frequency>STABLE_FREQUENCY)).sum()),
                 "rows_in_draw_min":min((g["rows"] for g in graphs),default=None),
                 "rows_in_draw_max":max((g["rows"] for g in graphs),default=None)})
    (RESULTS/f"iteration_graph_fit_{label}.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(label,meta,flush=True)
    print(pd.DataFrame(rows).query("selected").to_string(index=False),flush=True)


def run_quarterly(only=None):
    c=pd.read_csv(DATA/"China_Province_Quarter_Climate_Hazards_2010_2023.csv")
    w=pd.read_csv(DATA/"LGFV_Monthly_YTM_Spread_Active_Trade_Province_Quarter.csv")
    quarters=pd.period_range("2018Q1","2023Q4",freq="Q").astype(str)
    m=quarterly_covariates(c)[[*KEY,*NODES[:-1]]].merge(w,on=KEY,validate="one_to_one")
    m=m.loc[m.quarter.isin(quarters)].rename(columns={"issue_amount_weighted_bond_mean_ytm_spread_bps":"SPR"})
    if only is None or only=="quarter":
        m.to_csv(RESULTS/"iteration_quarter_cells.csv",index=False)
    v4=pd.read_csv(RESULTS/"public_lgfv_sample.csv")
    x=checked_array(v4,KEY,list(NODES))
    std,_,_,_=preprocess(x,stage=2)
    vy,vl=lag_design(std,2,2)
    qy,ql,_=prepare_observed(x,2)
    np.testing.assert_allclose(vy,qy,atol=2e-13)
    np.testing.assert_allclose(vl,ql,atol=2e-13)
    main=assemble(m,quarters,list(NODES))
    cases=[
       ("quarter",main,False),
       ("quarter_3months",assemble(m.loc[m.n_covered_months.eq(3)],quarters,list(NODES)),False),
       ("quarter_equal",assemble(m.assign(SPR=m.mean_bond_month_ytm_spread_bps),quarters,list(NODES)),False),
       ("quarter_restricted",main,True),
    ]
    for label,x,restricted in cases:
        if only is not None and label != only:
            continue

        def choose(x,segments=None):
            return quarter_fit(x,segments,restricted)
        save_graph(label,x,choose,NODES,(0,4,8),8,bootstrap=(label!="quarter_restricted"))


def run_annual():
    a=annual_inputs().rename(columns={"growth":"AGR","ratio":"INS"})
    nodes=(*NODES[:5],"INS")
    x=checked_array(a,["province_code","period"],list(nodes))
    assert x.shape==(30,14,6)
    def fit_years(x,segments=None):
        return fit(x,stage=2,restricted=True,finance_nodes=(4,5),
                   restrict_all_lags=True,segments=segments)
    save_graph("annual",x,fit_years,nodes,(0,1,2),5)


if __name__=="__main__":
    if sys.argv[1]=="quarter":
        run_quarterly(sys.argv[2] if len(sys.argv)>2 else None)
    else:
        assert sys.argv[1]=="annual"
        run_annual()

