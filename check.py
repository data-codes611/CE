"""Independent library and raw-record checks for the released annual mechanism."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from check_market import main as check_market
from statsmodels.formula.api import ols

from mechanism_case import DATA, WEATHER, LOSSES
from public_case import RESULTS


def main():
    crop=pd.read_csv(DATA/"NBS_Crop_Hazard_and_Sown_Area_2009_2023.csv")
    assert len(crop)==450 and not crop.duplicated(["province_code","year"]).any()
    assert crop.all_crop_sown_area_kha.gt(0).all()
    assert crop.water_severity_source_conflict.sum()==3
    for r in pd.read_csv(DATA/"NBS_Crop_Hazard_Source_Manifest.csv").itertuples():
        assert sha256((DATA/"nbs_crop_disaster"/r.file).read_bytes()).hexdigest()==r.sha256
    daily=pd.read_csv(DATA/"NOAA_CPC_Province_Daily_Rain_Exposure_2010_2023.csv",parse_dates=["date"])
    daily["year"]=daily.date.dt.year
    keys=["province_code","year"]
    assert len(daily)==153390 and not daily.duplicated(["province_code","date"]).any()
    assert daily.valid_area_share.min()>.9887
    assert (daily.rain50_area_days<=daily.rain25_area_days+1e-9).all()
    totals=daily.groupby(keys)[["rain25_area_days","rain50_area_days"]].sum()
    saved=pd.read_csv(DATA/"NOAA_CPC_Province_Annual_Rain_Exposure_2010_2023.csv").set_index(keys)
    np.testing.assert_allclose(totals,saved.loc[totals.index,totals.columns],atol=1e-6)

    f=pd.read_csv(RESULTS/"mechanism_input.csv")
    same=f.loc[~f.water_severity_source_conflict].dropna(subset=[*WEATHER,*LOSSES,"premium_lag","claims_change","grain_growth"])
    assert len(same)==261 and same.province_code.nunique()==29 and same.period.nunique()==12
    assert same.period.min()==2011 and same.period.max()==2022
    cols=[*WEATHER,*LOSSES,"premium_lag"]
    suffix=" + ".join(cols)+" + C(province_code) + C(period)"
    inf=pd.read_csv(RESULTS/"mechanism_inference.csv")
    for outcome in ["claims","premium","ratio","grain_growth","growth","claims_change","premium_change","ratio_change"]:
        fit=ols(outcome+" ~ "+suffix,data=same).fit()
        for term in LOSSES:
            a=inf.loc[inf.term.eq(term)&inf.outcome.eq(outcome)].iloc[0]
            np.testing.assert_allclose(fit.params[term],a.estimate,atol=1e-8)
    first={k:ols(k+" ~ "+" + ".join([*WEATHER,"premium_lag"])+" + C(province_code) + C(period)",data=same).fit() for k in LOSSES}
    paths=pd.read_csv(RESULTS/"mechanism_fixed_paths.csv")
    for target in ["grain_growth","claims_change"]:
        fit=ols(target+" ~ "+suffix,data=same).fit()
        for hazard in WEATHER:
            a=paths.loc[paths.circular & paths.source.eq(hazard)&paths.target.eq(target)].set_index("part").estimate
            for mediator in LOSSES:
                np.testing.assert_allclose(a[mediator],first[mediator].params[hazard]*fit.params[mediator],atol=1e-8)
            np.testing.assert_allclose(a.bypass,fit.params[hazard],atol=1e-8)
            np.testing.assert_allclose(a.total,a[LOSSES].sum()+a.bypass,atol=1e-8)

    edges=pd.read_csv(RESULTS/"mechanism_graph_edges.csv")
    meta=json.loads((RESULTS/"mechanism_graph_fit.json").read_text())
    assert meta["bootstrap_draws"]==199 and meta["strict_stability_threshold"]==.75
    assert np.array_equal(edges.stable,edges.selected & edges.frequency.gt(.75))
    assert meta["stable"]==edges.stable.sum() and meta["radius"]<1
    assert meta["years"]==12 and meta["first_year"]==2011 and meta["last_year"]==2022
    assert not edges.loc[edges.selected & edges.target.isin(WEATHER)&~edges.source.isin(WEATHER)].shape[0]
    pred=pd.read_csv(RESULTS/"mechanism_holdout_predictions.csv")
    for r in pd.read_csv(RESULTS/"mechanism_holdout.csv").itertuples():
        a=pred.loc[pred.outcome.eq(r.outcome)&pred.model.eq(r.model)]
        assert len(a)==r.test_n==103 and a.year.between(2018,2022).all()
        np.testing.assert_allclose(np.sqrt(np.mean((a.actual-a.predicted)**2)),r.RMSE,atol=1e-10)
    official=pd.read_csv(DATA/"NBS_Provincial_Agricultural_Insurance_Official.csv")
    assert len(official)==58 and len(official.loc[official.year.between(2010,2023)])==53
    assert not official.imputed.any()
    ag=pd.read_csv(RESULTS/"mechanism_official_insurance_cells.csv")
    ac=[*WEATHER,*LOSSES,"ag_premium_lag"]
    yy=["ag_claims","ag_claims_change","ag_premium_change","ag_ratio_change"]
    ag=ag.dropna(subset=[*ac,*yy])
    assert len(ag)==33 and ag.province_code.nunique()==5
    target=pd.read_csv(RESULTS/"mechanism_official_insurance.csv")
    for outcome in yy:
        fit=ols(outcome+" ~ "+" + ".join(ac)+" + C(province_code) + C(period)",data=ag).fit()
        for term in LOSSES:
            a=target.loc[target.outcome.eq(outcome)&target.variable.eq(term)].iloc[0]
            np.testing.assert_allclose(fit.params[term],a.estimate,atol=1e-7)
    inference=pd.read_csv(RESULTS/"mechanism_inference_multiplicity.csv")
    assert len(inference)==18
    np.testing.assert_allclose(multipletests(inference.wild_year_p,method="holm")[1],inference.holm_all_18,atol=1e-12)
    check_market()
    print("Verified source hashes, rainfall aggregation, independent fixed-effects slopes, joint path identities, strict graph cutoff, holdout errors.")


if __name__=="__main__":
    main()
