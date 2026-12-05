"""Comparators, temporal controls and sector interaction for the observed-loss mechanism."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from fixed_case import describe
from mechanism_case import inputs, WEATHER, LOSSES, DATA, HERE
from mechanism_inference import infer
from panel import blocks
from public_case import RESULTS


def personal_inputs(f):
    path=DATA/"NBS_Insurance_Raw_Regional_Annual_Tables_2010_2023.csv"
    assert path.is_file(),"Packaged original insurance table missing"
    raw=pd.read_csv(path)
    raw.region=raw.region.str.lstrip("#").str.strip()
    names=pd.read_csv(HERE/"iteration_data"/"NBS_Whole_Province_Property_Insurance_Annual_2010_2023.csv")
    extra=[]
    qa=[]
    city={"深圳":"广东","宁波":"浙江","厦门":"福建","青岛":"山东","大连":"辽宁"}
    fields=["personal_original_premium_100m_cny","personal_paid_claims_100m_cny"]
    for year,table in raw.groupby("year"):
        annual=table.set_index("region")[fields].copy()
        scheme=table.city_scope_reconciliation.unique()
        assert len(scheme)==1
        if scheme[0]=="disjoint_cities_added_to_parent":
            for child,parent in city.items():
                annual.loc[parent]+=annual.loc[child]
        else:
            assert scheme[0]=="cities_already_in_parent"
        a=names.loc[names.year.eq(year),["province_code","region"]].copy()
        # Headquarters are nationally reported but cannot be allocated to a province.
        other=[n for n in annual.index if n not in [*city,*a.region,"全国"]]
        residual=annual.loc["全国"]-annual.loc[a.region].sum()-annual.loc[other].sum()
        assert residual.abs().max()<.2,(year,residual)
        qa.append({"year":year,"city_scope":scheme[0],**residual.to_dict()})
        a=a.join(annual,on="region")
        a["period"]=year
        extra.append(a.drop(columns="region"))
    records=pd.concat(extra).sort_values(["province_code","period"])
    pd.DataFrame(qa).to_csv(DATA/"NBS_Personal_Insurance_City_Scope_QA.csv",index=False)
    assert records.duplicated(["province_code","period"]).sum()==0 and len(records)==434
    records["personal_claims"]=100*np.log(records[fields[1]])
    records["personal_premium"]=100*np.log(records[fields[0]])
    lag=records[["province_code","period","personal_claims","personal_premium"]].assign(period=records.period+1)
    lag=lag.rename(columns={k:k+"_lag" for k in ("personal_claims","personal_premium")})
    records=records.merge(lag,on=["province_code","period"],how="left",validate="one_to_one")
    records["personal_change"]=records.personal_claims-records.personal_claims_lag
    records.to_csv(DATA/"NBS_Personal_Insurance_Whole_Province_2010_2023.csv",index=False)
    f=f.merge(records,on=["province_code","period"],validate="one_to_one")
    f["sector_change_gap"]=f.claims_change-f.personal_change
    return f


def comparators():
    f=personal_inputs(inputs())
    x=[*WEATHER,*LOSSES,"premium_lag","personal_premium_lag"]
    y=["claims_change","personal_change","sector_change_gap"]
    same=f.loc[~f.water_severity_source_conflict].dropna(subset=[*x,*y])
    rows=[]
    extra=[]
    for tag,g in [("Common reported-loss sample",same),
                  ("Early common sample",same.loc[same.period.le(2017)]),
                  ("Late common sample",same.loc[same.period.ge(2018)])]:
        for name in LOSSES:
            rows+=describe(g,x,x.index(name),y,tag,length=3,circular=True)
            extra+=infer(g,x,y,name,tag)
    pd.DataFrame(rows).to_csv(RESULTS/"mechanism_insurance_comparator.csv",index=False)
    pd.DataFrame(extra).to_csv(RESULTS/"mechanism_comparator_inference.csv",index=False)
    for _,g in pd.DataFrame(rows).groupby(["specification","variable"]):
        vals=g.set_index("outcome").estimate
        np.testing.assert_allclose(vals.sector_change_gap,vals.claims_change-vals.personal_change,atol=1e-10)
    print(pd.DataFrame(extra)[["model","term","outcome","n","estimate","twoway_low","twoway_high","wild_year_p"]].round(4).to_string(index=False),flush=True)


def sensitivity():
    f=inputs()
    base=f.loc[~f.water_severity_source_conflict].dropna(subset=[*WEATHER,*LOSSES,"claims_lag","premium_lag","grain_growth"])
    cols=[*WEATHER,*LOSSES,"premium_lag"]
    targets=["claims_change","grain_growth"]
    cases=[
        ("Baseline",base,cols),
        ("Control prior log claims",base.assign(prior_claims=base.claims_lag),[*cols,"prior_claims"]),
        ("25mm rain control",base.assign(RAIN=base.rain25_area_days),cols),
        ("CPC soil-water control",base.assign(DRI=base.dryness),cols),
        ("Damaged over30pct area",base.assign(
            water_share=base.water_damaged_share,drought_share=base.drought_damaged_share),cols),
        ("Log affected area",base.assign(
            water_share=base.water_logarea,drought_share=base.drought_logarea),cols),
        ("Remove 2013 vintage",base.loc[base.period.ne(2013)],cols),
        ("First differences controls",base.assign(
            water_share=base.water_share-base.water_share_lag,
            drought_share=base.drought_share-base.drought_share_lag),cols),
    ]
    rows=[]
    checks=[]
    for tag,g,x in cases:
        rows+=describe(g,x,x.index("drought_share"),targets,tag,length=3,circular=True)
        checks+=infer(g,x,targets,"drought_share",tag)
    # A single interaction fixed by the original presample agricultural-intensity definition.
    src=pd.read_csv(HERE/"public_data"/"NBS_Annual_Province_Primary_Value_Added_2005_2023.csv")
    s=src.loc[src.year.between(2005,2009)].copy()
    s["share"]=s.nominal_primary_value_added_100m_cny/s.nominal_gdp_100m_cny
    share=s.groupby("province_code").share.mean()
    common=base.copy()
    common["agri_exposure"]=(common.province_code.map(share)-share.mean())*100
    common["drought_x_agri"]=common.drought_share*common.agri_exposure
    cols2=[*cols,"drought_x_agri"]
    rows+=describe(common,cols2,cols2.index("drought_x_agri"),targets,
                   "Presample agriculture interaction",length=3,circular=True)
    checks+=infer(common,cols2,targets,"drought_x_agri","Presample agriculture interaction")
    pd.DataFrame(rows).to_csv(RESULTS/"mechanism_sensitivity.csv",index=False)
    pd.DataFrame(checks).to_csv(RESULTS/"mechanism_sensitivity_inference.csv",index=False)
    print(pd.DataFrame(checks)[["model","term","outcome","n","estimate","twoway_low","twoway_high","wild_year_p"]].round(4).to_string(index=False),flush=True)


def seasonal():
    f=inputs()
    keys=["province_code","period"]
    season=pd.read_csv(RESULTS/"iteration_crop_input.csv")
    rain=pd.read_csv(DATA/"NOAA_CPC_Province_Daily_Rain_Exposure_2010_2023.csv",parse_dates=["date"])
    rain["period"]=rain.date.dt.year
    rain=rain.loc[rain.date.dt.month.between(4,9)].groupby(keys).rain50_area_days.sum()
    season=season[[*keys,"EHD","DRI","PCY","drought_z"]].join(rain.rename("season_rain50"),on=keys)
    g=f.drop(columns=WEATHER[:1]+WEATHER[2:]).merge(season,on=keys,validate="one_to_one")
    g["RAIN"]=g.season_rain50
    original=pd.read_csv(HERE/"iteration_data"/"NBS_Hazard_Area_30_Provinces_2010_2023.csv").rename(columns={"year":"period"})
    failed=f.merge(original[[*keys,"drought_total_failure_thousand_ha"]],on=keys,validate="one_to_one")
    failed["drought_share"]=100*failed.drought_total_failure_thousand_ha/failed.all_crop_sown_area_kha
    rows=[]
    checks=[]
    for tag,a in [("April September weather",g),("April September soil water",g.assign(DRI=g.drought_z)),
                  ("Yearbook total failure drought area",failed)]:
        a=a.loc[~a.water_severity_source_conflict]
        x=[*WEATHER,*LOSSES,"premium_lag"]
        rows+=describe(a,x,x.index("drought_share"),["grain_growth","claims_change"],tag,length=3,circular=True)
        checks+=infer(a,x,["grain_growth","claims_change"],"drought_share",tag)
    rows+=describe(f,x,x.index("drought_share"),["grain_growth","claims_change"],"Retain all source conflicts",length=3,circular=True)
    checks+=infer(f,x,["grain_growth","claims_change"],"drought_share","Retain all source conflicts")
    pd.DataFrame(rows).to_csv(RESULTS/"mechanism_seasonal.csv",index=False)
    pd.DataFrame(checks).to_csv(RESULTS/"mechanism_seasonal_inference.csv",index=False)


def holdout():
    f=inputs()
    fields=[*WEATHER,*LOSSES,"premium_lag","grain_growth","claims_change"]
    f=f.loc[~f.water_severity_source_conflict].dropna(subset=fields)
    raw=f[fields]
    relative=raw-raw.groupby(f.period).transform("mean")
    training=f.period.le(2017)
    normal=relative[training].groupby(f.loc[training,"province_code"]).mean()
    norm=normal.reindex(f.province_code).set_axis(f.index)
    x=f[["province_code","period"]].join(relative-norm)
    assert x[fields].notna().all().all()
    early=x.loc[training]
    late=x.loc[~training].copy()
    results=[]
    coefs=[]
    predictions=[]
    for outcome in ["grain_growth","claims_change"]:
        loss={}
        for model,cols in [("Province training mean",[]),("Weather and prior premium",[*WEATHER,"premium_lag"]),
                           ("Weather premium and observed losses",[*WEATHER,"premium_lag",*LOSSES])]:
            if cols:
                design=np.column_stack([np.ones(len(early)),early[cols]])
                b,_,rank,_=np.linalg.lstsq(design,early[outcome],rcond=None)
                assert rank==len(cols)+1
                yhat=np.column_stack([np.ones(len(late)),late[cols]])@b
                coefs.extend({"outcome":outcome,"model":model,"term":k,"estimate":v} for k,v in zip(["constant",*cols],b))
            else:
                yhat=np.zeros(len(late))
            error=late[outcome].to_numpy()-yhat
            loss[model]=pd.Series(error**2,index=late.index).groupby(late.period).sum().to_numpy()
            results.append({"outcome":outcome,"model":model,"train_n":len(early),"test_n":len(late),
                            "RMSE":np.sqrt(np.mean(error**2)),"MAE":np.mean(abs(error))})
            predictions.extend({"province_code":p,"year":t,"outcome":outcome,"model":model,"actual":a,"predicted":b}
                               for p,t,a,b in zip(late.province_code,late.period,late[outcome],yhat))
        rng=np.random.default_rng(20261128)
        counts=late.groupby("period").size().to_numpy()
        ix=np.array([blocks(len(counts),3,rng)[0] for _ in range(999)])
        new="Weather premium and observed losses"
        old="Weather and prior premium"
        diff=np.sqrt(loss[new][ix].sum(1)/counts[ix].sum(1))-np.sqrt(loss[old][ix].sum(1)/counts[ix].sum(1))
        results[-1].update({"RMSE_difference_low":np.quantile(diff,.025),"RMSE_difference_high":np.quantile(diff,.975)})
    pd.DataFrame(results).to_csv(RESULTS/"mechanism_holdout.csv",index=False)
    pd.DataFrame(coefs).to_csv(RESULTS/"mechanism_holdout_coefficients.csv",index=False)
    pd.DataFrame(predictions).to_csv(RESULTS/"mechanism_holdout_predictions.csv",index=False)
    print(pd.DataFrame(results).round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    {"comparator":comparators,"sensitivity":sensitivity,"seasonal":seasonal,"holdout":holdout}[sys.argv[1]]()

