"""Source-specific checks of directly reported provincial agricultural insurance."""
import numpy as np
import pandas as pd
import sys

from fixed_case import describe, slopes
from mechanism_case import inputs, DATA, WEATHER, LOSSES
from mechanism_inference import infer
from public_case import RESULTS


def main(sensitivity=False):
    p=pd.read_csv(DATA/"NBS_Provincial_Agricultural_Insurance_Official.csv")
    assert not p.imputed.any() and p.unit.nunique()==1
    assert (p.province_code%10000).eq(0).all()
    p["province_code"]=p.province_code//10000
    assert not p.duplicated(["province_code","year"]).any()
    assert p[["premium_wan_yuan","paid_claims_wan_yuan"]].gt(0).all().all()
    p["ag_claims"]=100*np.log(p.paid_claims_wan_yuan)
    p["ag_premium"]=100*np.log(p.premium_wan_yuan)
    lag=p[["province_code","year","ag_claims","ag_premium"]].copy()
    lag.year+=1
    lag=lag.rename(columns={k:k+"_lag" for k in ("ag_claims","ag_premium")})
    p=p.merge(lag,on=["province_code","year"],how="left",validate="one_to_one")
    p["ag_claims_change"]=p.ag_claims-p.ag_claims_lag
    p["ag_premium_change"]=p.ag_premium-p.ag_premium_lag
    p["ag_ratio_change"]=p.ag_claims_change-p.ag_premium_change
    p=p.rename(columns={"year":"period"})
    f=inputs().merge(p[["province_code","period","ag_claims","ag_premium_lag","ag_claims_change", "ag_premium_change","ag_ratio_change"]],
                     on=["province_code","period"],how="inner",validate="one_to_one")
    f=f.loc[~f.water_severity_source_conflict]
    f.to_csv(RESULTS/"mechanism_official_insurance_cells.csv",index=False)
    x=[*WEATHER,*LOSSES,"ag_premium_lag"]
    y=["ag_claims","ag_claims_change","ag_premium_change","ag_ratio_change"]
    rows=[]
    checks=[]
    cases=[("Recovered official agricultural insurance",f)]
    if sensitivity:
        # A flagged source amount must also be excluded when used as a genuine lag.
        flagged=(f.province_code.eq(37)&f.period.isin([2016,2017])) | (f.province_code.eq(43)&f.period.isin([2010,2011]))
        cases=[("Exclude flagged source amounts and lags",f.loc[~flagged]),
               ("Exclude Shandong and flagged Hunan amounts",f.loc[f.province_code.ne(37)&~flagged])]
    leave=[]
    for label,sample in cases:
        for term in LOSSES:
            rows+=describe(sample,x,x.index(term),y,label,length=3,circular=True,leave_out=not sensitivity)
            checks+=infer(sample,x,y,term,label)
        if sensitivity:
            for axis in ("province_code","period"):
                for value in sample[axis].unique():
                    sub=sample.loc[sample[axis].ne(value)].dropna(subset=[*x,*y]).assign(date_id=lambda a:a.period)
                    try:
                        beta=slopes(sub,x,y,"province_code")
                    except ArithmeticError as error:
                        if str(error)!="Rank-deficient residualized design.": raise
                        leave.append({"model":label,"axis":axis,"omitted":value,"n":len(sub),"rank_deficient":True})
                    else:
                        leave.extend({"model":label,"axis":axis,"omitted":value,"n":len(sub),"rank_deficient":False,
                                      "term":term,"outcome":outcome,"estimate":beta[x.index(term),j]}
                                     for term in LOSSES for j,outcome in enumerate(y))
    out=pd.DataFrame(rows)
    suffix="_sensitivity" if sensitivity else ""
    out.to_csv(RESULTS/f"mechanism_official_insurance{suffix}.csv",index=False)
    pd.DataFrame(checks).to_csv(RESULTS/f"mechanism_official_inference{suffix}.csv",index=False)
    if sensitivity:
        pd.DataFrame(leave).to_csv(RESULTS/"mechanism_official_sensitivity_leave_out.csv",index=False)
    for _,g in out.groupby(["specification","variable"]):
        b=g.set_index("outcome").estimate
        np.testing.assert_allclose(b.ag_ratio_change,b.ag_claims_change-b.ag_premium_change,atol=1e-9)
    print(pd.DataFrame(checks)[["term","outcome","n","N","T","estimate","twoway_low","twoway_high","wild_year_p"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    main(len(sys.argv)>1 and sys.argv[1]=="sensitivity")
