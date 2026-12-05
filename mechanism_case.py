"""Evaluate the recorded weather, crop damage, production and insurance mechanism."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t

from fixed_case import HAZARDS, annual_inputs, describe, slopes, within
from public_case import RESULTS
from panel import blocks

HERE=Path(__file__).resolve().parent
DATA=HERE/"mechanism_data"
WEATHER=["EHD","RAIN","DRI","PCY"]
LOSSES=["water_share","drought_share"]


def inputs():
    a=annual_inputs()
    raw=pd.read_csv(DATA/"NBS_Crop_Hazard_and_Sown_Area_2009_2023.csv").rename(columns={"year":"period"})
    rain=pd.read_csv(DATA/"NOAA_CPC_Province_Annual_Rain_Exposure_2010_2023.csv").rename(columns={"year":"period"})
    grain=pd.read_csv(HERE/"iteration_data"/"NBS_Annual_Grain_Production_Area_Yield_2009_2023.csv").rename(columns={"year":"period"})
    soil=pd.read_csv(HERE/"iteration_data"/"CPC_Soil_Moisture_Drought_Annual_2010_2023.csv").rename(columns={"year":"period"})
    keys=["province_code","period"]
    f=a.merge(raw,on=keys,validate="one_to_one").merge(rain,on=keys,validate="one_to_one")
    f=f.merge(grain,on=keys,validate="one_to_one").merge(soil[keys+["dryness"]],on=keys,validate="one_to_one")
    assert len(f)==420 and not f.duplicated(keys).any()
    f=f.sort_values(keys).reset_index(drop=True)
    f["RAIN"]=f.rain50_area_days
    for hazard in ("water","drought","total"):
        f[f"{hazard}_share"]=100*f[f"affected_{hazard}_kha"]/f.all_crop_sown_area_kha
        f[f"{hazard}_damaged_share"]=100*f[f"damaged_{hazard}_kha"]/f.all_crop_sown_area_kha
        f[f"{hazard}_logarea"]=np.log1p(f[f"affected_{hazard}_kha"])
    base=f[["province_code","period","claims","premium","ratio","water_share","drought_share"]]
    for lag in (-1,1):
        q=base.copy()
        q["period"]+=lag
        columns={c:f"{c}_{'lag' if lag==1 else 'lead'}" for c in base.columns if c not in keys}
        f=f.merge(q.rename(columns=columns),on=keys,how="left",validate="one_to_one")
    f["claims_change"]=f.claims-f.claims_lag
    f["premium_change"]=f.premium-f.premium_lag
    f["ratio_change"]=f.ratio-f.ratio_lag
    f["same_premium_scale"]=f.claims-f.premium_lag
    f["grain_growth"]=f.grain_yield_log_growth
    f.to_csv(RESULTS/"mechanism_input.csv",index=False)
    return f


def run_family(f,xnames,targets,labels,coefficient,group):
    result=[]
    for label,mask in labels:
        block=f.loc[mask].copy()
        z=describe(block,xnames,coefficient,targets,label,length=3,circular=True)
        result.extend(z)
    pd.DataFrame(result).to_csv(RESULTS/f"mechanism_{group}.csv",index=False)
    cols=["specification","outcome","n","estimate","province_low","province_high","block_low","block_high"]
    print(pd.DataFrame(result)[cols].round(4).to_string(index=False),flush=True)


def weather(f):
    full=f.period.between(2010,2023)
    drought_cases=[("Full annual SPEI",full),("Early annual SPEI",f.period.le(2017)),
                   ("Late annual SPEI",f.period.ge(2018))]
    run_family(f,WEATHER,["drought_share","drought_logarea","grain_growth","growth","claims","premium"],
               drought_cases,2,"drought")
    water_cases=[("Full rainfall50",full),("Early rainfall50",f.period.le(2017)),
                 ("Late rainfall50",f.period.ge(2018))]
    run_family(f,WEATHER,["water_share","water_logarea","grain_growth","growth","claims","premium"],
               water_cases,1,"rain")
    for tag,column,index,targets in [
        ("soil","dryness",2,["drought_share","drought_logarea","grain_growth","growth","claims"]),
        ("rain25","rain25_area_days",1,["water_share","water_logarea","grain_growth","growth","claims"]),
    ]:
        alternative=f.assign(**{WEATHER[index]:f[column]})
        run_family(alternative,WEATHER,targets,[(f"Full {tag}",full)],index,tag)


def financial(f):
    valid=~f.water_severity_source_conflict
    same=f.loc[valid].dropna(subset=[*WEATHER,*LOSSES,"claims_lag","premium_lag","grain_growth"])
    spec=[("All source-consistent",same.period.between(2010,2023)),
          ("Early source-consistent",same.period.le(2017)),
          ("Late source-consistent",same.period.ge(2018))]
    for hazard,coefficient in [("water",4),("drought",5)]:
        run_family(same,[*WEATHER,*LOSSES,"premium_lag"],
                   ["claims","premium","ratio","grain_growth","growth"],spec,coefficient,"loss_"+hazard)
        run_family(same,[*WEATHER,*LOSSES,"premium_lag"],
                   ["claims_change","premium_change","ratio_change"],[("Annual account change",same.period.between(2010,2023))],
                   coefficient,"loss_change_"+hazard)
    tempor=same.dropna(subset=["water_share_lag","water_share_lead","drought_share_lag","drought_share_lead"])
    x=[*WEATHER,*LOSSES,"water_share_lag","water_share_lead",
       "drought_share_lag","drought_share_lead","premium_lag"]
    rows=[]
    for name in ("water_share_lag","water_share","water_share_lead",
                 "drought_share_lag","drought_share","drought_share_lead"):
        rows.extend(describe(tempor,x,x.index(name),["claims"],name,length=3,circular=True))
    pd.DataFrame(rows).to_csv(RESULTS/"mechanism_loss_timing.csv",index=False)
    print(pd.DataFrame(rows)[["specification","n","estimate","province_low","province_high","block_low","block_high"]].round(4).to_string(index=False),flush=True)


def main():
    f=inputs()
    {"weather":weather,"financial":financial}[sys.argv[1]](f)


if __name__=="__main__":
    main()

