"""Test the prespecified crop-calendar and realized-hazard follow-ups."""
import numpy as np
import pandas as pd

from fixed_case import DATA, EXTRA, RESULTS, HAZARDS, annual_inputs, describe


def growing_season():
    c=pd.read_csv(DATA/"China_Province_Quarter_Climate_Hazards_2010_2023.csv")
    c["period"]=c.quarter.str[:4].astype(int)
    c=c.loc[c.quarter.str.endswith(("Q2","Q3"))]
    keys=["province_code","period"]
    s=c.groupby(keys,as_index=False).agg(EHD=("EHD","sum"),FLD=("mapped_fractional_events","sum"),
                                        DRI=("DRI","mean"),PCY=("PCY","mean"))
    s["EHD"]/=10
    s["FLD"]=np.log1p(s.FLD)
    s["PCY"]/=10
    w=pd.read_csv(EXTRA/"NOAA_CPC_Soil_Moisture_Monthly_1981_2023.csv").rename(columns={"year":"period"})
    w=w.loc[w.period.between(2010,2023)&w.calendar_month.between(4,9)]
    assert w.groupby(keys).size().eq(6).all()
    s=s.merge(w.groupby(keys,as_index=False).drought_z.mean(),on=keys,validate="one_to_one")
    grain=pd.read_csv(EXTRA/"NBS_Annual_Grain_Production_Area_Yield_2009_2023.csv").rename(columns={"year":"period"})
    base=annual_inputs()[[*keys,"growth"]].merge(grain,on=keys,validate="one_to_one")
    crop=s.merge(base,on=keys,validate="one_to_one")
    assert len(crop)==420 and crop.grain_yield_log_growth.notna().all()
    crop.to_csv(RESULTS/"iteration_crop_input.csv",index=False)
    matrices={"SPEI":crop,"CPC soil water":crop.assign(DRI=crop.drought_z)}
    rows=[]
    for dry,frame in matrices.items():
        cases=[("all",frame),("early",frame.query("period<=2017")),("late",frame.query("period>=2018"))]
        for label,subset in cases:
            rows.extend(describe(subset,HAZARDS,2,["grain_yield_log_growth","growth"],dry+" "+label))
        rows.extend(describe(frame,HAZARDS,2,["grain_yield_log_growth","growth"],dry+" circular",circular=True,
                             leave_out=False))
    return pd.DataFrame(rows)


def realized_damage():
    keys=["province_code","period"]
    a=annual_inputs()
    observed=pd.read_csv(EXTRA/"NBS_Hazard_Area_30_Provinces_2010_2023.csv").rename(columns={"year":"period"})
    b=a.merge(observed,on=keys,validate="one_to_one")
    b["reported_flood_bundle"]=np.log1p(b.flood_bundle_affected_thousand_ha)
    b["reported_drought_area"]=np.log1p(b.drought_affected_thousand_ha)
    assert len(b)==420
    b.to_csv(RESULTS/"iteration_realized_input.csv",index=False)
    rows=[]
    for label,sample in [("2011–18 disaster bundle", b.query("2011<=period<=2018")),
                         ("2019–22 disaster bundle",b.query("2019<=period<=2022"))]:
        rows.extend(describe(sample,["EHD","reported_flood_bundle","DRI","PCY"],1,
                             ["ratio","claims","premium"],label,length=2))
    rows.extend(describe(b,HAZARDS,2,["reported_drought_area"],"Reported drought area on observed cells",
                         leave_out=False))
    return pd.DataFrame(rows)


def main():
    import sys
    cases={"crop":growing_season,"realized_damage":realized_damage}
    for name in sys.argv[1:] or cases:
        f=cases[name]()
        f.to_csv(RESULTS/f"iteration_{name}_effects.csv",index=False)
        print(f[["specification","outcome","n","estimate","block_low","block_high",
                 "province_low","province_high","deficient_draws"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    main()

