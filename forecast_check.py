"""Retrospective holdout comparison for relation-to-market LGFV spread predictions."""
import numpy as np
import pandas as pd

from panel import blocks
from public_case import RESULTS

HAZARDS=["EHD","FLD","DRI","PCY"]


def forecast(frame,value,label):
    frame=frame.copy()
    frame["period"]=pd.PeriodIndex(frame.quarter,freq="Q").astype("int64")
    pivot=pd.Period("2020Q4",freq="Q").ordinal
    original=frame[[value,*HAZARDS]]
    def demean(data):
        return data-data.groupby(frame.period).transform("mean")
    rel=demean(original)
    is_training=frame.period.le(pivot)
    norms=rel[is_training].groupby(frame.loc[is_training,"province_code"]).mean()
    means=norms.reindex(frame.province_code).set_axis(frame.index)
    deviations=rel-means
    x=frame[["province_code","period"]].join(deviations)
    x=x.rename(columns={value:"target"})
    first=x[["province_code","period","target",*HAZARDS]].assign(period=x.period+1)
    first=first.rename(columns={c:f"{c}_l1" for c in ["target",*HAZARDS]})
    second=x[["province_code","period","target"]].assign(period=x.period+2).rename(columns={"target":"target_l2"})
    keys=["province_code","period"]
    x=x.merge(first,on=keys,validate="one_to_one").merge(second,on=keys,validate="one_to_one").dropna()
    train=x.loc[x.period.le(pivot)]
    late=x.loc[x.period.gt(pivot)].copy()
    assert len(train)>30 and late.period.nunique()==12 and len(late)>100
    predictions={"Historical province mean":np.zeros(len(late)),
                 "Lag persistence":late.target_l1.to_numpy()}
    coefficients=[]
    for name,fields in [
        ("AR(1)",["target_l1"]),
        ("AR(2)",["target_l1","target_l2"]),
        ("AR(2) + weather",["target_l1","target_l2",*[f"{n}_l1" for n in HAZARDS]]),
    ]:
        m=np.column_stack([np.ones(len(train)),train[fields]])
        b,_,rank,_=np.linalg.lstsq(m,train.target.to_numpy(),rcond=None)
        assert rank==m.shape[1]
        predictions[name]=np.column_stack([np.ones(len(late)),late[fields]])@b
        coefficients += [{"sample":label,"model":name,"term":term,"coefficient":x}
                         for term,x in zip(["constant",*fields],b)]
    periods=sorted(late.period.unique())
    rng=np.random.default_rng(20261128)
    date_draws=np.array([blocks(len(periods),4,rng)[0] for _ in range(999)])
    cell_counts=late.groupby("period").size().to_numpy()
    results=[]
    loss={}
    for model,yhat in predictions.items():
        errors=late.target.to_numpy()-yhat
        late[model]=yhat
        sq=errors**2
        loss[model]=pd.Series(sq,index=late.index).groupby(late.period).sum().to_numpy()
        results.append({"sample":label,"model":model,"training":len(train),"holdout":len(late),
                        "T_test":len(periods),"n_provinces":late.province_code.nunique(),
                        "RMSE":np.sqrt(sq.mean()),"MAE":np.abs(errors).mean()})
    contrast=[]
    for new,old in [("AR(1)","Lag persistence"),("AR(2)","AR(1)"),
                    ("AR(2) + weather","AR(2)")]:
        num=cell_counts[date_draws].sum(axis=1)
        d=np.sqrt(loss[new][date_draws].sum(axis=1)/num)-np.sqrt(loss[old][date_draws].sum(axis=1)/num)
        contrast.append({"sample":label,"comparison":f"{new} minus {old}",
                         "low":np.quantile(d,.025),"high":np.quantile(d,.975)})
    late["sample"]=label
    return results,contrast,coefficients,late


def main():
    a=pd.read_csv(RESULTS/"iteration_quarter_cells.csv")
    outputs=[]
    alt="mean_bond_month_ytm_spread_bps"
    for label,sample,value in [
        ("Issue amount weights",a,"SPR"),("Equal bond-month weights",a,alt),
        ("All three months",a.loc[a.n_covered_months.eq(3)],"SPR"),
    ]:
        outputs.append(forecast(sample,value,label))
    for index,name in enumerate(("errors","contrasts","coefficients","predictions")):
        combined=pd.concat([pd.DataFrame(x[index]) for x in outputs],ignore_index=True)
        combined.to_csv(RESULTS/f"iteration_prediction_{name}.csv",index=False)
        if index<2:
            print(combined.round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    main()

