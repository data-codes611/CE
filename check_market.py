"""Small independent checks on the released sample, regression and forecast outputs."""
import json

import numpy as np
import pandas as pd
from statsmodels.formula.api import ols

from expanded_graph import prepare_observed
from fixed_case import EXTRA
from public_case import KEY, NODES, RESULTS, checked_array


def main():
    a=pd.read_csv(RESULTS/"public_lgfv_sample.csv")
    p=checked_array(a,KEY,[node for node in NODES if node!="FLD"])
    p[0,7]=np.nan
    s=np.repeat(np.arange(4),5)
    y,lags,_=prepare_observed(p,2,s)
    ok=np.isfinite(p).all(axis=-1)
    good=ok[:,2:]&ok[:,1:-1]&ok[:,:-2]&(s[2:]==s[:-2])
    assert len(y)==sum(good.ravel()) and all(x.shape==y.shape for x in lags)
    q=pd.read_csv(RESULTS/"iteration_quarter_cells.csv")
    meta=json.loads((RESULTS/"iteration_graph_fit_quarter.json").read_text(encoding="utf-8"))
    assert len(q)==meta["available_cells"]==527 and meta["rows"]==439
    for tag,frequency in [("quarter",189),("quarter_equal",194),("quarter_3months",175)]:
        graph=pd.read_csv(RESULTS/f"iteration_graph_edges_{tag}.csv")
        row=graph.query("source=='SPR' and target=='SPR' and lag==1").iloc[0]
        assert row.selected and row.stable and round(row.frequency*199)==frequency
        assert not graph.query("target=='SPR' and source in ['EHD','FLD','DRI','PCY'] and selected").shape[0]

    losses=pd.read_csv(RESULTS/"iteration_realized_input.csv")
    damage=pd.read_csv(RESULTS/"iteration_realized_damage_effects.csv")
    for first,last,label in [(2011,2018,"2011–18"),(2019,2022,"2019–22")]:
        b=losses.query("@first<=period<=@last").dropna(subset=["reported_flood_bundle"])
        effects=damage.loc[damage.specification.str.startswith(label)].set_index("outcome")
        assert effects.n.eq(len(b)).all()
        for k in ("ratio","claims","premium"):
            reg=ols(f"{k} ~ EHD + reported_flood_bundle + DRI + PCY + C(province_code) + C(period)",data=b).fit()
            np.testing.assert_allclose(reg.params["reported_flood_bundle"],effects.loc[k,"estimate"],atol=1e-8)
        np.testing.assert_allclose(effects.loc["ratio","estimate"],
                                   effects.loc["claims","estimate"]-effects.loc["premium","estimate"],atol=1e-8)
        assert effects.loc["claims",["omit_period_min","omit_province_code_min"]].gt(0).all()

    preds=pd.read_csv(RESULTS/"iteration_prediction_predictions.csv")
    rmse=pd.read_csv(RESULTS/"iteration_prediction_errors.csv")
    for k,row in rmse.iterrows():
        period=preds.loc[preds["sample"].eq(row["sample"])]
        assert len(period)==row.holdout
        error=period[row.model]-period.target
        np.testing.assert_allclose(np.sqrt(np.mean(error**2)),row.RMSE,atol=1e-10)
    yearly=pd.read_csv(EXTRA/"NPL_2018_2023_Adjacent_Year_End_Pairs.csv")
    assert len(yearly.query("pair_class=='A_primary_commercial'"))==3
    assert len(yearly.query("pair_class=='B_primary_broad_banking'"))==23
    assert (yearly.year-yearly.previous_year).eq(1).all()
    np.testing.assert_allclose(yearly.delta_NPL,yearly.npl_rate_percent-yearly.npl_rate_previous_percent)
    print("Verified actual lag pairing, forecast errors, stable directions and both insurance decompositions.")


if __name__=="__main__":
    main()

