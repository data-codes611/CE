"""Rebuild the two empirical checks using public observations at their native frequencies."""
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.stattools import adfuller

from audit import enumerate_paths
from panel import (STABLE_FREQUENCY, allocate, cd_diagnostic, fit,
                   lag_design, resamples, response, shares, to_input_units, variance_equivalent)

HERE = Path(__file__).resolve().parent
DATA, RESULTS = HERE / "public_data", HERE / "results"
KEY = ["province_code", "quarter"]
NODES = ("EHD", "FLD", "DRI", "PCY", "AGR", "SPR")
WEATHER = list(NODES[:4])
HEADERS = ("AGR", "bypass", "total")
HORIZONS = (0, 4, 8)
BOOTSTRAP_DRAWS, BLOCK_LENGTH, SEED = 199, 8, 20261128


def save(name, frame):
    pd.DataFrame(frame).to_csv(RESULTS / f"public_{name}.csv", index=False)


def checked_array(frame, keys, values):
    wide = frame.set_index(keys).sort_index()
    shape = [wide.index.get_level_values(key).nunique() for key in keys]
    assert not wide.index.has_duplicates and len(wide) == np.prod(shape)
    arr = wide[values].to_numpy().reshape(*shape, len(values))
    assert np.isfinite(arr).all()
    return arr


def annual_regressions(frame):
    columns = [*WEATHER, "AGR", "delta_NPL"]
    a = checked_array(frame, ["province_code", "year"], columns)
    a -= a.mean(1, keepdims=True)
    a -= a.mean(0, keepdims=True)
    matrix = a.reshape(-1, len(columns))
    weather, agr, npl = matrix[:, :4], matrix[:, 4], matrix[:, 5]
    slopes, _, ranks, _ = np.linalg.lstsq(weather, np.column_stack((agr, npl)), rcond=None)
    finance, _, rankf, _ = np.linalg.lstsq(matrix[:, :5], npl, rcond=None)
    assert ranks == 4 and rankf == 5
    np.testing.assert_allclose(slopes[:, 1], finance[:4] + finance[4] * slopes[:, 0])
    return [
        {"hazard": hazard, "weather_to_agr": slopes[j, 0], "agr_to_npl": finance[4],
         "weather_to_npl": finance[j], "path_product": slopes[j, 0] * finance[4],
         "reduced_coefficient": slopes[j, 1]}
        for j, hazard in ((0, "EHD"), (2, "DRI"))
    ]


def annual_case(climate):
    nbs = pd.read_csv(DATA / "NBS_Annual_Province_Primary_Value_Added_2005_2023.csv")
    pre = nbs.query("2005 <= year <= 2009").copy()
    pre["share"] = pre.nominal_primary_value_added_100m_cny / pre.nominal_gdp_100m_cny
    group = pre.groupby("province_code", as_index=False).share.mean()
    group["group"] = np.where(group.share > group.share.median(), "higher share", "lower share")
    assert group.groupby("group").size().to_dict() == {"higher share": 15, "lower share": 15}
    names = climate[["province_code", "province"]].drop_duplicates()
    save("npl_groups", group.merge(names, on="province_code", validate="one_to_one"))

    npl = pd.read_csv(DATA / "CBRC_NPL_Year_End_Benchmarks_2010_2017.csv")
    assert len(npl) == 240 and npl.quarter.str.endswith("Q4").all()
    npl["year"] = npl.quarter.str[:4].astype(int)
    npl = npl.sort_values(["province_code", "year"])
    assert npl.groupby("province_code").year.diff().dropna().eq(1).all()
    npl["delta_NPL"] = npl.groupby("province_code").npl_ratio_percent.diff()
    weather = (climate.assign(year=climate.quarter.str[:4].astype(int))
               .groupby(["province_code", "year"], as_index=False)
               .agg({"EHD": "sum", "mapped_fractional_events": "sum", "DRI": "mean", "PCY": "mean"}))
    weather["EHD"] /= 10
    weather["FLD"] = np.log1p(weather.mapped_fractional_events)
    sample = (npl.query("2011 <= year <= 2017")
              .merge(nbs, on=["province_code", "year"], validate="one_to_one")
              .merge(weather, on=["province_code", "year"], validate="one_to_one")
              .merge(group, on="province_code", validate="many_to_one"))
    sample["AGR"] = sample.real_primary_value_added_index_previous_year_100 - 100
    assert len(sample) == 210 and sample.delta_NPL.notna().all()
    save("npl_sample", sample)
    estimates = []
    for year in [0, *sorted(sample.year.unique())]:
        subset = sample.loc[sample.year.ne(year)]
        for label, frame in [("pooled", subset), *subset.groupby("group")]:
            estimates.extend({"dropped_year": year, "fit": label, "n": len(frame), **row}
                             for row in annual_regressions(frame))
    save("npl_regressions", estimates)
    return sample


def quarterly_covariates(climate):
    agr = pd.read_csv(
        DATA / "NBS_Quarterly_Province_Agriculture_PPI_and_Gross_Output_Proxy_2010_2023.csv"
    ).sort_values(KEY)
    volume = agr.farm_products_gross_output_proxy_2010_same_quarter_100
    nominal = agr.agriculture_forestry_livestock_fisheries_gross_output_standalone_from_ytd
    prices = agr.farm_products_producer_price_yoy_index
    assert len(agr) == 1680 and volume.gt(0).all() and nominal.gt(0).all() and prices.gt(0).all()
    logvol = np.log(volume)
    agr["AGR"] = 100 * (np.log(nominal).groupby(agr.province_code).diff(4) - np.log(prices / 100))
    round_bound = -100 * np.log1p(-0.5e-6 / volume)
    comparison = 100 * logvol.groupby(agr.province_code).diff(4)
    error_bound = round_bound + round_bound.groupby(agr.province_code).shift(4)
    assert ((agr.AGR - comparison).abs() <= error_bound + 1e-10)[agr.AGR.notna()].all()
    season = agr.quarter.str[-1]
    agr["seasonal_logvol"] = 100 * (logvol - logvol.groupby([agr.province_code, season]).transform("mean"))
    agr["AGR_HP"] = agr.groupby("province_code").seasonal_logvol.transform(
        lambda values: hpfilter(values.to_numpy(), lamb=1600)[0]
    )
    for _, part in agr.groupby("province_code"):
        detrend = part.seasonal_logvol.to_numpy()
        time = np.arange(len(part))
        design = np.column_stack((np.ones(len(part)), time))
        agr.loc[part.index, "AGR_Linear"] = detrend - design @ np.linalg.lstsq(design, detrend, rcond=None)[0]
        design = np.column_stack((np.ones(len(part) - 11),
                                  *[detrend[3-lag:len(part)-8-lag] for lag in range(4)]))
        observed = detrend[11:]
        agr.loc[part.index[11:], "AGR_Hamilton"] = observed - design @ np.linalg.lstsq(
            design, observed, rcond=None
        )[0]

    alt = pd.read_csv(DATA / "CHM_Province_Quarter_EHD_2010_2023.csv")
    cells = (climate.merge(agr[[*KEY, "AGR", "AGR_HP", "AGR_Linear", "AGR_Hamilton"]],
                           on=KEY, validate="one_to_one")
             .merge(alt[[*KEY, "ehd35_area_weighted_days"]], on=KEY, validate="one_to_one")
             .rename(columns={"ehd35_area_weighted_days": "EHD_CHM"}))
    cells["FLD_Full"] = np.log1p(cells.mapped_event_count)
    cells["PCY_Absolute"] = cells.PCY.abs()
    return cells


def quarterly_sample(climate, spreads):
    cells = quarterly_covariates(climate)
    eligible = spreads.loc[spreads.n_covered_months.eq(3)].copy()
    assert eligible.all_3_calendar_months_covered.all()
    for year in range(2018, 2022):
        quarters = [f"{y}Q{q}" for y in range(year, 2024) for q in range(1, 5)]
        recent = eligible.loc[eligible.quarter.isin(quarters)]
        count = recent.groupby("province_code").quarter.nunique()
        complete = count.loc[count.eq(len(quarters))].index
        if len(complete) >= 10:
            break
    assert len(complete) >= 10
    sample = (recent.loc[recent.province_code.isin(complete)]
              .merge(cells, on=KEY, validate="one_to_one")
              .rename(columns={"issue_amount_weighted_bond_mean_ytm_spread_bps": "SPR",
                               "mean_bond_month_ytm_spread_bps": "SPR_Equal"})
              .sort_values(KEY))
    assert sample.quarter.unique().tolist() == quarters
    assert len(sample) == len(quarters) * len(complete) and sample.n_bond_codes.gt(0).all()
    assert sample.china_events_without_province_in_quarter.eq(0).all()
    save("lgfv_sample", sample)
    return sample


def innovations(model, max_lag):
    panel = model["processed"]
    y, lags = lag_design(panel, max_lag, 3)
    w = model["weights"]
    u = y @ (np.eye(len(NODES)) - w[0]).T
    for lag, lagged in enumerate(lags, start=1):
        u -= lagged @ w[lag].T
    return u.reshape(panel.shape[0], panel.shape[1] - max_lag, len(NODES))


def diagnostics(sample, x, model):
    u = innovations(model, 2)
    rows, adf_rows = [], []
    for j, node in enumerate(NODES):
        cd_raw, pval = cd_diagnostic(x[:, :, j])
        cd_fe, _ = cd_diagnostic(model["before"][:, :, j])
        cd_factor, _ = cd_diagnostic(model["processed"][:, :, j])
        e = u[:, :, j]
        acf1 = float(np.corrcoef(e[:, 1:].ravel(), e[:, :-1].ravel())[0, 1])
        rows.append({"node": node, "CD_raw": cd_raw, "CD_raw_nominal_p": pval,
                     "CD_FE": cd_fe, "CD_factor": cd_factor, "rank": model["ranks"][j],
                     "innovation_acf1": acf1})
        for i, province in enumerate(sorted(sample.province_code.unique())):
            series = x[i, :, j]
            if np.ptp(series) <= 1e-12:
                continue
            stat, p, lag, nobs, cv = adfuller(series, maxlag=1, regression="c", autolag=None)
            adf_rows.append({"node": node, "province_code": province, "ADF": stat,
                             "nominal_p": p, "lag": lag, "nobs": nobs,
                             "cv01": cv["1%"], "cv05": cv["5%"], "cv10": cv["10%"]})
    save("lgfv_diagnostics", rows)
    save("lgfv_adf", adf_rows)


def attribution(w, h):
    return allocate(w, h, mediators=(4,))[:, 5, :4]


def market_case(sample):
    x = checked_array(sample, KEY, list(NODES))
    settings = {"finance_nodes": (5,)}
    model = fit(x, **settings)
    print(f"LGFV main fit with shape {x.shape}, lag {model['p']}, "
          f"penalty {model['penalty']}, radius {model['radius']:.3f}", flush=True)
    w = model["weights"]

    boot = list(resamples(x, BOOTSTRAP_DRAWS, BLOCK_LENGTH, np.random.default_rng(SEED), **settings))
    frequency = np.mean([m["support"] for m in boot], axis=0)
    boot_weights = [to_input_units(m["weights"], m["scale"]) for m in boot]
    bands = np.quantile([[attribution(weights, h) for h in HORIZONS] for weights in boot_weights],
                        [.05, .95], axis=0)
    stable = np.where(frequency > STABLE_FREQUENCY, w, 0.)
    edge_rows = []
    for lag, target, source in np.argwhere(model["support"] | (frequency > 0)):
        edge_rows.append({"lag": lag, "source": NODES[source], "target": NODES[target],
                          "weight": w[lag, target, source], "frequency": frequency[lag, target, source],
                          "selected": bool(model["support"][lag, target, source])})
    save("lgfv_edges", edge_rows)
    share_rows, path_rows = [], []
    for case, weights in [("selected", w), ("stable", stable)]:
        weights = to_input_units(weights, model["scale"])
        for h_idx, h in enumerate(HORIZONS):
            parts = attribution(weights, h)
            fraction = shares(parts)
            for j, node in enumerate(WEATHER):
                for m, label in enumerate(HEADERS):
                    share_rows.append({"fit": case, "hazard": node, "H": h, "component": label,
                                       "signed": parts[m, j],
                                       "share": fraction[m, j] if m < len(fraction) else np.nan,
                                       "low": bands[0, h_idx, m, j] if case == "selected" else np.nan,
                                       "high": bands[1, h_idx, m, j] if case == "selected" else np.nan})
                direct = np.zeros(2)
                for path, amount in enumerate_paths(weights, j, 5, h):
                    member = any(node_index == 4 for _, node_index in path[1:-1])
                    direct[0 if member else 1] += amount
                    if h == 8:
                        path_rows.append({"fit": case, "hazard": node, "endpoint": path[-1][0],
                                          "path": " > ".join(f"{NODES[k]}({t})" for t, k in path),
                                          "through_AGR": member, "product": amount})
                np.testing.assert_allclose(parts[:2, j], direct, atol=1e-10)
                if np.isfinite(fraction[:, j]).any():
                    np.testing.assert_allclose(fraction[:, j].sum(), 1.)
    save("lgfv_shapley", share_rows)
    save("lgfv_paths", pd.DataFrame(path_rows, columns=["fit", "hazard", "endpoint",
                                                       "path", "through_AGR", "product"]))
    diagnostics(sample, x, model)
    save("lgfv_tuning", model["grid"])

    variance = (innovations(model, 2).reshape(-1, len(NODES))**2).mean(axis=0)
    equivalent, orient = variance_equivalent(w, variance)
    compelled = int(np.logical_and.reduce(equivalent).sum())
    reversible = int(np.count_nonzero(w[0]) - compelled)
    for candidate in orient:
        np.testing.assert_allclose(response(candidate, 8) @ (np.eye(len(NODES)) - candidate[0]),
                                   response(w, 8) @ (np.eye(len(NODES)) - w[0]), atol=1e-10)
    orientation = [
        {"orientation": idx + 1, "no_finance_to_weather": not graph[:4, 5].any(),
         "hazard": hazard, "H": h, "AGR": parts[0, j],
         "bypass": parts[1, j], "total": parts[2, j]}
        for idx, (graph, weights) in enumerate(zip(equivalent, orient))
        for h in HORIZONS for parts in [attribution(to_input_units(weights, model["scale"]), h)]
        for j, hazard in enumerate(WEATHER)
    ]
    save("lgfv_orientation", orientation)

    alternatives = [("Baseline", model)]
    for desc, original, alternative in [
        ("Equal bond-month weights", "SPR", "SPR_Equal"),
        ("CHM heat days", "EHD", "EHD_CHM"),
        ("Full event count", "FLD", "FLD_Full"),
        ("Absolute precipitation anomaly", "PCY", "PCY_Absolute"),
        ("HP agricultural gap proxy", "AGR", "AGR_HP"),
        ("Linear agricultural gap proxy", "AGR", "AGR_Linear"),
        ("Hamilton agricultural gap proxy", "AGR", "AGR_Hamilton"),
    ]:
        data = sample.assign(**{original: sample[alternative]})
        alternatives.append((desc, fit(checked_array(data, KEY, list(NODES)), **settings)))
    for label, kwargs in [("No factor adjustment", {"stage": 2}),
                          ("No finance-to-weather", {"restricted": True}),
                          ("No finance-to-weather at any lag", {"restricted": True, "restrict_all_lags": True}),
                          ("Maximum lag three", {"max_lag": 3}),
                          ("Higher support cutoff", {"threshold": .03})]:
        alternatives.append((label, fit(x, **settings, **kwargs)))
    season = sample.quarter.str[-1]
    unseasoned = sample.copy()
    unseasoned[list(NODES)] -= sample.groupby([sample.province_code, season])[list(NODES)].transform("mean")
    alternatives.append(("Province-by-season effects", fit(
        checked_array(unseasoned, KEY, list(NODES)), **settings
    )))
    sensitivity = []
    for label, run in alternatives:
        if label == "No finance-to-weather":
            assert not run["support"][0, :4, 5].any()
        if label == "No finance-to-weather at any lag":
            assert not run["support"][:, :4, 5].any()
        parts = attribution(to_input_units(run["weights"], run["scale"]), 8)
        sensitivity.append({
            "case": label, "lag": run["p"], "penalty": run["penalty"],
            "edges": int(run["support"].sum()), "radius": run["radius"],
            **dict(zip(WEATHER, parts[2])),
            "FLD_AGR": parts[0, 1],
        })
    save("lgfv_sensitivity", sensitivity)
    info = {key: model[key] for key in ("p", "penalty", "rows", "k", "bic", "radius",
                                       "acyclicity_before_threshold", "cycle_edges_pruned",
                                       "solver_warnings", "ranks")}
    info.update({
        "N": x.shape[0], "T": x.shape[1], "edges": int(model["support"].sum()),
        "compelled": compelled, "reversible": reversible, "equivalent": len(equivalent),
        "physical_dags": sum(not g[:4, 5].any() for g in equivalent),
        "stable_edges": int(np.count_nonzero(stable)), "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_lag_one": sum(m["p"] == 1 for m in boot),
        "bootstrap_radii": [min(m["radius"] for m in boot), max(m["radius"] for m in boot)],
        "block_length": BLOCK_LENGTH, "seed": SEED,
    })
    (RESULTS / "public_lgfv_fit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info), flush=True)


def main():
    climate = pd.read_csv(DATA / "China_Province_Quarter_Climate_Hazards_2010_2023.csv")
    assert checked_array(climate, KEY, WEATHER).shape == (30, 56, 4)
    spreads = pd.read_csv(DATA / "LGFV_Monthly_YTM_Spread_Active_Trade_Province_Quarter.csv")
    assert len(spreads) == 540 and not spreads.duplicated(KEY).any()
    annual_case(climate)
    market_case(quarterly_sample(climate, spreads))


if __name__ == "__main__":
    main()

