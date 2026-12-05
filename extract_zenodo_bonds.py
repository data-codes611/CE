"""Rebuild matched-CGB province-quarter checks from the public author bond-month panel."""

import hashlib
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent / "public_data"
SOURCE = "https://doi.org/10.5281/zenodo.17420948"
BUNDLE = ROOT / "zenodo_17420948.zip"
CODE = dict(zip(
    '北京 天津 河北 山西 内蒙 辽宁 吉林 黑龙 上海 江苏 浙江 安徽 福建 江西 山东 河南 湖北 湖南 广东 广西 海南 重庆 四川 贵州 云南 西藏 陕西 甘肃 青海 宁夏 新疆'.split(),
    '11 12 13 14 15 21 22 23 31 32 33 34 35 36 37 41 42 43 44 45 46 50 51 52 53 54 61 62 63 64 65'.split(), strict=True))


def aggregate(rows):
    keys = ["province_code", "quarter"]
    totals = rows.groupby(keys).agg(
        mean_bond_month_ytm_spread_bps=("ytm_cgb_spread_bps", "mean"),
        median_bond_month_ytm_spread_bps=("ytm_cgb_spread_bps", "median"),
        n_bond_months=("date", "size"), n_bond_codes=("bond_code", "nunique"),
        n_covered_months=("date", "nunique"),
        n_nonpositive_quoted_ytms=("ytm_pct", lambda x: x.le(0).sum()),
        n_bond_months_different_office_province=("different_or_missing_office_province", "sum"),
    ).reset_index()
    by_code = rows.groupby(keys + ["bond_code"]).agg(
        bond_mean=("ytm_cgb_spread_bps", "mean"), amount=("reported_orig_issue_amount_million_cny", "first"),
    ).reset_index()
    by_code = by_code[by_code.amount.gt(0)].copy()
    by_code["weighted"] = by_code.bond_mean * by_code.amount
    sums = by_code.groupby(keys).agg(weighted=("weighted", "sum"), amount=("amount", "sum"),
                                     n_positive_issue_amount_codes=("amount", "size")).reset_index()
    sums["issue_amount_weighted_bond_mean_ytm_spread_bps"] = sums.weighted / sums.amount
    totals = totals.merge(sums.drop(columns=["weighted", "amount"]), on=keys, how="left", validate="one_to_one")
    totals["all_3_calendar_months_covered"] = totals.n_covered_months.eq(3)
    totals["source"] = SOURCE
    return totals


def main():
    with BUNDLE.open("rb") as f:
        assert hashlib.file_digest(f, "md5").hexdigest() == "c31bdd90da0d0cd50a1c97c50ea6b541"
    cols = {"日期": "date", "剩余期限": "reported_remaining_days", "到期收益": "ytm_pct",
            "交易量": "reported_month_volume", "月成交金额": "reported_month_transaction_amount",
            "发行总额/百万": "reported_orig_issue_amount_million_cny", "是否城投债(THS)": "lgfv_tag",
            "发行人所属地区（省）": "issuer_province", "Province": "office_province",
            "发行人所属地区（市）": "issuer_city", "到期日期": "maturity_date",
            "remaining_years": "remaining_years", "is_zero_flag": "is_zero_flag",
            "gov_yield_interp": "matched_cgb_yield_pct", "风险价差": "author_spread_percentage_pts",
            "BondID": "bond_code"}
    with zipfile.ZipFile(BUNDLE) as z:
        with z.open("intermediate/bond_panel.csv") as f:
            bonds = pd.read_csv(f, usecols=list(cols), parse_dates=["日期", "到期日期"], dtype={"BondID": str}).rename(columns=cols)
        with z.open("intermediate/power_panel.csv") as f:
            power = pd.read_csv(f, parse_dates=["date"])
    assert len(bonds) == 95123 and bonds.date.dt.day.eq(1).all()
    assert not bonds.duplicated(["bond_code", "date"]).any()
    assert set(bonds.lgfv_tag) == {"是", "否"}
    bonds["province_code"] = bonds.issuer_province.str[:2].map(CODE)
    bonds["different_or_missing_office_province"] = bonds.issuer_province.str[:2].ne(bonds.office_province.str[:2])
    bonds = bonds[bonds.lgfv_tag.eq("是") & bonds.province_code.notna() & bonds.province_code.ne("54")
                  & bonds.date.dt.year.between(2010, 2023) & bonds.remaining_years.between(3, 7)
                  & np.isfinite(bonds.ytm_pct) & bonds.matched_cgb_yield_pct.gt(0)].copy()
    assert np.allclose((bonds.maturity_date - bonds.date).dt.days / 365, bonds.remaining_years)
    bonds["quarter"] = bonds.date.dt.to_period("Q").astype(str)
    bonds["ytm_cgb_spread_bps"] = 100 * (bonds.ytm_pct - bonds.matched_cgb_yield_pct)
    bonds["positive_reported_trade"] = bonds.reported_month_volume.gt(0) & bonds.reported_month_transaction_amount.gt(0)
    assert len(bonds[bonds.positive_reported_trade]) == 14303
    check = bonds[(bonds.bond_code.eq("2180075.IB")) & bonds.date.eq("2021-05-01")].iloc[0]
    assert abs(check.ytm_cgb_spread_bps - 177.95472386445566) < 1e-7
    strict = bonds[bonds.positive_reported_trade].copy()
    strict["source"] = SOURCE
    strict.drop(columns=["lgfv_tag", "positive_reported_trade"]).sort_values(["bond_code", "date"]).to_csv(
        ROOT / "LGFV_Active_Secondary_Bond_Month_Matched_CGB_2017_2023.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    for label, data in (("Active_Trade", strict), ("Trade_and_Zero_Volume", bonds)):
        summary = aggregate(data)
        assert not summary.duplicated(["province_code", "quarter"]).any()
        summary.to_csv(ROOT / f"LGFV_Monthly_YTM_Spread_{label}_Province_Quarter.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
        print(label, "bond months", len(data), "province quarters", len(summary), "all 3 months",
              int(summary.all_3_calendar_months_covered.sum()), "provinces", summary.province_code.nunique(),
              "quarter span", summary.quarter.min(), summary.quarter.max(), flush=True)
        print("coverage by year", summary.groupby(summary.quarter.str[:4]).size().to_dict(), flush=True)
    power = power[power.date.dt.year.between(2010, 2023) & power.power_gwh.notna()].copy()
    assert not power.duplicated(["province", "city", "date"]).any()
    power["source"] = SOURCE
    power.to_csv(ROOT / "Zenodo_Reported_City_Industrial_Electricity_Monthly.csv", index=False, encoding="utf-8-sig")
    print("industrial electricity", len(power), "province labels", power.province.nunique(), "city labels", power.city.nunique(),
          power.date.min(), power.date.max(), flush=True)


if __name__ == "__main__":
    main()
