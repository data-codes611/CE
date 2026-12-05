"""Retrieve the NBS annual primary-industry value-added series on their native scale."""
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time

import pandas as pd
import requests

DATA = Path(__file__).resolve().parent / "public_data"
RAW = DATA / "nbs_annual_source"
API = "https://data.stats.gov.cn/dg/website/publicrelease/web/external/"
ROOT = "c4d82af16c3d4f0cb4f09d4af7d5888e"
SPECS = {
    "real": ("05cf8a895d3e41658f4dbc56fdfabf9b", {
        "ac04626951e3423f9cef8d9641677729": "real_primary_value_added_index_previous_year_100"}),
    "nominal": ("6f8fbd415cbc40ffa7ecb7fd917f2598", {
        "615ce248396a4a5fa52bca05f0633e95": "nominal_primary_value_added_100m_cny",
        "aff57de5ee994283974705914fbed246": "nominal_gdp_100m_cny"}),
}
YEARS = list(range(2005, 2024))


def fetch(job, specs=SPECS, store_dir=RAW, years=YEARS):
    branch, code, name = job
    catalog, fields = specs[branch]
    body = {
        "cid": catalog, "rootId": ROOT, "indicatorIds": list(fields),
        "daCatalogId": "", "das": [{"text": name, "value": f"{code}0000000000"}],
        "showType": "1", "dts": [f"{years[0]}YY-{years[-1]}YY"],
    }
    cache = store_dir / f"{branch}_{code}.json"
    for attempt in range(4):
        try:
            if cache.exists():
                payload = cache.read_bytes()
            else:
                response = requests.post(API + "stream/esData", json=body,
                                         timeout=(8, 20), allow_redirects=False)
                if response.status_code != 200:
                    raise ValueError(f"HTTP {response.status_code}")
                payload = response.content
            raw = json.loads(payload)
            if not raw["success"] or len(raw["data"]) != len(years):
                raise ValueError("Unexpected result size or server status")
            rows = []
            for year in raw["data"]:
                assert year["code"].endswith("YY")
                assert {v["_id"] for v in year["values"]} == fields.keys()
                row = {"province_code": code, "year": int(year["code"][:-2])}
                for value in year["values"]:
                    assert int(value["da"][:2]) == code
                    assert value["catalogid"] == catalog
                    row[fields[value["_id"]]] = float(value["value"])
                rows.append(row)
            assert sorted(row["year"] for row in rows) == years
            break
        except (ValueError, requests.RequestException) as exc:
            if cache.exists() or attempt == 3:
                raise RuntimeError(f"{branch} province {code}: {exc}") from exc
            time.sleep(attempt + 1)
    if not cache.exists():
        cache.write_bytes(payload)
        cache.with_suffix(".request.json").write_text(
            json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return branch, rows, (cache.name, sha256(payload).hexdigest(), code, catalog)


def main():
    RAW.mkdir(exist_ok=True)
    agriculture = pd.read_csv(
        DATA / "NBS_Quarterly_Province_Agriculture_PPI_and_Gross_Output_Proxy_2010_2023.csv"
    )
    regions = agriculture[["province_code", "province"]].drop_duplicates().sort_values("province_code")
    assert len(regions) == regions.province_code.nunique() == 30
    jobs = [(branch, code, name) for branch in SPECS
            for code, name in regions.itertuples(index=False, name=None)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch, jobs))
    tables = [pd.DataFrame(row for kind, rows, _ in results if kind == branch for row in rows)
              for branch in SPECS]
    panel = tables[0].merge(tables[1], on=["province_code", "year"], validate="one_to_one")
    assert len(panel) == 30 * len(YEARS)
    assert panel["real_primary_value_added_index_previous_year_100"].between(50, 160).all()
    assert (panel["nominal_gdp_100m_cny"] > panel["nominal_primary_value_added_100m_cny"]).all()
    assert panel.query("province_code==11 and year==2023").iloc[0, 2] == 95.4
    panel = panel.sort_values(["province_code", "year"])
    panel.to_csv(DATA / "NBS_Annual_Province_Primary_Value_Added_2005_2023.csv", index=False)
    with (DATA / "NBS_Annual_Primary_Source_Manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["raw_file", "sha256", "province_code", "catalog_id", "source_url"])
        writer.writerows([*row, API + "stream/esData"] for _, _, row in results)
    print(f"{len(panel)} province-years, {len(results)} responses checked at {datetime.now(timezone.utc).isoformat()}")


if __name__ == "__main__":
    main()

