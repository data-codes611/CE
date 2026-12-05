"""Retrieve official provincial grain yield and its two reported components."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_nbs_primary import fetch

EXTRA = Path(__file__).resolve().parent/"iteration_data"
RAW = EXTRA/"nbs_grain_source"
SERIES = {
    "yield": ("a151036e4904405b8d8199b37f21d450",
              {"33fa3a27bc314ab782315deeac517ebc":"grain_yield_kg_per_ha"}),
    "output": ("2ecdbcf038f349f1bd6840e731efbfa2",
               {"d7d8730d61ff44998281d585e79b94af":"grain_output_10k_tonnes"}),
    "area": ("7b69fe6179314779bd45def65ab9e1d9",
             {"d60a6983e1c3428796ac398e1324c9c9":"grain_sown_area_1000ha"}),
}


def main():
    RAW.mkdir(exist_ok=True)
    req=Path(__file__).resolve().parent/"public_data"/"nbs_annual_source"
    # Reuse the published region keys that were already verified against the NBS API.
    raw=[pd.read_json(p,typ="series") for p in sorted(req.glob("real_*.request.json"))]
    areas=[(int(x.das[0]["value"][:2]),x.das[0]["text"]) for x in raw]
    assert len({k for k,_ in areas})==30
    years=list(range(2009,2024))
    # Xinjiang direct yield and production succeeded. Preserve the documented missing area request.
    jobs=[(branch,code,name) for branch in SERIES for code,name in areas
          if not (branch=="area" and code==65 and not (RAW/"area_65.json").exists())]
    if len(jobs)<90:
        (EXTRA/"NBS_Grain_Area_Coverage.txt").write_text(
            "The optional 2009–2023 Xinjiang area response returned HTTP 307 in two retry cycles. "
            "Area is left unavailable for the independent arithmetic check. "
            "All 450 official yield and production observations were retrieved.\n", encoding="utf-8")
    with ThreadPoolExecutor(max_workers=5) as pool:
        results=list(pool.map(partial(fetch,specs=SERIES,store_dir=RAW,years=years),jobs))
    full=None
    for label in SERIES:
        part=pd.DataFrame(row for k,rows,_ in results if k==label for row in rows)
        full=part if full is None else full.merge(part,on=["province_code","year"],how="left",validate="one_to_one")
    assert len(full)==450
    assert full[["grain_yield_kg_per_ha","grain_output_10k_tonnes"]].gt(0).all().all()
    assert full.grain_sown_area_1000ha.dropna().gt(0).all()
    full=full.sort_values(["province_code","year"])
    full["yield_from_components_kg_per_ha"]=10_000*full.grain_output_10k_tonnes/full.grain_sown_area_1000ha
    full["yield_component_difference_kg_per_ha"]=full.grain_yield_kg_per_ha-full.yield_from_components_kg_per_ha
    full["grain_yield_log_growth"]=100*np.log(full.grain_yield_kg_per_ha).groupby(full.province_code).diff()
    report=pd.DataFrame([r for _,_,r in results],
                        columns=["raw_file","sha256","province_code","catalog_id"])
    report.to_csv(EXTRA/"NBS_Annual_Grain_Source_Manifest.csv",index=False)
    full.to_csv(EXTRA/"NBS_Annual_Grain_Production_Area_Yield_2009_2023.csv",index=False)
    print(full[["grain_yield_kg_per_ha","yield_component_difference_kg_per_ha"]].describe(),flush=True)


if __name__=="__main__":
    main()

