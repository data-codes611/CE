"""Download sparse official crop-disaster observations without filling reported blanks."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

HERE=Path(__file__).resolve().parent
OUT=HERE/"mechanism_data"
RAW=OUT/"nbs_crop_disaster"
ROOT="c4d82af16c3d4f0cb4f09d4af7d5888e"
API="https://data.stats.gov.cn/dg/website/publicrelease/web/external/"
YEARS=list(range(2009,2024))
SPECS={
 "hazard":("27b8b80ac9a94088b3550ddbc3e0b33d",{
     "0bb957b8a5cb42a391f04f72f1157376":"affected_total_kha",
     "23a4fcf78c214d3daf48304f9046d592":"affected_water_kha",
     "d05730c1ea95461d8fcc8082d3cfb1cc":"affected_drought_kha",
     "23eee6babcaa44cba7809f8cf0fd35ee":"damaged_total_kha",
     "a2d42ead2fce426f8618b8ffe6e221d1":"damaged_water_kha",
     "6659f91e9e9e4feba5312c0e186fd0aa":"damaged_drought_kha"}),
 "crop":("7b69fe6179314779bd45def65ab9e1d9",{
     "bdcb173f2a324ae48c9503c03f0e8c63":"all_crop_sown_area_kha"}),
}


def fetch(job):
    name,code,region=job
    cid,fields=SPECS[name]
    request={"cid":cid,"rootId":ROOT,"indicatorIds":list(fields),"daCatalogId":"",
             "das":[{"text":region,"value":f"{code}0000000000"}],"showType":"1",
             "dts":[f"{YEARS[0]}YY-{YEARS[-1]}YY"]}
    path=RAW/f"{name}_{code}.json"
    for attempt in range(4):
        try:
            if path.exists():
                raw=path.read_bytes()
            else:
                r=requests.post(API+"stream/esData",json=request,timeout=(8,18),
                                allow_redirects=False)
                r.raise_for_status()
                if r.status_code==307 and name=="crop":
                    parts=path.parent/f"{name}_{code}_single_year"
                    parts.mkdir(exist_ok=True)
                    responses=[]
                    for yr in YEARS:
                        single=parts/f"{yr}.json"
                        if single.exists():
                            body=single.read_bytes()
                        else:
                            req=dict(request,dts=[f"{yr}YY"])
                            r=requests.post(API+"stream/esData",json=req,timeout=(8,18),
                                            allow_redirects=False)
                            r.raise_for_status()
                            assert r.status_code==200
                            body=r.content
                            check=json.loads(body)
                            assert check["success"] and len(check["data"])==1
                            single.write_bytes(body)
                        responses.extend(json.loads(body)["data"])
                    raw=json.dumps({"success":True,"data":responses,
                                    "assembly_note":"Individual native year queries; raw parts are retained",
                                    "source_parts":[str(p.relative_to(RAW)) for p in sorted(parts.glob("*.json"))]},
                                   ensure_ascii=False).encode("utf-8")
                else:
                    assert r.status_code==200
                    raw=r.content
            obj=json.loads(raw)
            assert obj["success"] and len(obj["data"])==len(YEARS)
            rows=[]
            for period in obj["data"]:
                assert period["code"].endswith("YY")
                row={"province_code":code,"province":region,"year":int(period["code"][:-2])}
                seen=set()
                for v in period["values"]:
                    assert v["_id"] in fields and v["_id"] not in seen and int(v["da"][:2])==code
                    seen.add(v["_id"])
                    raw_value=v.get("value")
                    label=fields[v["_id"]]
                    row[label]=float(raw_value) if raw_value not in (None,"","-","--","...","…") else np.nan
                    row[label+"_raw"]="" if raw_value is None else raw_value
                for label in fields.values():
                    row.setdefault(label,np.nan)
                    row.setdefault(label+"_raw","absent_field")
                rows.append(row)
            assert sorted(q["year"] for q in rows)==YEARS
            break
        except (AssertionError,ValueError,requests.RequestException) as err:
            if path.exists() or attempt==3:
                raise RuntimeError(f"Source response invalid for {name} {code}: {err}") from err
            time.sleep(attempt+1)
    if not path.exists():
        path.write_bytes(raw)
        path.with_suffix(".request.json").write_text(json.dumps(request,ensure_ascii=False,indent=2),encoding="utf-8")
    return name,rows,(path.name,code,sha256(raw).hexdigest(),API+"stream/esData")


def main():
    OUT.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True)
    regions=pd.read_csv(HERE/"public_data"/"NBS_Quarterly_Province_Agriculture_PPI_and_Gross_Output_Proxy_2010_2023.csv")
    places=regions[["province_code","province"]].drop_duplicates()
    assert len(places)==30
    for name,(cid,_) in SPECS.items():
        j=requests.get(API+"new/queryIndicatorsByCid",params={"cid":cid,"pageNum":1,"pageSize":100},timeout=15).json()
        assert j["success"]
        (OUT/f"NBS_{name}_metadata.json").write_text(json.dumps(j,ensure_ascii=False,indent=2),encoding="utf-8")
    jobs=[(name,int(c),r) for name in SPECS for c,r in places.itertuples(index=False,name=None)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        out=list(pool.map(fetch,jobs))
    tabs=[pd.DataFrame(q for branch,rows,_ in out if branch==label for q in rows) for label in SPECS]
    panel=tabs[0].merge(tabs[1],on=["province_code","province","year"],validate="one_to_one")
    assert len(panel)==450 and not panel.duplicated(["province_code","year"]).any()
    fields=[x for _,fields in SPECS.values() for x in fields.values()]
    for col in fields:
        assert panel[col].dropna().ge(0).all(),col
    for hazard in ("total","drought","water"):
        valid=panel[[f"affected_{hazard}_kha",f"damaged_{hazard}_kha"]].dropna()
        inverted=panel[f"damaged_{hazard}_kha"]>panel[f"affected_{hazard}_kha"]+.3
        panel[f"{hazard}_severity_source_conflict"]=inverted
        if inverted.any():
            print("Reported cross-source severity conflict",hazard,
                  panel.loc[inverted,["province_code","year",f"affected_{hazard}_kha",f"damaged_{hazard}_kha"]].to_dict("records"))
    panel.sort_values(["province_code","year"]).to_csv(OUT/"NBS_Crop_Hazard_and_Sown_Area_2009_2023.csv",index=False)
    pd.DataFrame([meta for _,_,meta in out],columns=["file","province_code","sha256","request_url"]).to_csv(
        OUT/"NBS_Crop_Hazard_Source_Manifest.csv",index=False)
    print(panel[fields].count().to_string(),flush=True)


if __name__=="__main__":
    main()

