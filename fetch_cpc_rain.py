"""CPC rain-exposure sums on the same fixed provincial boundaries as the earlier heat data."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from pathlib import Path
import calendar
import re
import struct
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
import requests
import shapely

HERE=Path(__file__).resolve().parent
OUT=HERE/"mechanism_data"
RAW=OUT/"cpc_precip"
URL="https://psl.noaa.gov/thredds/dodsC/Datasets/cpc_global_precip"
LAT=np.arange(54.75,17.,-.5)
LON=np.arange(72.25,137.5,.5)


def decode(data,n,first):
    head,body=data.split(b"Data:\n",1)
    assert re.search(rb"Float32 precip\[time = \d+\]\[lat = 76\]\[lon = 131\]",head)
    i=0
    axes=[]
    for count,dtype in [(n*len(LAT)*len(LON),">f4"),(n,">f8"),(len(LAT),">f4"),(len(LON),">f4")]:
        assert struct.unpack_from(">II",body,i)==(count,count)
        v=np.frombuffer(body,offset=i+8,dtype=dtype,count=count)
        i+=8+v.nbytes
        axes.append(v)
    assert i==len(body)
    raw,dates,lat,lon=axes
    expected=pd.date_range(first,periods=n,freq="D")
    actual=pd.Timestamp("1900-01-01")+pd.to_timedelta(dates,unit="h")
    assert expected.equals(actual) and np.array_equal(lat,LAT) and np.array_equal(lon,LON)
    values=raw.astype("float32").reshape(n,len(LAT),len(LON))
    values[values<-1e20]=np.nan
    assert np.isfinite(values).any(axis=(1,2)).all() and np.nanmin(values)>=0
    return values,actual


def fetch(yq):
    y,q=yq
    first=date(y,q*3-2,1)
    last=date(y,q*3,calendar.monthrange(y,q*3)[1])
    days=(last-first).days+1
    offset=(first-date(y,1,1)).days
    url=f"{URL}/precip.{y}.nc.dods?precip[{offset}:1:{offset+days-1}][70:1:145][144:1:274]"
    f=RAW/f"{y}Q{q}.dods"
    for attempt in range(3):
        try:
            raw=f.read_bytes() if f.exists() else requests.get(url,timeout=(8,29)).content
            values,dates=decode(raw,days,first)
            if not f.exists(): f.write_bytes(raw)
            return y,q,values,dates,(f.name,url,days,len(raw),sha256(raw).hexdigest())
        except (ValueError,AssertionError,struct.error,requests.RequestException) as e:
            if f.exists() or attempt==2:
                raise RuntimeError(f"Rainfall source {y}Q{q} failed: {e}") from e
            time.sleep(attempt+1)


def area_weights():
    src=OUT/"gadm41_CHN_1.zip"
    assert src.exists(),src
    p=gpd.read_file(f"zip://{src.resolve().as_posix()}").to_crs(6933)
    ids="34 11 50 35 62 44 45 52 46 13 23 41 42 43 32 36 22 21 15 64 63 61 37 31 14 51 12 65 54 53 33".split()
    codes={f"CHN.{i}_1":int(c) for i,c in enumerate(ids,1) if c!="54"}
    p=p.loc[p.GID_1.isin(codes)]
    assert len(p)==30
    lat,lon=np.meshgrid(LAT,LON,indexing="ij")
    tr=Transformer.from_crs(4326,6933,always_xy=True)
    grid=shapely.transform(shapely.box(lon.ravel()-.25,lat.ravel()-.25,
                                     lon.ravel()+.25,lat.ravel()+.25),tr.transform,interleaved=False)
    tree=shapely.STRtree(grid)
    result=[]
    for place in p.itertuples():
        poly=shapely.make_valid(place.geometry)
        idx=tree.query(poly,predicate="intersects")
        areas=shapely.area(shapely.intersection(poly,grid[idx]))
        positive=areas>0
        idx,areas=idx[positive],areas[positive]
        assert np.isclose(areas.sum(),poly.area,rtol=1e-5)
        result.append((codes[place.GID_1],place.NAME_1,idx,areas))
    return result


def main():
    RAW.mkdir(exist_ok=True)
    for kind in ("das","dds"):
        path=OUT/f"CPC_Precip_2010.{kind}"
        if not path.exists():
            r=requests.get(f"{URL}/precip.2010.nc.{kind}",timeout=15)
            r.raise_for_status()
            path.write_bytes(r.content)
    areas=area_weights()
    records=[]
    manifest=[]
    jobs=[(y,q) for y in range(2010,2024) for q in range(1,5)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for y,q,arr,dates,meta in pool.map(fetch,jobs):
            v=arr.reshape(len(dates),-1)
            for code,name,idx,w in areas:
                x=v[:,idx]
                valid=np.isfinite(x)
                support=valid@w
                coverage=support/w.sum()
                assert np.min(coverage)>.8 and np.all(support>0)
                rainfall=np.nan_to_num(x)@w/support
                e25=((x>=25)&valid)@w/support
                e50=((x>=50)&valid)@w/support
                assert (e50<=e25+1e-12).all()
                records.append(pd.DataFrame({"province_code":code,"province":name,"date":dates,
                                            "rainfall_mm":rainfall,"rain25_area_days":e25,
                                            "rain50_area_days":e50,"valid_area_share":coverage}))
            manifest.append(meta)
            print(f"CPC rainfall {y}Q{q} checked",flush=True)
    daily=pd.concat(records,ignore_index=True).sort_values(["province_code","date"])
    assert len(daily)==30*5113 and not daily.duplicated(["province_code","date"]).any()
    daily["year"]=daily.date.dt.year
    yearly=daily.groupby(["province_code","province","year"],as_index=False).agg(
        rain50_area_days=("rain50_area_days","sum"),rain25_area_days=("rain25_area_days","sum"),
        precipitation_mm=("rainfall_mm","sum"),minimum_area_coverage=("valid_area_share","min"),
        days=("date","size"))
    assert len(yearly)==420 and yearly.days.isin([365,366]).all()
    daily.to_csv(OUT/"NOAA_CPC_Province_Daily_Rain_Exposure_2010_2023.csv",index=False,float_format="%.9f")
    yearly.to_csv(OUT/"NOAA_CPC_Province_Annual_Rain_Exposure_2010_2023.csv",index=False,float_format="%.9f")
    pd.DataFrame(manifest,columns=["file","request_url","days","bytes","sha256"]).to_csv(
        OUT/"NOAA_CPC_Precip_Source_Manifest.csv",index=False)
    print(yearly.describe().to_string(),flush=True)


if __name__=="__main__":
    main()

