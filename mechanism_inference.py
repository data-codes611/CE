"""Cluster and null-restricted inference checks for the recorded mechanism regressions."""
import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups

from fixed_case import within
from mechanism_case import DATA, WEATHER, LOSSES, inputs
from public_case import RESULTS

B=999
SEED=20261128


def design(frame,cols,ys):
    f=frame.dropna(subset=[*cols,*ys]).copy()
    group=pd.factorize(f.province_code)[0]
    date=pd.factorize(f.period)[0]
    fe=np.column_stack([np.ones(len(f)),pd.get_dummies(group).to_numpy()[:,1:],
                        pd.get_dummies(date).to_numpy()[:,1:]])
    u,s,_=np.linalg.svd(fe,full_matrices=False)
    keep=s>np.max(s)*1e-10
    q=u[:,keep]
    raw=f[cols].to_numpy()
    y=f[ys].to_numpy()
    x=raw-q@(q.T@raw)
    y=y-q@(q.T@y)
    inv=np.linalg.inv(x.T@x)
    b=inv@x.T@y
    assert np.linalg.matrix_rank(x)==len(cols)
    residual=y-x@b
    dof=len(f)-len(cols)-keep.sum()
    assert dof>0
    return f,x,y,b,residual,inv,q,dof,group,date


def infer(frame,cols,ys,term,label):
    f,x,y,b,e,inv,q,dof,group,date=design(frame,cols,ys)
    k=cols.index(term)
    covs={}
    for axis,g in [("province",group),("year",date),("cell",pd.factorize(pd.MultiIndex.from_arrays([group,date]))[0])]:
        ng=g.max()+1
        scores=np.zeros((ng,x.shape[1],len(ys)))
        for j in range(len(ys)):
            np.add.at(scores[:,:,j],g,x*e[:,j,None])
        covs[axis]=np.stack([inv@(scores[:,:,j].T@scores[:,:,j])@inv * ng/(ng-1)*(len(f)-1)/dof
                            for j in range(len(ys))])
    covs["twoway"]=covs["province"]+covs["year"]-covs["cell"]
    gcount=date.max()+1
    z=np.delete(x,k,axis=1)
    restricted=y-z@np.linalg.lstsq(z,y,rcond=None)[0]
    rng=np.random.default_rng(SEED)
    signs=rng.choice([-1.,1.],size=(gcount,B))
    row_weight=x@inv[:,k]
    agg=(date[None,:]==np.arange(gcount)[:,None]).astype(float)
    rows=[]
    for j,outcome in enumerate(ys):
        annual_cov=covs["year"][j,k,k]
        assert annual_cov>0
        target=y[:,j,None]-restricted[:,j,None]+restricted[:,j,None]*signs[date]
        target-=q@(q.T@target)
        boot=inv@x.T@target
        err=target-x@boot
        se=(agg@(row_weight[:,None]*err))**2
        se=np.sqrt(se.sum(axis=0)*gcount/(gcount-1)*(len(f)-1)/dof)
        valid=se>1e-14
        assert valid.all()
        stat=abs(b[k,j]/np.sqrt(annual_cov))
        p=(1+np.count_nonzero(abs(boot[k]/se)>=stat))/(B+1)
        row={"model":label,"term":term,"outcome":outcome,"n":len(f),"N":group.max()+1,
             "T":gcount,"estimate":b[k,j],"wild_year_p":p,"wild_draws":B}
        for axis in ("province","year","twoway"):
            ng=min(group.max()+1,date.max()+1) if axis=="twoway" else (group if axis=="province" else date).max()+1
            variance=covs[axis][j,k,k]
            standard=np.sqrt(variance) if variance>=0 else np.nan
            crit=t.ppf(.975,ng-1)
            row[axis+"_se"]=standard
            row[axis+"_low"]=b[k,j]-crit*standard
            row[axis+"_high"]=b[k,j]+crit*standard
        rows.append(row)
    # Compare the FWL covariance against the installed library on exactly the same original design.
    fe=np.column_stack([pd.get_dummies(group).to_numpy(),pd.get_dummies(date).to_numpy()[:,1:]])
    fit=OLS(f[ys[0]].to_numpy(),np.column_stack([f[cols].to_numpy(),fe])).fit()
    cov,_,_=cov_cluster_2groups(fit,group,date)
    np.testing.assert_allclose(cov[k,k],covs["twoway"][0,k,k],rtol=1e-7,atol=1e-10)
    return rows


def main():
    f=inputs()
    source=f.loc[~f.water_severity_source_conflict]
    rows=[]
    rows+=infer(f,WEATHER,["water_share"],"RAIN","Weather to water exposure")
    rows+=infer(f,WEATHER,["drought_share"],"DRI","Weather to drought exposure")
    valid=source.dropna(subset=[*WEATHER,*LOSSES,"claims_lag","premium_lag","grain_growth"])
    for area in LOSSES:
        rows+=infer(valid,[*WEATHER,*LOSSES,"premium_lag"],
                    ["claims","premium","ratio","grain_growth","growth"],area,"Conditioned loss exposure")
        rows+=infer(valid,[*WEATHER,*LOSSES,"premium_lag"],
                    ["claims_change","premium_change","ratio_change"],area,"Change in financial accounts")
    path=pd.DataFrame(rows)
    path.to_csv(RESULTS/"mechanism_inference.csv",index=False)
    print(path[["model","term","outcome","n","estimate","twoway_low","twoway_high","wild_year_p"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    main()

