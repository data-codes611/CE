"""Rebuild the v7 figures from frozen observations and estimates; no model refitting."""
from hashlib import sha256
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from audit import read_edges
from fixed_case import within
from panel import NAMES, PAIRS, allocate, response, shares
from public_case import NODES
from public_tables import fmt, interval
from report import FIGURES, RESULTS, TABLES, write_table

ROOT=Path(__file__).resolve().parents[1]
BLUE="#0072B2"
ORANGE="#D55E00"
GREEN="#009E73"
SKY="#56B4E9"
INK="#25333D"
GREY="#747F87"
SIGNED=LinearSegmentedColormap.from_list("signed",[ORANGE,"#FAFAFA",BLUE])
POSITIVE=LinearSegmentedColormap.from_list("level",["#F3F7FA",SKY,BLUE,"#173A50"])
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
                     "font.size":10,"axes.titlesize":10.5,"axes.titleweight":"normal",
                     "axes.labelsize":9.5,"xtick.labelsize":8.5,"ytick.labelsize":8.5,
                     "legend.fontsize":8.8,"legend.frameon":False,"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#81909A",
                     "axes.labelcolor":INK,"text.color":INK,"xtick.color":INK,"ytick.color":INK,
                     "savefig.facecolor":"white"})
EXHIBITS=[]


def read(name):
    return pd.read_csv(RESULTS/(name+".csv"))


def title(ax,letter,text):
    ax.set_title(f"{letter}  {text}",loc="left",pad=9)


def save(fig,name,sources,panels):
    assert panels>=3
    fig.savefig(FIGURES/(name+".pdf"),bbox_inches="tight",pad_inches=.06)
    plt.close(fig)
    EXHIBITS.append({"figure":name,"panels":panels,"sources":sources})


def matrix(ax,a,labels,limit,frequency=None,small=False):
    im=ax.imshow(a,cmap=SIGNED,vmin=-limit,vmax=limit,interpolation="nearest")
    ax.set_xticks(range(len(labels)),labels,rotation=45 if len(labels)>6 else 0,ha="right" if len(labels)>6 else "center")
    ax.set_yticks(range(len(labels)),labels)
    ax.tick_params(length=0,labelsize=8.5)
    ax.set_xticks(np.arange(-.5,len(labels),1),minor=True)
    ax.set_yticks(np.arange(-.5,len(labels),1),minor=True)
    ax.grid(which="minor",color="#DFE5E9",lw=.45)
    ax.tick_params(which="minor",length=0)
    for y,x in np.argwhere(a!=0):
        v=a[y,x]
        ax.text(x,y,f"{v:+.2f}",ha="center",va="center",fontsize=8 if small else 9,
                color="white" if abs(v)>.68*limit else INK)
        if frequency is not None and frequency[y,x]>.75:
            ax.plot(x+.32,y-.31,"o",color=INK,ms=2.5,clip_on=True)
    for split in ([3.5,7.5] if len(labels)==12 else [3.5,4.5]):
        ax.axvline(split,color="#82939D",lw=.9)
        ax.axhline(split,color="#82939D",lw=.9)
    return im


def financial_series():
    npl=pd.read_csv(ROOT/"replication/public_data/CBRC_NPL_Year_End_Benchmarks_2010_2017.csv")
    q=read("iteration_quarter_cells")
    names=read("public_npl_groups").set_index("province_code").province
    n=npl.pivot(index="province_code",columns="quarter",values="npl_ratio_percent").sort_index()
    periods=pd.period_range("2018Q1","2023Q4",freq="Q").astype(str)
    s=q.pivot(index="province_code",columns="quarter",values="SPR").sort_index().reindex(columns=periods)
    assert n.notna().sum().sum()==240 and s.notna().sum().sum()==527
    fig,axes=plt.subplots(2,2,figsize=(7.35,6.7),height_ratios=[1.65,1],layout="constrained")
    for ax,frame,label,letter,heading in [(axes[0,0],n,"NPL (%)","A","Annual bank observations"),
                                       (axes[0,1],s,"Spread (bp)","B","Quarterly market coverage")]:
        cm=POSITIVE.copy();cm.set_bad("#E4E7E9")
        im=ax.imshow(np.ma.masked_invalid(frame.to_numpy()),aspect="auto",cmap=cm,interpolation="nearest")
        ax.set_yticks(range(len(frame)),[names.loc[k].replace("Inner Mongolia","Inner Mong.") for k in frame.index],fontsize=8)
        step=1 if len(frame.columns)==8 else 4
        ax.set_xticks(np.arange(0,len(frame.columns),step),[k[:4] for k in frame.columns[::step]],rotation=45 if step==1 else 0)
        ax.tick_params(length=0)
        title(ax,letter,heading)
        fig.colorbar(im,ax=ax,orientation="horizontal",fraction=.05,pad=.03).set_label(label)
    for ax,frame,letter,heading,color in [(axes[1,0],n,"C","Bank dispersion",BLUE),(axes[1,1],s,"D","Market dispersion",ORANGE)]:
        t=np.arange(frame.shape[1]);quant=frame.quantile([.1,.25,.5,.75,.9],axis=0)
        ax.fill_between(t,quant.loc[.1],quant.loc[.9],color=color,alpha=.10,label="10–90%")
        ax.fill_between(t,quant.loc[.25],quant.loc[.75],color=color,alpha=.22,label="25–75%")
        ax.plot(t,quant.loc[.5],color=color,lw=1.7,marker="o",ms=3,label="Median")
        step=1 if len(t)==8 else 4
        ax.set_xticks(t[::step],[k[:4] for k in frame.columns[::step]],rotation=45 if step==1 else 0)
        ax.set_ylabel("NPL (%)" if len(t)==8 else "Spread (bp)")
        ax.grid(axis="y",alpha=.18,lw=.5);title(ax,letter,heading)
        if len(t)==8:
            ax.legend(loc="upper left",fontsize=8,ncol=2)
        else:
            other=ax.twinx()
            other.plot(t,frame.notna().sum(),color=GREY,lw=1,ls=":",label="Observed provinces")
            other.set_ylabel("Provinces",fontsize=8.5,color=GREY)
            other.set_ylim(0,32);other.tick_params(labelsize=8,colors=GREY)
    save(fig,"public_financial_series",["public_npl_groups.csv","iteration_quarter_cells.csv","CBRC_NPL_Year_End_Benchmarks_2010_2017.csv"],4)


def simulations():
    f=read("monte_carlo")
    stages=["0","1","2","3"]
    labels=["Stack","Valid lags","+ Effects","+ Factors"]
    fig,axes=plt.subplots(2,2,figsize=(7.35,5.75),layout="constrained")
    rng=np.random.default_rng(20261205)
    for ax,metric,letter,name in [(axes[0,0],"f1","A","Directed edge recovery"),
                                 (axes[0,1],"shapley_mae","B","Attribution error")]:
        for case,offset,color in [("baseline",-.17,BLUE),("factor",.17,ORANGE)]:
            samples=[f.loc[f.scenario.eq(case)&f.stage.astype(str).eq(s),metric].to_numpy() for s in stages]
            assert all(len(a)==60 and np.isfinite(a).all() for a in samples)
            pos=np.arange(4)+offset
            boxes=ax.boxplot(samples,positions=pos,widths=.23,patch_artist=True,showfliers=False,
                             medianprops={"color":color,"linewidth":1.4},
                             whiskerprops={"color":color,"linewidth":.8},capprops={"color":color,"linewidth":.8})
            for box in boxes["boxes"]: box.set(facecolor=color,alpha=.18,edgecolor=color)
            for x,a in zip(pos,samples):
                ax.scatter(x+rng.uniform(-.075,.075,len(a)),a,s=6,c=color,alpha=.25,edgecolors="none",zorder=2)
                ax.scatter(x,a.mean(),marker="D",s=20,color=color,zorder=4)
        ax.set_xticks(range(4),labels);ax.set_ylabel("Directed F1" if metric=="f1" else "Shapley MAE")
        ax.grid(axis="y",alpha=.15);title(ax,letter,name)
    axes[0,0].legend(handles=[Patch(facecolor=BLUE,alpha=.35,label="Baseline"),Patch(facecolor=ORANGE,alpha=.35,label="Strong factor"),
                            Line2D([],[],marker="D",color=INK,lw=0,label="Mean")],fontsize=8.5,ncol=2)
    ax=axes[1,0]
    routecolors=["#D9DFE3",SKY,BLUE,GREEN]
    for case,offset in [("baseline",-.19),("factor",.19)]:
        bottom=np.zeros(4)
        for k in range(4):
            rates=[]
            for s in stages:
                a=f.loc[f.scenario.eq(case)&f.stage.astype(str).eq(s),"core_paths"].to_numpy()*3
                np.testing.assert_allclose(a,np.round(a),atol=1e-7)
                rates.append(np.mean(np.round(a)==k))
            ax.bar(np.arange(4)+offset,rates,bottom=bottom,width=.32,color=routecolors[k],edgecolor="white",lw=.5)
            bottom+=rates
        np.testing.assert_allclose(bottom,1)
    ax.set_xticks(range(4),labels);ax.set_ylim(0,1.04);ax.set_ylabel("Share of replications")
    title(ax,"C","Complete routes recovered")
    fig.legend(handles=[Patch(facecolor=c,label=f"{i} complete route"+("s" if i!=1 else "")) for i,c in enumerate(routecolors)],
               fontsize=8.5,ncol=4,loc="outside lower center")
    ax=axes[1,1]
    cases=["baseline","factor","short","long","weak","dense","heavy","nonlinear"]
    a=f.loc[f.stage.astype(str).eq("3")].groupby("scenario")[["f1","skeleton_f1","core_paths"]].mean().loc[cases]
    im=ax.imshow(a.to_numpy(),cmap=POSITIVE,vmin=0,vmax=1,aspect="auto")
    ax.set_xticks(range(3),["Directed F1","Skeleton F1","Route recall"],fontsize=8.5)
    ax.set_yticks(range(8),["Baseline","Strong factor","Short panel","Long panel","Weak links","Dense graph","Heavy tails","Nonlinear"])
    ax.tick_params(length=0)
    for i in range(8):
        for j in range(3): ax.text(j,i,f"{a.iloc[i,j]:.2f}",ha="center",va="center",fontsize=9,color="white" if a.iloc[i,j]>.57 else INK)
    title(ax,"D","Full-method stress profiles")
    save(fig,"sim_ablation",["monte_carlo.csv"],4)


def quarterly_graphs():
    graphs=[]
    for name,weight in [("public_lgfv_edges","weight"),("iteration_graph_edges_quarter","standardized_weight")]:
        e=read(name);w=np.zeros((3,6,6));fr=np.zeros_like(w)
        for r in e.loc[e.selected].itertuples():
            y,x=NODES.index(r.target),NODES.index(r.source)
            w[r.lag,y,x]=getattr(r,weight);fr[r.lag,y,x]=r.frequency
        graphs.append((w,fr))
    limit=max(abs(a).max() for a,_ in graphs)
    fig,axes=plt.subplots(3,2,figsize=(7.1,6.6),layout="constrained")
    for lag in range(3):
        for k,(w,fr) in enumerate(graphs):
            ax=axes[lag,k]
            im=matrix(ax,w[lag],NODES,limit,fr[lag])
            title(ax,chr(65+lag*2+k),("Balanced comparison","Observed cells")[k]+(" · current" if lag==0 else f" · lag {lag}"))
            if k==0: ax.set_ylabel("Target")
            if lag==2: ax.set_xlabel("Source")
    fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.018,pad=.025).set_label("Standardized weight")
    fig.legend(handles=[Line2D([],[],marker="o",color=INK,lw=0,markersize=3,label="Dot: selected edge frequency > 0.75")],
               loc="outside lower center",fontsize=9)
    save(fig,"public_heatmaps",["public_lgfv_edges.csv","iteration_graph_edges_quarter.csv"],6)


def archived_graphs():
    w,_=read_edges()
    fig=plt.figure(figsize=(7.35,5.8),layout="constrained")
    g=fig.add_gridspec(2,2,height_ratios=[1.8,1])
    axes=[fig.add_subplot(g[0,i]) for i in range(2)]
    limit=abs(w).max()
    for lag,ax in enumerate(axes):
        im=matrix(ax,w[lag],NAMES,limit,small=True)
        title(ax,chr(65+lag),"Archived current weights" if lag==0 else "Archived lag-one weights")
        ax.set_xlabel("Source");ax.set_ylabel("Target")
    fig.colorbar(im,ax=axes,fraction=.02,pad=.02).set_label("Archived coefficient")
    ax=fig.add_subplot(g[1,:])
    parts=allocate(w,8)
    a=np.array([np.sign(parts[:-1,y,x])*shares(parts)[:,y,x]*100 for x,y in PAIRS])
    np.testing.assert_allclose(abs(a).sum(1),100)
    im=ax.imshow(a,cmap=SIGNED,vmin=-100,vmax=100,aspect="auto")
    ax.set_xticks(range(5),["Agriculture","Energy","Labor","Fiscal","Bypass"])
    ax.set_yticks(range(4),[f"{NAMES[x]} → {NAMES[y]}" for x,y in PAIRS]);ax.tick_params(length=0)
    for i in range(4):
        for j in range(5):
            ax.text(j,i,f"{a[i,j]:+.1f}%" if abs(a[i,j])>.01 else "0",ha="center",va="center",fontsize=9,
                    color="white" if abs(a[i,j])>65 else INK)
    title(ax,"C","Signed allocation as a share of absolute mass · H = 8")
    save(fig,"archived_heatmaps",["draft_edges.csv"],3)


def mechanism_paths():
    f=read("mechanism_fixed_paths");f=f.loc[f.circular]
    fig,axes=plt.subplots(2,2,figsize=(7.35,5.25),layout="constrained")
    for k,(target,name) in enumerate([("grain_growth","Grain yield"),("claims_change","Paid claims")]):
        sub=f.loc[f.source.eq("DRI")&f.target.eq(target)].set_index("part")
        ax=axes[0,k]
        keys=["water_share","drought_share","bypass"]
        v=sub.loc[keys,"estimate"].to_numpy();total=sub.loc["total","estimate"]
        np.testing.assert_allclose(v.sum(),total,atol=1e-9)
        level=0.
        for j,value in enumerate(v):
            ax.bar(j,value,bottom=level,color=BLUE if value>=0 else ORANGE,width=.65,alpha=.9)
            end=level+value
            if abs(value)>.55:
                ax.text(j,level+value/2,f"{value:+.2f}",ha="center",va="center",fontsize=9,color="white")
            else:
                ax.text(j,end+(.12 if value>=0 else -.12),f"{value:+.2f}",ha="center",va="bottom" if value>=0 else "top",fontsize=9)
            ax.plot([j+.325,j+.675],[end,end],color=GREY,lw=.8)
            level=end
        ax.bar(3,total,color=INK,width=.65)
        ax.text(3,total/2,f"{total:+.2f}",ha="center",va="center",fontsize=9,color="white")
        ax.axhline(0,color=GREY,lw=.8)
        ax.set_xticks(range(4),["Water","Drought","Bypass","Total"])
        ax.set_ylabel("Log-growth points / dryness unit")
        ends=np.r_[0,np.cumsum(v),total];span=np.ptp(ends)
        ax.set_ylim(ends.min()-.20*span,ends.max()+.18*span)
        ax.grid(axis="y",alpha=.14)
        title(ax,chr(65+k),name+" · dryness decomposition")
        ax=axes[1,k]
        hazards=["EHD","RAIN","DRI","PCY"]
        for offset,part,color,label in [(-.12,"drought_share",BLUE,"Through drought damage"),(.12,"total",GREY,"Net total")]:
            a=f.loc[f.target.eq(target)&f.part.eq(part)].set_index("source").loc[hazards]
            y=np.arange(4)+offset
            ax.hlines(y,a.low,a.high,color=color,lw=1.4)
            ax.scatter(a.estimate,y,color=color,s=20,label=label,zorder=3)
        ax.set_yticks(range(4),["Heat (10 days)","Extreme rain (1 day)","Dryness (1 unit)","Precip. anomaly (10 pp)"])
        ax.invert_yaxis();ax.axvline(0,color=GREY,lw=.8);ax.grid(axis="x",alpha=.14)
        ax.set_xlabel("Log-growth points / source unit")
        title(ax,chr(67+k),name+" · component versus total")
    fig.legend(handles=axes[1,0].get_legend_handles_labels()[0],labels=axes[1,0].get_legend_handles_labels()[1],
               loc="outside lower center",ncol=2)
    save(fig,"mechanism_paths",["mechanism_fixed_paths.csv"],4)


def archived_horizons():
    w,_=read_edges();theta=response(w,8);cumulative=theta.cumsum(0)
    parts=np.array([allocate(w,h) for h in range(9)])
    fig=plt.figure(figsize=(7.35,6.1),layout="constrained")
    grid=fig.add_gridspec(3,2,height_ratios=[1,1,1])
    lim=max(max(abs(theta[:,y,x]).max(),abs(cumulative[:,y,x]).max()) for x,y in PAIRS)
    for k,(a,name) in enumerate([(theta,"Endpoint response"),(cumulative,"Cumulative response")]):
        ax=fig.add_subplot(grid[0,k])
        values=np.array([a[:,y,x] for x,y in PAIRS])
        im=ax.imshow(values,cmap=SIGNED,vmin=-lim,vmax=lim,aspect="auto")
        ax.set_yticks(range(4),[f"{NAMES[x]} → {NAMES[y]}" for x,y in PAIRS],fontsize=8.8)
        ax.set_xticks(range(9),range(9));ax.tick_params(length=0)
        ax.set_xlabel("Horizon (quarters)");title(ax,chr(65+k),name)
        for i in range(4):
            for j in range(9):
                v=values[i,j]
                ax.text(j,i,"0" if abs(v)<1e-6 else f"{v:.2f}",ha="center",va="center",fontsize=7.4,
                        color="white" if abs(v)>.65*lim else INK)
    colors=[BLUE,ORANGE,GREEN,"#CC79A7",GREY,INK]
    handles=[]
    for k,(x,y) in enumerate(PAIRS):
        ax=fig.add_subplot(grid[1+k//2,k%2])
        for j,label in enumerate(["AGR","ENG","LBR","GOV","Bypass","Total"]):
            line,=ax.plot(range(9),parts[:,j,y,x],color=colors[j],label=label,
                          lw=1.7 if j==5 else 1.1,ls="--" if j==5 else "-",marker="o" if j==5 else None,ms=3)
            if k==0: handles.append(line)
        ax.axhline(0,color="#B4BFC7",lw=.6);ax.set_xticks([0,1,2,4,6,8])
        ax.set_xlabel("Horizon (quarters)");ax.set_ylabel("Cumulative path sum")
        ax.grid(axis="y",alpha=.15);title(ax,chr(67+k),f"{NAMES[x]} → {NAMES[y]}")
    fig.legend(handles=handles,loc="outside lower center",ncol=6,fontsize=8.8)
    save(fig,"archived_horizons",["draft_edges.csv"],6)


def claim_responses():
    effects=read("iteration_realized_damage_effects")
    data=read("iteration_realized_input")
    fig,axes=plt.subplots(2,2,figsize=(7.35,5.3),layout="constrained")
    for k,(first,last,color) in enumerate([(2011,2018,BLUE),(2019,2022,ORANGE)]):
        ax=axes[0,k]
        a=effects.loc[effects.specification.str.startswith(str(first))&effects.variable.eq("reported_flood_bundle")]
        a=a.set_index("outcome").loc[["claims","premium","ratio"]]
        y=np.arange(3)
        ax.hlines(y,a.province_low,a.province_high,color=GREY,lw=1.1)
        ax.hlines(y,a.block_low,a.block_high,color=color,lw=3.0)
        ax.scatter(a.estimate,y,color=color,s=25,zorder=3)
        ax.set_yticks(y,["Paid claims","Original premiums","Paid / written"]);ax.invert_yaxis()
        ax.axvline(0,color=GREY,lw=.8);ax.grid(axis="x",alpha=.14)
        ax.set_xlabel("Coefficient on log affected area");title(ax,chr(65+k),f"{first}–{last} · insurance accounts")
        sub=data.loc[data.period.between(first,last)].dropna(subset=["EHD","DRI","PCY","reported_flood_bundle","claims"])
        z,_,_=within(sub[["EHD","DRI","PCY","reported_flood_bundle","claims"]].to_numpy(),[sub.province_code,sub.period])
        x=z[:,3]-z[:,:3]@np.linalg.lstsq(z[:,:3],z[:,3],rcond=None)[0]
        response_=z[:,4]-z[:,:3]@np.linalg.lstsq(z[:,:3],z[:,4],rcond=None)[0]
        slope=(x@response_)/(x@x)
        np.testing.assert_allclose(slope,a.loc["claims","estimate"],atol=1e-9)
        assert len(sub)==a.loc["claims","n"]
        ax=axes[1,k]
        ax.scatter(x,response_,s=11,alpha=.24,c=color,edgecolors="none")
        b=pd.DataFrame({"x":x,"y":response_});b["bin"]=pd.qcut(x,6,duplicates="drop")
        means=b.groupby("bin",observed=True)[["x","y"]].mean()
        ax.scatter(means.x,means.y,color=color,s=35,edgecolor="white",lw=.7,zorder=4)
        ends=np.array([x.min(),x.max()]);ax.plot(ends,ends*slope,color=INK,lw=1.2)
        ax.axhline(0,color="#B4BFC7",lw=.6);ax.axvline(0,color="#B4BFC7",lw=.6)
        ax.set_xlabel("Residual log affected area");ax.set_ylabel("Residual log paid claims × 100")
        title(ax,chr(67+k),f"{first}–{last} · partial associations (n = {len(sub)})")
        ax.grid(alpha=.12)
    fig.legend(handles=[Line2D([],[],color=GREY,lw=1.1,label="Province interval"),
                        Line2D([],[],color=BLUE,lw=3,label="Time-block band"),
                        Line2D([],[],color=BLUE,marker="o",lw=0,label="Six area-quantile means"),
                        Line2D([],[],color=INK,lw=1.2,label="Fixed-effects slope")],
               loc="outside lower center",ncol=2,fontsize=8.7)
    save(fig,"iteration_claims",["iteration_realized_damage_effects.csv","iteration_realized_input.csv"],4)


def temporal_checks():
    timing=read("mechanism_timing_inference");hold=read("mechanism_holdout")
    keys=["water_share_lag","water_share","water_share_lead","drought_share_lag","drought_share","drought_share_lead"]
    rows=["Water: previous","Water: current","Water: next","Drought: previous","Drought: current","Drought: next"]
    fig,axes=plt.subplots(2,2,figsize=(7.35,5.3),layout="constrained")
    models=["Province training mean","Weather and prior premium","Weather premium and observed losses"]
    for k,(outcome,name) in enumerate([("grain_growth","Grain yield"),("claims_change","Paid claims")]):
        ax=axes[0,k];a=timing.loc[timing.outcome.eq(outcome)].set_index("term").loc[keys]
        for i,r in enumerate(a.itertuples()):
            color=BLUE if i<3 else ORANGE
            ax.plot([r.twoway_low,r.twoway_high],[i,i],color=color,lw=1.6)
            ax.scatter(r.estimate,i,c=color,s=23,zorder=3)
        ax.axvline(0,color=GREY,lw=.8);ax.axhline(2.5,color="#D9E0E4",lw=.7)
        ax.set_yticks(range(6),rows);ax.invert_yaxis();ax.grid(axis="x",alpha=.14)
        ax.set_xlabel("Coefficient / damage-share point")
        title(ax,chr(65+k),name+" · common-sample timing")
        ax=axes[1,k];a=hold.loc[hold.outcome.eq(outcome)].set_index("model").loc[models]
        for i,r in enumerate(a.itertuples()):
            ax.plot([r.MAE,r.RMSE],[i,i],color="#A2ADB5",lw=2)
            ax.scatter(r.MAE,i,marker="s",c=SKY,s=30,zorder=3)
            ax.scatter(r.RMSE,i,marker="o",c=BLUE,s=30,zorder=3)
            ax.text(r.MAE-.07,i+.20,f"{r.MAE:.3f}",ha="right",fontsize=8)
            ax.text(r.RMSE+.07,i-.10,f"{r.RMSE:.3f}",ha="left",fontsize=8)
        ax.set_yticks(range(3),["Training mean","Weather + premiums","+ Observed damage"]);ax.invert_yaxis()
        ax.set_ylim(2.5,-.5)
        ax.set_xlim(0,a.RMSE.max()*1.23);ax.grid(axis="x",alpha=.14)
        ax.set_xlabel("Holdout error (log-growth points)")
        title(ax,chr(67+k),name+" · 2018–2022 comparison")
    fig.legend(handles=[Line2D([],[],color=BLUE,marker="o",lw=0,label="RMSE"),
                        Line2D([],[],color=SKY,marker="s",lw=0,label="MAE")],loc="outside lower center",ncol=2)
    save(fig,"annual_validation",["mechanism_timing_inference.csv","mechanism_holdout.csv"],4)


def compact_tables():
    f=read("mechanism_sensitivity_complete")
    labels={"Baseline":"Baseline","Control prior log claims":"Prior claims control","25mm rain control":"Rain25 control",
            "CPC soil-water control":"Soil-water control","Damaged over30pct area":"Damaged share (30%)",
            "Log affected area":"Log affected area","Remove 2013 vintage":"Exclude 2013","First differences controls":"Change in affected share",
            "Presample agriculture interaction":"Presample agriculture interaction","April September weather":"Apr.–Sep. weather",
            "April September soil water":"Apr.–Sep. soil water","Yearbook total failure drought area":"Total-failure share (80%)",
            "Retain all source conflicts":"Include flagged source rows"}
    rows=[]
    for name,g in f.groupby("specification",sort=False):
        a=g.set_index("outcome");assert len(a)==2 and a.n.nunique()==1
        y,c=a.loc["grain_growth"],a.loc["claims_change"]
        rows.append([labels.get(name,name).replace("%",r"\%"),int(y.n),fmt(y.estimate,3),interval(y.block_low,y.block_high,3),
                     fmt(c.estimate,3),interval(c.block_low,c.block_high,3)])
    write_table("annual_robustness",["Specification",r"$n$","Yield","Yield band","Claims","Claims band"],"lrrrrr",[rows],
                "Annual loss-model sensitivity","tab:annual_robustness")
    for p in TABLES.glob("*.tex"):
        text=p.read_text(encoding="utf-8")
        text="\n".join(line for line in text.splitlines() if not line.startswith(r"\par\smallskip\parbox"))+"\n"
        def concise(match):
            caption=match.group(1).split(". ")[0].rstrip(".")
            assert len(caption.split())<=25,(p.name,caption)
            return r"\caption{"+caption+"}"
        text=re.sub(r"\\caption\{([^\n]*)\}",concise,text)
        p.write_text(text,encoding="utf-8")


def main():
    before={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for folder in [RESULTS,ROOT/"replication/public_data",ROOT/"replication/iteration_data",ROOT/"replication/mechanism_data"]
            for p in folder.rglob("*") if p.is_file()}
    for fn in [financial_series,simulations,quarterly_graphs,archived_graphs,mechanism_paths,archived_horizons,claim_responses,temporal_checks]:
        fn();print(fn.__name__+" rendered",flush=True)
    compact_tables()
    for name,h in before.items():assert sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    (ROOT/"visual_provenance.json").write_text(json.dumps({"figures":EXHIBITS,"unchanged_data_files":len(before),"font":"Times New Roman",
                                                        "palette":"Okabe–Ito","new_model_fits":0},indent=2),encoding="utf-8")


if __name__=="__main__":main()
