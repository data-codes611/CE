"""Give each evidence family a distinct chart form, using only frozen paper data."""
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, PathPatch, Polygon, Wedge
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

import visual_revision as V

ROOT=V.ROOT
R=V.RESULTS
TEAL="#267F79"
CORAL="#CE786D"
BLUE="#527F9D"
SKY="#96BFC4"
GOLD="#B7A165"
PURPLE="#9386AD"
GREY=V.GREY
INK=V.INK
LAYER=[TEAL]*4+[GOLD]*4+[CORAL]*4
read=V.read
title=V.title
AUDIT={}


def save(fig,name,sources,panels,kind):
    V.save(fig,name,sources,panels)
    V.EXHIBITS[-1]["primary_type"]=kind


def radial_labels(ax,angles,labels,radius):
    for a,label in zip(angles,labels):
        rotation=np.degrees(a)
        rotation=90-rotation
        left=a>np.pi
        if left: rotation+=180
        ax.text(a,radius,label,rotation=rotation,rotation_mode="anchor",ha="right" if left else "left",
                va="center",fontsize=7.8,clip_on=False)


def polar_frame(ax,rmax,ticks):
    ax.set_theta_zero_location("N");ax.set_theta_direction(-1)
    ax.set_xticks([]);ax.set_ylim(0,rmax*1.40)
    ticks=[x for x in ticks if x<rmax]
    ax.set_yticks(ticks,[f"{x:g}" for x in ticks],fontsize=7.5)
    ax.set_rlabel_position(75)
    ax.grid(axis="y",color="#D7E1E2",lw=.6)
    ax.spines["polar"].set_visible(False)


def financial_profiles():
    npl=pd.read_csv(ROOT/"replication/public_data/CBRC_NPL_Year_End_Benchmarks_2010_2017.csv")
    q=read("iteration_quarter_cells")
    names=read("public_npl_groups").set_index("province_code").province
    n=npl.pivot(index="province_code",columns="quarter",values="npl_ratio_percent").sort_index()
    periods=pd.period_range("2018Q1","2023Q4",freq="Q").astype(str)
    s=q.pivot(index="province_code",columns="quarter",values="SPR").sort_index().reindex(columns=periods)
    assert n.notna().sum().sum()==240 and s.notna().sum().sum()==527
    fig=plt.figure(figsize=(7.4,6.8),layout="constrained")
    gs=fig.add_gridspec(2,2,height_ratios=[1.5,1])
    ax=fig.add_subplot(gs[0,0],projection="polar")
    a=np.arange(len(n))*2*np.pi/len(n);width=2*np.pi/len(n)*.35
    ax.bar(a-width/2,n["2010Q4"],width=width,color=SKY,edgecolor="white",lw=.3)
    ax.bar(a+width/2,n["2017Q4"],width=width,color=TEAL,edgecolor="white",lw=.3)
    rmax=np.ceil(n[["2010Q4","2017Q4"]].max().max())
    polar_frame(ax,rmax,np.arange(1,rmax+1))
    radial_labels(ax,a,[names.loc[x].replace("Inner Mongolia","Inner Mong.") for x in n.index],rmax*1.10)
    title(ax,"A","Provincial NPL ratios (%)")
    ax.legend(handles=[Patch(facecolor=SKY,label="2010"),Patch(facecolor=TEAL,label="2017")],
              loc="lower center",bbox_to_anchor=(.5,-.23),ncol=2,fontsize=8.3)
    ax=fig.add_subplot(gs[0,1],projection="polar")
    means=s.mean(axis=1);counts=s.notna().sum(axis=1)
    a=np.arange(len(s))*2*np.pi/len(s);width=2*np.pi/len(s)*.78
    rmax=np.ceil(means.max()/100)*100
    ax.bar(a,means,width=width,color=BLUE,alpha=.9,edgecolor="white",lw=.5)
    for angle,count in zip(a,counts):
        ax.bar(angle,rmax*.055,bottom=rmax*1.04,width=width,color="#E1E7E9",edgecolor="none")
        fraction=count/24
        ax.bar(angle-width/2+width*fraction/2,rmax*.055,bottom=rmax*1.04,width=width*fraction,
               color=CORAL,edgecolor="none")
    polar_frame(ax,rmax,np.arange(200,rmax+1,200))
    radial_labels(ax,a,[names.loc[x].replace("Inner Mongolia","Inner Mong.") for x in s.index],rmax*1.15)
    title(ax,"B","Mean observed spread (bp)")
    ax.legend(handles=[Patch(facecolor=CORAL,label="Quarter coverage / 24")],loc="lower center",bbox_to_anchor=(.5,-.23),fontsize=8)
    for j,(frame,colour,letter,heading) in enumerate([(n,TEAL,"C","Bank dispersion"),(s,CORAL,"D","Market dispersion")]):
        ax=fig.add_subplot(gs[1,j]);x=np.arange(frame.shape[1]);qs=frame.quantile([.1,.25,.5,.75,.9])
        ax.fill_between(x,qs.loc[.1],qs.loc[.9],color=colour,alpha=.10)
        ax.fill_between(x,qs.loc[.25],qs.loc[.75],color=colour,alpha=.23)
        ax.plot(x,qs.loc[.5],color=colour,marker="o",ms=3,lw=1.6)
        step=1 if j==0 else 4
        ax.set_xticks(x[::step],[v[:4] for v in frame.columns[::step]],rotation=45 if j==0 else 0)
        ax.set_ylabel("NPL (%)" if j==0 else "Spread (bp)")
        ax.grid(axis="y",alpha=.16);title(ax,letter,heading)
        if j==0:
            ax.legend(handles=[Patch(facecolor=colour,alpha=.10,label="10–90%"),Patch(facecolor=colour,alpha=.23,label="25–75%"),
                               Line2D([],[],color=colour,label="Median")],ncol=2,fontsize=8,loc="upper left")
        else:
            twin=ax.twinx();twin.plot(x,frame.notna().sum(axis=0),color=GREY,ls=":",lw=1)
            twin.set_ylim(0,32);twin.set_ylabel("Provinces",fontsize=8);twin.tick_params(labelsize=8)
    AUDIT["financial_cells"]={"bank":240,"spread":527,"spread_provinces":len(s),"outer_ring_denominator":24}
    save(fig,"public_financial_series",["CBRC_NPL_Year_End_Benchmarks_2010_2017.csv","iteration_quarter_cells.csv","public_npl_groups.csv"],4,"radial provincial profiles")


def rainclouds():
    f=read("monte_carlo");stages=["0","1","2","3"]
    stage_names=["Stack","Valid lags","Effects","Factors"]
    fig,axes=plt.subplots(2,2,figsize=(7.4,6.2),height_ratios=[1.35,1],layout="constrained")
    rng=np.random.default_rng(20261205)
    for ax,metric,letter,heading in [(axes[0,0],"f1","A","Directed edge recovery"),(axes[0,1],"shapley_mae","B","Path attribution error")]:
        labels=[]
        for k,stage in enumerate(stages):
            for j,(case,colour,short) in enumerate([("baseline",TEAL,"Base"),("factor",CORAL,"Factor")]):
                y=k*2+j;vals=f.loc[f.scenario.eq(case)&f.stage.astype(str).eq(stage),metric].to_numpy()
                assert len(vals)==60 and np.isfinite(vals).all() and np.ptp(vals)>0
                grid=np.linspace(vals.min(),vals.max(),180);density=gaussian_kde(vals)(grid)
                density=.32*density/density.max()
                ax.fill_between(grid,y-.05,y-.05-density,color=colour,alpha=.40,lw=.7,edgecolor=colour)
                ax.scatter(vals,y+.17+rng.uniform(-.065,.065,len(vals)),s=6,c=colour,alpha=.40,edgecolors="none")
                ax.boxplot([vals],vert=False,positions=[y+.015],widths=.10,showfliers=False,patch_artist=True,
                           boxprops={"facecolor":"white","edgecolor":colour,"linewidth":.8},
                           medianprops={"color":INK,"linewidth":1.1},whiskerprops={"color":colour,"linewidth":.7},
                           capprops={"color":colour,"linewidth":.7})
                ax.scatter(vals.mean(),y+.015,marker="D",s=15,c=colour,zorder=4)
                labels.append(stage_names[k]+" · "+short)
        ax.set_yticks(range(8),labels,fontsize=8.3);ax.set_ylim(7.55,-.65)
        ax.set_xlabel("Directed F1" if metric=="f1" else "Shapley MAE")
        ax.grid(axis="x",alpha=.13);title(ax,letter,heading)
    ax=axes[1,0];route_colours=["#DFE5E6",SKY,BLUE,TEAL]
    for case,offset in [("baseline",-.18),("factor",.18)]:
        bottom=np.zeros(4)
        for k,colour in enumerate(route_colours):
            rates=[]
            for stage in stages:
                v=f.loc[f.scenario.eq(case)&f.stage.astype(str).eq(stage),"core_paths"].to_numpy()*3
                np.testing.assert_allclose(v,np.round(v),atol=1e-7)
                rates.append(np.mean(np.round(v)==k))
            ax.bar(np.arange(4)+offset,rates,bottom=bottom,width=.31,color=colour,edgecolor="white",lw=.5)
            bottom+=rates
        np.testing.assert_allclose(bottom,1)
    ax.set_xticks(range(4),stage_names);ax.set_ylabel("Share of replications");ax.set_ylim(0,1.025)
    title(ax,"C","Complete routes recovered")
    ax=axes[1,1];cases=["baseline","factor","short","long","weak","dense","heavy","nonlinear"]
    a=f.loc[f.stage.astype(str).eq("3")].groupby("scenario")[["f1","core_paths"]].mean().loc[cases]
    labels=["Baseline","Strong factor","Short panel","Long panel","Weak links","Dense graph","Heavy tails","Nonlinear"]
    for y,row in enumerate(a.itertuples()):
        ax.plot([row.f1,row.core_paths],[y,y],color="#CBD5D8",lw=1)
        ax.scatter(row.f1,y,c=TEAL,s=25,zorder=3);ax.scatter(row.core_paths,y,c=CORAL,s=25,zorder=3)
    ax.set_yticks(range(8),labels,fontsize=8.5);ax.set_ylim(8.6,-.55);ax.set_xlim(.35,.97)
    ax.set_xlabel("Mean recovery score");ax.grid(axis="x",alpha=.13);title(ax,"D","Stress-design contrasts")
    ax.legend(handles=[Line2D([],[],marker="o",color=TEAL,lw=0,label="Directed F1"),Line2D([],[],marker="o",color=CORAL,lw=0,label="Route recall")],
              fontsize=8,loc="lower center",ncol=2)
    fig.legend(handles=[Patch(facecolor=c,label=f"{i} route"+("s" if i!=1 else "")) for i,c in enumerate(route_colours)],
               loc="outside lower center",ncol=4,fontsize=8.5)
    AUDIT["rainclouds"]={"replications_per_cloud":60,"clouds_per_metric":8,"metrics":["f1","shapley_mae"],"synthesized_samples":0}
    save(fig,"sim_ablation",["monte_carlo.csv"],4,"raincloud replication distributions")


def temporal_network(ax,edges,weight,letter,heading):
    selected=edges.loc[edges.selected]
    nodes=list(V.NODES);xs=[.1,.95,1.8]
    active={(0,r.target) for r in selected.itertuples()}|{(r.lag,r.source) for r in selected.itertuples()}
    for t in range(3):
        lag=2-t
        ax.text(xs[t],6.0,["t − 2","t − 1","t"][t],ha="center",fontsize=9,color=GREY)
        for i,node in enumerate(nodes):
            color=TEAL if i<4 else GOLD if i==4 else CORAL
            on=(lag,node) in active
            ax.scatter(xs[t],5-i,s=390,c=color if on else "#EEF2F2",alpha=.28 if on else 1,
                       edgecolor=color if on else "#D9E0E2",lw=.8,zorder=3)
            ax.text(xs[t],5-i,node,ha="center",va="center",fontsize=8.1,zorder=4)
    for k,r in enumerate(selected.itertuples()):
        x=xs[2-r.lag];ys=5-nodes.index(r.source);yt=5-nodes.index(r.target)
        v=getattr(r,weight);color=TEAL if v>0 else CORAL
        if r.lag==0:
            direction=1 if yt>ys else -1
            points=[(x+.12,ys+.10*direction),(x+.82,ys+.12*direction),(x+.82,yt-.12*direction),(x+.12,yt-.10*direction)]
        elif r.lag==2 and r.source==r.target:
            bend=.68 if ys>2.5 else -.68
            points=[(x+.13,ys),(x+.55,ys+bend),(xs[2]-.55,yt+bend),(xs[2]-.14,yt)]
        else:
            points=[(x+.13,ys),(x+.45,ys),(xs[2]-.45,yt),(xs[2]-.14,yt)]
        path=PlotPath(points,[PlotPath.MOVETO,PlotPath.CURVE4,PlotPath.CURVE4,PlotPath.CURVE4])
        arrow=FancyArrowPatch(path=path,arrowstyle="-|>",mutation_scale=9,linewidth=.8+2.3*abs(v),
                              color=color,linestyle="-" if r.frequency>.75 else (0,(3,2)),alpha=.88,zorder=2)
        ax.add_patch(arrow)
        label_positions={("SPR","EHD"):.45,("DRI","FLD"):.66,("FLD","AGR"):.70,("EHD","SPR"):.32}
        u=label_positions.get((r.source,r.target),.57) if r.lag==2 else .57 if r.lag else .5
        p=np.array(points);where=(1-u)**3*p[0]+3*(1-u)**2*u*p[1]+3*(1-u)*u*u*p[2]+u**3*p[3]
        dy=-.15 if r.lag==2 and r.source==r.target=="SPR" else .15
        ax.text(where[0],where[1]+dy,f"{v:+.2f}",ha="center",va="center",fontsize=8.1,color=color,
                bbox={"facecolor":"white","alpha":.85,"edgecolor":"none","pad":.25},zorder=5)
    ax.set_xlim(-.2,2.82);ax.set_ylim(-.95,6.25);ax.axis("off");title(ax,letter,heading)


def quarterly_networks():
    fig=plt.figure(figsize=(7.4,5.65),layout="constrained");gs=fig.add_gridspec(2,2,height_ratios=[1.9,1])
    temporal_network(fig.add_subplot(gs[0,0]),read("public_lgfv_edges"),"weight","A","Balanced comparison")
    temporal_network(fig.add_subplot(gs[0,1]),read("iteration_graph_edges_quarter"),"standardized_weight","B","Observed-cell graph")
    ax=fig.add_subplot(gs[1,:]);labels=["Issue amount","Equal bond-month","All three months"]
    keys=["quarter","quarter_equal","quarter_3months"]
    for j,(lag,colour) in enumerate([(1,TEAL),(2,CORAL)]):
        rates=[]
        for key in keys:
            q=read("iteration_graph_edges_"+key)
            row=q.loc[q.source.eq("SPR")&q.target.eq("SPR")&q.lag.eq(lag)].iloc[0]
            rates.append(row.frequency*100)
        y=np.arange(3)+(j-.5)*.24
        ax.barh(y,rates,height=.21,color=colour,alpha=.8,label=f"Spread lag {lag}")
        for yy,v in zip(y,rates):ax.text(v+1,yy,f"{v:.1f}%",va="center",fontsize=8.8)
    ax.axvspan(75,105,color=TEAL,alpha=.06);ax.axvline(75,color=GREY,ls="--",lw=1)
    ax.set_yticks(range(3),labels);ax.invert_yaxis();ax.set_xlim(0,108)
    ax.set_xlabel("Directed-edge inclusion (%)")
    title(ax,"C","Spread persistence across coverage rules")
    fig.legend(handles=[Line2D([],[],color=TEAL,label="Positive weight"),Line2D([],[],color=CORAL,label="Negative weight"),
                        Line2D([],[],color=GREY,ls="--",label="Frequency ≤ 0.75"),Patch(facecolor=TEAL,label="Spread lag 1"),
                        Patch(facecolor=CORAL,label="Spread lag 2")],loc="outside lower center",ncol=3,fontsize=8.5)
    save(fig,"public_heatmaps",["public_lgfv_edges.csv","iteration_graph_edges_quarter.csv","iteration_graph_edges_quarter_equal.csv",
                               "iteration_graph_edges_quarter_3months.csv"],3,"time-expanded directed networks")


def chord_slots(pos,neg):
    n=len(pos);centers=np.pi/2-np.arange(n)*2*np.pi/n;span=2*np.pi/n-.055
    starts=centers-span/2;cursor=starts.copy()
    strength=(pos+neg).sum(0)+(pos+neg).sum(1)
    unit=span/strength.max()
    rows=[]
    for sign,a in [(1,pos),(-1,neg)]:
        for y,x in np.argwhere(a>0):
            value=a[y,x];s1=cursor[x];s2=s1+value*unit;cursor[x]=s2
            t1=cursor[y];t2=t1+value*unit;cursor[y]=t2
            rows.append((sign,int(x),int(y),float(value),s1,s2,t1,t2))
    assert (cursor<=starts+span+1e-10).all()
    np.testing.assert_allclose(sum(r[3] for r in rows),pos.sum()+neg.sum())
    for r in rows:
        np.testing.assert_allclose((r[5]-r[4])/unit,r[3])
        np.testing.assert_allclose((r[7]-r[6])/unit,r[3])
    return centers,starts,span,rows


def point(angle,r=1.):return np.array([np.cos(angle),np.sin(angle)])*r


def draw_chord(ax,sign,centers,starts,span,rows,letter):
    color=TEAL if sign>0 else CORAL
    for i,name in enumerate(V.NAMES):
        ax.add_patch(Wedge((0,0),1.075,np.degrees(starts[i]),np.degrees(starts[i]+span),width=.075,facecolor=LAYER[i],edgecolor="white",lw=.8,alpha=.70))
        p=point(centers[i],1.20)
        ax.text(*p,name,ha="center",va="center",fontsize=9,color=INK)
    for entry in sorted([r for r in rows if r[0]==sign],key=lambda r:r[3],reverse=True):
        _,x,y,w,a1,a2,b1,b2=entry
        aa=np.linspace(a1,a2,5);bb=np.linspace(b1,b2,5)
        verts=[point(aa[0])];codes=[PlotPath.MOVETO]
        for a in aa[1:]:verts.append(point(a));codes.append(PlotPath.LINETO)
        verts.extend([point(a2,.20),point(b1,.20),point(b1)]);codes.extend([PlotPath.CURVE4]*3)
        for b in bb[1:]:verts.append(point(b));codes.append(PlotPath.LINETO)
        verts.extend([point(b2,.20),point(a1,.20),point(a1)]);codes.extend([PlotPath.CURVE4]*3)
        verts.append(verts[0]);codes.append(PlotPath.CLOSEPOLY)
        ax.add_patch(PathPatch(PlotPath(verts,codes),facecolor=color,edgecolor=color,lw=.35,alpha=.32))
        mid=(b1+b2)/2;tip=point(mid,.995);base=point(mid,.91);tangent=point(mid+np.pi/2)
        half=min(.055,(b2-b1)*.42)
        ax.add_patch(Polygon([tip,base+tangent*half,base-tangent*half],facecolor=color,edgecolor="white",lw=.35,alpha=.95))
    ax.set_aspect("equal");ax.set_xlim(-1.32,1.32);ax.set_ylim(-1.29,1.29);ax.axis("off")
    title(ax,letter,"Positive archived weights" if sign>0 else "Negative archived weights")


def archived_chords():
    w,_=V.read_edges();pos=np.maximum(w,0).sum(0);neg=-np.minimum(w,0).sum(0)
    np.testing.assert_allclose(pos.sum()+neg.sum(),abs(w).sum())
    centers,starts,span,rows=chord_slots(pos,neg)
    fig=plt.figure(figsize=(7.4,5.75),layout="constrained");gs=fig.add_gridspec(2,2,height_ratios=[1.7,1])
    for j,sign in enumerate([1,-1]):draw_chord(fig.add_subplot(gs[0,j]),sign,centers,starts,span,rows,chr(65+j))
    ax=fig.add_subplot(gs[1,:]);p=V.allocate(w,8)
    a=np.array([np.sign(p[:-1,y,x])*V.shares(p)[:,y,x]*100 for x,y in V.PAIRS])
    np.testing.assert_allclose(abs(a).sum(1),100)
    colors=[TEAL,CORAL,BLUE,GOLD,GREY]
    for i,row in enumerate(a):
        left=0.;right=0.
        for j,value in enumerate(row):
            base=right if value>=0 else left
            ax.barh(i,value,left=base,height=.56,color=colors[j],alpha=.85,edgecolor="white",lw=.5)
            if value>=0:right+=value
            else:left+=value
            if abs(value)>7:ax.text(base+value/2,i,f"{value:+.1f}%",ha="center",va="center",fontsize=8.8,color="white")
    ax.set_yticks(range(4),[f"{V.NAMES[x]} → {V.NAMES[y]}" for x,y in V.PAIRS]);ax.invert_yaxis()
    ax.axvline(0,color=GREY,lw=.8);ax.set_xlim(-103,105)
    ax.set_xlabel("Signed share of absolute allocation mass (%)");ax.grid(axis="x",alpha=.12)
    title(ax,"C","Mediator composition at H = 8")
    fig.legend(handles=[Patch(facecolor=c,label=n) for c,n in zip(colors,["Agriculture","Energy","Labor","Fiscal","Bypass"])],
               loc="outside lower center",ncol=5,fontsize=8.5)
    AUDIT["chords"]={"printed_edges":int(np.count_nonzero(w)),"positive_abs_mass":float(pos.sum()),"negative_abs_mass":float(neg.sum()),
                     "ribbons":len(rows),"width_scale":"common coefficient magnitude","direction":"arrowheads at target sectors"}
    save(fig,"archived_heatmaps",["draft_edges.csv"],3,"directed signed chord ribbons")


def waterfall(ax,sub,letter,name):
    v=sub.loc[["water_share","drought_share","bypass"],"estimate"].to_numpy();total=sub.loc["total","estimate"]
    np.testing.assert_allclose(v.sum(),total,atol=1e-9)
    level=0.
    for j,value in enumerate(v):
        ax.bar(j,value,bottom=level,color=TEAL if value>=0 else CORAL,width=.65)
        end=level+value
        if abs(value)>.55:ax.text(j,level+value/2,f"{value:+.2f}",ha="center",va="center",color="white",fontsize=9)
        else:ax.text(j,end+(.12 if value>=0 else -.12),f"{value:+.2f}",ha="center",va="bottom" if value>=0 else "top",fontsize=9)
        ax.plot([j+.325,j+.675],[end,end],color=GREY,lw=.8);level=end
    ax.bar(3,total,color=INK,width=.65);ax.text(3,total/2,f"{total:+.2f}",ha="center",va="center",color="white",fontsize=9)
    endpoints=np.r_[0,np.cumsum(v),total];span=np.ptp(endpoints)
    ax.set_ylim(endpoints.min()-.20*span,endpoints.max()+.18*span)
    ax.set_xticks(range(4),["Water","Drought","Bypass","Total"])
    ax.axhline(0,color=GREY,lw=.8);ax.set_ylabel("Log-growth points / dryness unit");ax.grid(axis="y",alpha=.12)
    title(ax,letter,name+" · dryness decomposition")


def signed_components():
    f=read("mechanism_fixed_paths");f=f.loc[f.circular]
    fig=plt.figure(figsize=(7.4,5.6),layout="constrained");gs=fig.add_gridspec(2,2,height_ratios=[1,1.1])
    for j,(target,name) in enumerate([("grain_growth","Grain yield"),("claims_change","Paid claims")]):
        sub=f.loc[f.target.eq(target)&f.source.eq("DRI")].set_index("part")
        waterfall(fig.add_subplot(gs[0,j]),sub,chr(65+j),name)
    ax=fig.add_subplot(gs[1,:]);coords=[]
    colors={"EHD":GOLD,"RAIN":BLUE,"DRI":TEAL,"PCY":PURPLE}
    for target,marker,short in [("grain_growth","o","yield"),("claims_change","^","claims")]:
        for source in ["EHD","RAIN","DRI","PCY"]:
            sub=f.loc[f.target.eq(target)&f.source.eq(source)].set_index("part")
            x=sub.loc["drought_share","estimate"];y=sub.loc[["water_share","bypass"],"estimate"].sum()
            np.testing.assert_allclose(x+y,sub.loc["total","estimate"],atol=1e-9)
            ax.scatter(x,y,color=colors[source],marker=marker,s=50,edgecolor="white",lw=.7,zorder=3)
            coords.append((source,short,float(x),float(y)))
    shifts={('EHD','yield'):(8,-16),('EHD','claims'):(8,8),('RAIN','yield'):(-63,-15),('RAIN','claims'):(-64,9),
            ('DRI','yield'):(8,8),('DRI','claims'):(-65,-16),('PCY','yield'):(-70,7),('PCY','claims'):(-69,-16)}
    for source,short,x,y in coords:
        ax.annotate(source+" · "+short,(x,y),xytext=shifts[(source,short)],textcoords="offset points",fontsize=8.5,
                    arrowprops={"arrowstyle":"-","color":"#B2BEC3","lw":.5})
    xs=np.array([r[2] for r in coords]);ys=np.array([r[3] for r in coords])
    xx=np.array([xs.min()-.5,xs.max()+.5]);ax.plot(xx,-xx,color=GREY,lw=1,ls="--")
    ax.axhline(0,color="#CED9DD",lw=.7);ax.axvline(0,color="#CED9DD",lw=.7)
    ax.set_xlim(*xx);ax.set_ylim(ys.min()-.55,ys.max()+.55)
    ax.set_xlabel("Drought-damage component / source unit");ax.set_ylabel("Other signed components / source unit")
    ax.grid(alpha=.1);title(ax,"C","Component balance across weather sources")
    ax.legend(handles=[Line2D([],[],marker="o",lw=0,color=INK,label="Yield"),Line2D([],[],marker="^",lw=0,color=INK,label="Claims"),
                       Line2D([],[],ls="--",color=GREY,label="Zero net association")],loc="lower left",ncol=3,fontsize=8.5)
    AUDIT["component_plane"]={"points":len(coords),"identity":"drought component + other components = total"}
    save(fig,"mechanism_paths",["mechanism_fixed_paths.csv"],3,"signed waterfalls and cancellation plane")


def horizon_composition():
    w,_=V.read_edges();theta=V.response(w,8);parts=np.array([V.allocate(w,h) for h in range(9)])
    fig,axes=plt.subplots(2,2,figsize=(7.4,5.85),layout="constrained")
    ax=axes[0,0];values=np.array([theta[:,y,x] for x,y in V.PAIRS]);limit=abs(values).max()
    for i,row in enumerate(values):
        for h,value in enumerate(row):
            if abs(value)>1e-10:
                size=250*abs(value)/limit
                ax.scatter(h,i,s=size,c=TEAL if value>0 else CORAL,alpha=.65,edgecolors="white",lw=.5)
                ax.text(h,i,f"{value:.3f}",ha="center",va="center",fontsize=7.2,color=INK)
            else:ax.scatter(h,i,s=7,color="#DCE4E5")
    ax.set_yticks(range(4),[f"{V.NAMES[x]} → {V.NAMES[y]}" for x,y in V.PAIRS],fontsize=8.5)
    ax.set_xticks(range(9));ax.set_xlim(-.55,8.55);ax.set_ylim(3.6,-.6);ax.grid(alpha=.10)
    ax.set_xlabel("Endpoint horizon (quarters)");title(ax,"A","Response timing")
    ax=axes[0,1];lag_colors=[SKY,BLUE,PURPLE]
    for i,(x,y) in enumerate(V.PAIRS):
        increments=theta[:3,y,x]
        np.testing.assert_allclose(increments.sum(),theta[:,y,x].sum(),atol=1e-10)
        left=0.;right=0.
        for h,value in enumerate(increments):
            base=right if value>=0 else left
            ax.barh(i,value,left=base,height=.55,color=lag_colors[h],edgecolor="white",lw=.5)
            if value>=0:right+=value
            else:left+=value
        total=increments.sum();ax.text(right+.004 if total>=0 else left-.004,i,f"{total:+.3f}",va="center",ha="left" if total>=0 else "right",fontsize=8.5)
    ax.set_yticks(range(4),[f"{V.NAMES[x]} → {V.NAMES[y]}" for x,y in V.PAIRS],fontsize=8.5)
    ax.set_ylim(3.6,-1.25);ax.set_xlim(-.065,.17);ax.axvline(0,color=GREY,lw=.7)
    ax.set_xlabel("Cumulative signed sum at H = 8");title(ax,"B","Endpoint arrivals")
    ax.legend(handles=[Patch(facecolor=c,label=f"Quarter {h}") for h,c in enumerate(lag_colors)],loc="upper left",ncol=3,fontsize=7.9,
              frameon=True,facecolor="white",edgecolor="none",framealpha=1)
    colors=[TEAL,CORAL,BLUE,GOLD,GREY]
    for ax,(x,y),letter in zip(axes[1],[(0,8),(0,11)],["C","D"]):
        positive=np.zeros(9);negative=np.zeros(9)
        for j,color in enumerate(colors):
            v=parts[:,j,y,x];up=np.maximum(v,0);down=np.minimum(v,0)
            ax.fill_between(range(9),positive,positive+up,color=color,alpha=.70,lw=.5,edgecolor="white")
            ax.fill_between(range(9),negative,negative+down,color=color,alpha=.70,lw=.5,edgecolor="white")
            positive+=up;negative+=down
        np.testing.assert_allclose(positive+negative,parts[:,-1,y,x],atol=1e-10)
        ax.plot(range(9),parts[:,-1,y,x],color=INK,ls="--",marker="o",lw=1.4,ms=3)
        ax.axhline(0,color=GREY,lw=.7);ax.set_xticks([0,1,2,4,6,8]);ax.grid(axis="y",alpha=.12)
        ax.set_xlabel("Horizon (quarters)");ax.set_ylabel("Cumulative signed allocation")
        title(ax,letter,f"{V.NAMES[x]} → {V.NAMES[y]}")
    fig.legend(handles=[Patch(facecolor=c,label=n) for c,n in zip(colors,["AGR","ENG","LBR","GOV","Bypass"])]+[Line2D([],[],color=INK,ls="--",label="Total")],
               loc="outside lower center",ncol=6,fontsize=8.5)
    AUDIT["response_timing"]={"later_endpoint_max_abs":float(abs(values[:,3:]).max()),"arrivals_reproduce_H8":True}
    save(fig,"archived_horizons",["draft_edges.csv"],4,"horizon bubbles and signed area composition")


def marginal_associations():
    f=read("iteration_realized_input");effects=read("iteration_realized_damage_effects")
    fig=plt.figure(figsize=(7.4,4.4),layout="constrained");outer=fig.add_gridspec(1,2)
    sizes=[]
    for k,(first,last,colour) in enumerate([(2011,2018,TEAL),(2019,2022,CORAL)]):
        sub=f.loc[f.period.between(first,last)].dropna(subset=["EHD","DRI","PCY","reported_flood_bundle","claims"])
        z,_,_=V.within(sub[["EHD","DRI","PCY","reported_flood_bundle","claims"]].to_numpy(),[sub.province_code,sub.period])
        x=z[:,3]-z[:,:3]@np.linalg.lstsq(z[:,:3],z[:,3],rcond=None)[0]
        y=z[:,4]-z[:,:3]@np.linalg.lstsq(z[:,:3],z[:,4],rcond=None)[0]
        slope=(x@y)/(x@x)
        expected=effects.loc[effects.specification.str.startswith(str(first))&effects.variable.eq("reported_flood_bundle")&effects.outcome.eq("claims")].iloc[0]
        np.testing.assert_allclose(slope,expected.estimate,atol=1e-9);assert len(sub)==expected.n
        gs=outer[k].subgridspec(2,2,height_ratios=[.85,3.2],width_ratios=[3.2,.8],hspace=.025,wspace=.025)
        ax=fig.add_subplot(gs[1,0]);top=fig.add_subplot(gs[0,0],sharex=ax);right=fig.add_subplot(gs[1,1],sharey=ax)
        ax.scatter(x,y,s=12,c=colour,alpha=.37,edgecolors="none")
        xg=np.linspace(x.min(),x.max(),90);yg=np.linspace(y.min(),y.max(),90)
        xx,yy=np.meshgrid(xg,yg);density=gaussian_kde(np.vstack([x,y]))(np.vstack([xx.ravel(),yy.ravel()])).reshape(xx.shape)
        ax.contour(xx,yy,density,levels=density.max()*np.array([.15,.40,.75]),colors=[colour],alpha=.45,linewidths=.7)
        bins=pd.DataFrame({"x":x,"y":y});bins["q"]=pd.qcut(x,6,duplicates="drop")
        means=bins.groupby("q",observed=True)[["x","y"]].mean()
        ax.scatter(means.x,means.y,s=36,color=colour,edgecolor="white",lw=.8,zorder=4)
        ax.plot(xg,xg*slope,color=INK,lw=1.3)
        ax.axhline(0,color="#D4DDDF",lw=.6);ax.axvline(0,color="#D4DDDF",lw=.6);ax.grid(alpha=.10)
        ax.set_xlabel("Residual log affected area");ax.set_ylabel("Residual log claims × 100")
        ax.text(.04,.96,f"β = {slope:.2f}",transform=ax.transAxes,ha="left",va="top",fontsize=9,
                bbox={"facecolor":"white","edgecolor":"none","alpha":.8,"pad":1})
        dx=gaussian_kde(x)(xg);dy=gaussian_kde(y)(yg)
        top.fill_between(xg,0,dx,color=colour,alpha=.28);top.plot(xg,dx,color=colour,lw=1)
        top.plot(x,np.zeros(len(x)),"|",color=colour,ms=3,alpha=.2)
        right.fill_betweenx(yg,0,dy,color=colour,alpha=.28);right.plot(dy,yg,color=colour,lw=1)
        right.plot(np.zeros(len(y)),y,"_",color=colour,ms=3,alpha=.2)
        top.axis("off");right.axis("off")
        xpad=np.ptp(x)*.06;ypad=np.ptp(y)*.06
        ax.set_xlim(x.min()-xpad,x.max()+xpad);ax.set_ylim(y.min()-ypad,y.max()+ypad)
        assert ax.get_xlim()[0]<x.min()<x.max()<ax.get_xlim()[1]
        assert ax.get_ylim()[0]<y.min()<y.max()<ax.get_ylim()[1]
        title(top,chr(65+k),f"{first}–{last} · n = {len(sub)}")
        sizes.append({"years":[first,last],"n":len(sub),"slope":float(slope)})
    fig.legend(handles=[Line2D([],[],marker="o",color=GREY,lw=0,label="Province-years"),Line2D([],[],marker="o",color=TEAL,lw=0,label="Six bin means"),
                        Line2D([],[],color=INK,label="Fixed-effects slope"),Line2D([],[],color=TEAL,alpha=.5,label="Kernel density")],
               loc="outside lower center",ncol=4,fontsize=8.3)
    AUDIT["marginal_associations"]={"cohorts":sizes,"data_range_margin_fraction":.06,
                                  "density_contours":"0.15, 0.40, 0.75 of peak kernel density; not confidence levels"}
    save(fig,"iteration_claims",["iteration_realized_input.csv","iteration_realized_damage_effects.csv"],6,"joint scatter with marginal densities")


def validation_profiles():
    timing=read("mechanism_timing_inference");hold=read("mechanism_holdout")
    fig,axes=plt.subplots(2,2,figsize=(7.4,5.35),layout="constrained")
    for k,(outcome,name) in enumerate([("grain_growth","Grain yield"),("claims_change","Paid claims")]):
        ax=axes[0,k]
        for hazard,colour,label in [("water_share",BLUE,"Water"),("drought_share",CORAL,"Drought")]:
            keys=[hazard+"_lag",hazard,hazard+"_lead"]
            a=timing.loc[timing.outcome.eq(outcome)].set_index("term").loc[keys]
            ax.errorbar([-1,0,1],a.estimate,yerr=np.vstack([a.estimate-a.twoway_low,a.twoway_high-a.estimate]),
                        color=colour,marker="o",ms=4,lw=1.2,capsize=3,label=label)
        ax.axhline(0,color=GREY,lw=.8);ax.set_xticks([-1,0,1],["Previous","Current","Next"])
        ax.set_xlim(-1.25,1.25);ax.set_ylabel("Coefficient / damage-share point");ax.grid(axis="y",alpha=.14)
        title(ax,chr(65+k),name+" · timing profile")
        ax=axes[1,k];a=hold.loc[hold.outcome.eq(outcome)].set_index("model")
        models=["Weather and prior premium","Weather premium and observed losses"]
        for j,(metric,colour) in enumerate([("RMSE",TEAL),("MAE",GOLD)]):
            baseline=a.loc["Province training mean",metric]
            values=100*(a.loc[models,metric].to_numpy()/baseline-1)
            ax.barh(np.arange(2)+(j-.5)*.24,values,height=.21,color=colour,alpha=.85,label=metric)
            for i,value in enumerate(values):
                ax.text(value+.25 if value>=0 else value/2,i+(j-.5)*.24,f"{value:+.1f}%",ha="left" if value>=0 else "center",va="center",fontsize=8.8,
                        color=INK if value>=0 else "white")
        ax.set_yticks(range(2),["Weather + premiums","+ Observed damage"]);ax.invert_yaxis()
        ax.axvline(0,color=GREY,lw=.8);ax.grid(axis="x",alpha=.12)
        ax.margins(x=.30);ax.set_xlabel("Error change vs training mean (%)")
        title(ax,chr(67+k),name+" · later-period errors")
    fig.legend(handles=[Line2D([],[],color=BLUE,marker="o",label="Water (A–B)"),Line2D([],[],color=CORAL,marker="o",label="Drought (A–B)"),
                        Patch(facecolor=TEAL,label="RMSE (C–D)"),Patch(facecolor=GOLD,label="MAE (C–D)")],loc="outside lower center",ncol=4,fontsize=8.5)
    save(fig,"annual_validation",["mechanism_timing_inference.csv","mechanism_holdout.csv"],4,"lead-lag profiles and relative error contrasts")


def main():
    protected={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
               for name in ["results","public_data","iteration_data","mechanism_data"]
               for p in (ROOT/"replication"/name).rglob("*") if p.is_file()}
    V.EXHIBITS.clear()
    for fn in [financial_profiles,rainclouds,quarterly_networks,archived_chords,signed_components,horizon_composition,marginal_associations,validation_profiles]:
        fn();print(fn.__name__+" rendered",flush=True)
    V.compact_tables()
    assert len({f["primary_type"] for f in V.EXHIBITS})==8
    for name,h in protected.items():assert sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    (ROOT/"visual_provenance.json").write_text(json.dumps({"figures":V.EXHIBITS,"unchanged_data_files":len(protected),
                                                         "font":"Times New Roman","palette":"muted teal, coral and blue",
                                                         "new_model_fits":0,"audits":AUDIT},indent=2),encoding="utf-8")


if __name__=="__main__":main()
