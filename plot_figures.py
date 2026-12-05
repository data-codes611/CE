"""Apply the supplied palette and the user's panel selection to frozen v7/v8 results."""
from hashlib import sha256
import json
import csv
import io
import zipfile

import matplotlib.colors as mc
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import findfont
from matplotlib.text import Text
import numpy as np

import visual_styles_v8 as S
import visual_revision as V

ROOT=V.ROOT
PALETTE=["#fb6a4b","#fcbca1","#fdbb84","#9fcbe2","#bbbbdc",
         "#9e9bc7","#4292c7","#acde8b","#015932","#cdcdcd"]
BLACK="#000000"
WHITE="#ffffff"
RECORDS=[]
ACTIVE={}


def configure():
    findfont("Times New Roman",fallback_to_default=False)
    S.TEAL=PALETTE[8];S.CORAL=PALETTE[0];S.BLUE=PALETTE[6];S.SKY=PALETTE[3]
    S.GOLD=PALETTE[2];S.PURPLE=PALETTE[5];S.GREY=PALETTE[9];S.INK=BLACK
    S.LAYER=[PALETTE[8]]*4+[PALETTE[2]]*4+[PALETTE[0]]*4
    V.BLUE=PALETTE[6];V.ORANGE=PALETTE[0];V.GREEN=PALETTE[8];V.SKY=PALETTE[3]
    V.INK=BLACK;V.GREY=PALETTE[9]
    V.SIGNED=mc.LinearSegmentedColormap.from_list("signed_v9",[PALETTE[0],WHITE,PALETTE[6]])
    V.POSITIVE=mc.LinearSegmentedColormap.from_list("level_v9",[WHITE,PALETTE[3],PALETTE[6],PALETTE[8]])
    plt.rcParams.update({"font.family":"Times New Roman","font.serif":["Times New Roman"],
        "text.color":BLACK,"axes.labelcolor":BLACK,"xtick.color":BLACK,"ytick.color":BLACK,
        "mathtext.fontset":"custom","mathtext.rm":"Times New Roman","mathtext.it":"Times New Roman:italic",
        "mathtext.bf":"Times New Roman:bold","pdf.fonttype":42})


def palette_colour(value):
    rgba=np.atleast_2d(mc.to_rgba_array(value)).copy()
    if not len(rgba):return rgba
    choices=np.array([mc.to_rgb(c) for c in [BLACK,WHITE,*PALETTE]])
    distances=((rgba[:,:3,None]-choices.T[None,:,:])**2).sum(axis=1)
    rgba[:,:3]=choices[distances.argmin(axis=1)]
    return rgba


def style(fig):
    for artist in fig.findobj():
        if isinstance(artist,Text):
            artist.set_color(BLACK);artist.set_alpha(1);artist.set_fontfamily("Times New Roman")
            if artist.get_text():artist.set_bbox({"facecolor":WHITE,"edgecolor":"none","alpha":1,"pad":.45})
            box=artist.get_bbox_patch()
            if box is not None:box.set_facecolor(WHITE);box.set_edgecolor("none");box.set_alpha(1)
            continue
        for name in ["facecolor","edgecolor","color"]:
            getter=getattr(artist,"get_"+name,None);setter=getattr(artist,"set_"+name,None)
            if getter is None or setter is None:continue
            value=getter()
            try:
                colours=palette_colour(value)
                if len(colours):setter(colours[0] if len(colours)==1 else colours)
            except (ValueError,TypeError):
                continue
    for ax in fig.axes:
        for spine in ax.spines.values():spine.set_edgecolor(BLACK)
        ax.tick_params(colors=BLACK)
        for image in ax.images:image.cmap.set_bad(PALETTE[9])
        for text in ax.texts:
            text.set_bbox({"facecolor":WHITE,"edgecolor":"none","alpha":1,"pad":.45})
    texts=[t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    assert all(mc.to_rgba(t.get_color())==(0.,0.,0.,1.) for t in texts)
    assert all(t.get_fontfamily()==["Times New Roman"] for t in texts)
    return len(texts)


def selected_axes(fig,indices,height,keep_legend=False):
    axes=list(fig.axes);selected=[axes[i] for i in indices]
    for ax in axes:
        if ax not in selected:
            if getattr(ax,"_colorbar",None) is not None:ax._colorbar.remove()
            else:ax.remove()
    if not keep_legend:
        for legend in list(fig.legends):legend.remove()
    grid=fig.add_gridspec(1,len(selected))
    for i,ax in enumerate(selected):
        ax.set_subplotspec(grid[0,i])
        heading=ax.get_title(loc="left")
        if heading:ax.set_title(chr(65+i)+heading[1:],loc="left",pad=9)
    fig.set_size_inches(7.4,height)
    return selected


def save(fig,old_name,sources,panels):
    rule=ACTIVE
    name=rule["file"]
    if rule.get("keep") is not None:
        axes=selected_axes(fig,rule["keep"],rule["height"],rule.get("legend",False))
        panels=len(axes)
    if name=="public_heatmaps":
        fig.legend(handles=[Line2D([],[],color=S.TEAL,label="Positive weight"),Line2D([],[],color=S.CORAL,label="Negative weight"),
                            Line2D([],[],color=BLACK,ls="--",label="Frequency ≤ 0.75")],loc="outside lower center",ncol=3,fontsize=8.5)
    elif name=="legacy_financial_cells":
        for ax,label in zip(axes,["NPL ratio (%)","Spread (bp)"]):
            bar=fig.colorbar(ax.images[0],ax=ax,orientation="horizontal",fraction=.06,pad=.10)
            bar.set_label(label)
    elif name=="legacy_archived_lags":
        for ax in axes:
            for text in list(ax.texts):text.remove()
        fig.colorbar(axes[0].images[0],ax=axes,fraction=.025,pad=.025).set_label("Archived coefficient")
    elif name=="legacy_insurance_accounts":
        fig.legend(handles=[Line2D([],[],color=PALETTE[9],lw=1.1,label="Province interval (95%)"),
                            Line2D([],[],color=PALETTE[6],lw=3,label="Time-block interval (95%)")],
                   loc="outside lower center",ncol=2,fontsize=8.5)
    if name=="iteration_claims":panels=2
    count=style(fig)
    fig.savefig(ROOT/"figures"/(name+".pdf"),bbox_inches="tight",pad_inches=.07)
    plt.close(fig)
    record={k:v for k,v in rule.items() if k not in {"keep","height","legend"}}
    record.update(panels=panels,sources=sources,text_artists=count)
    RECORDS.append(record)
    # V8's wrapper appends its display class to the shared provenance record.
    V.EXHIBITS.append({"figure":name,"panels":panels,"sources":sources})


def main():
    global ACTIVE
    protected={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
               for folder in ["results","public_data","iteration_data","mechanism_data"]
               for p in (ROOT/"replication"/folder).rglob("*") if p.is_file()}
    configure();V.save=save;V.EXHIBITS.clear();RECORDS.clear()
    jobs=[
        (S.financial_profiles,{"file":"public_financial_series","origin":"v8 Figure 1","kind":"radial profiles and time dispersion"}),
        (S.rainclouds,{"file":"sim_ablation","origin":"v8 Figure 2 A–B","kind":"raincloud distributions","keep":[0,1],"height":3.65}),
        (S.quarterly_networks,{"file":"public_heatmaps","origin":"v8 Figure 3 A–B","kind":"temporal directed networks","keep":[0,1],"height":3.90}),
        (S.archived_chords,{"file":"archived_heatmaps","origin":"v8 Figure 4 A–B","kind":"signed directed chords","keep":[0,1],"height":3.65}),
        (S.marginal_associations,{"file":"iteration_claims","origin":"v8 Figure 7","kind":"scatter and marginal densities"}),
        (V.financial_series,{"file":"legacy_financial_cells","origin":"v7 Figure 1 A–B","kind":"complete provincial observations","keep":[0,1],"height":5.15}),
        (V.archived_graphs,{"file":"legacy_archived_lags","origin":"v7 Figure 4 A–B","kind":"lag-disaggregated archived coefficients","keep":[0,1],"height":3.6}),
        (V.mechanism_paths,{"file":"legacy_component_intervals","origin":"v7 Figure 5 C–D","kind":"component and total intervals","keep":[2,3],"height":3.55,"legend":True}),
        (V.claim_responses,{"file":"legacy_insurance_accounts","origin":"v7 Figure 7 A–B","kind":"paid, premium and ratio intervals","keep":[0,1],"height":3.05}),
    ]
    for fn,rule in jobs:
        ACTIVE=rule
        V.GREY=PALETTE[5] if rule["file"]=="legacy_component_intervals" else PALETTE[9]
        fn();print(rule["origin"]+" rendered as "+rule["file"],flush=True)
    assert len(RECORDS)==9 and len({r["file"] for r in RECORDS})==9
    with zipfile.ZipFile(ROOT/"data.zip") as archive:
        expected={row["file"] for row in csv.DictReader(io.StringIO(archive.read("DATA_SHA256.csv").decode("utf-8")))}
    assert expected <= set(protected)
    for name,h in protected.items():assert sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    meta={"version":9,"palette":PALETTE,"font":"Times New Roman","text_colours":[BLACK],"text_background":WHITE,
          "figures":RECORDS,"unchanged_evidence_files":len(protected),"new_model_fits":0,
          "v8_removed":["Figure 5","Figure 6","Figure 8","Figure 2 C–D","Figure 3 C","Figure 4 C"],
          "v7_deduplication":"Retain extra cell-level, lag-specific or interval information; exclude already displayed quantities and exact counterparts of deleted panels."}
    (ROOT/"visual_provenance_v9.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")


if __name__=="__main__":main()
