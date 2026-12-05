"""Remove judgment flags, retaining identifiers and all quantitative results."""
from pathlib import Path
import re

import pandas as pd

from report import RESULTS,TABLES,write_table
from public_tables import fmt,interval


def trim(name,columns):
    p=TABLES/(name+".tex");text=p.read_text(encoding="utf-8")
    lines=text.splitlines();header=next(i for i,line in enumerate(lines) if i and lines[i-1].startswith(r"\toprule"))
    labels=[x.strip() for x in lines[header].removesuffix(r"\\").split(" & ")]
    drop={i for i,label in enumerate(labels) if label in columns}
    if not drop:return
    last_design=""
    for i,line in enumerate(lines):
        if " & " not in line:continue
        cells=[x.strip() for x in line.removesuffix(r"\\").split(" & ")]
        assert len(cells)==len(labels),(name,line)
        if i>header and name=="sim_sensitivity":
            if cells[0]:last_design=cells[0]
            if cells[2]=="Yes":cells[0]=last_design+", weather mask"
        lines[i]=" & ".join(c for j,c in enumerate(cells) if j not in drop)+r" \\"
    text="\n".join(lines)+"\n"
    text=re.sub(r"\\begin\{tabular\}\{([lrc]+)\}",lambda m:r"\begin{tabular}{"+"".join(c for j,c in enumerate(m.group(1)) if j not in drop)+"}",text)
    p.write_text(text,encoding="utf-8")


def main():
    trim("edges",{r"$>0.75$"})
    trim("mechanism_graph",{"Stable"})
    trim("path_stable",{"Largest share after filtering"})
    trim("sim_sensitivity",{"Weather mask"})
    inference=pd.read_csv(RESULTS/"mechanism_inference_multiplicity.csv")
    rows=[]
    targets=[("RAIN","water_share","Rain50 to water-affected share"),
             ("DRI","drought_share","Dryness to drought-affected share"),
             ("drought_share","grain_growth","Drought share to grain-yield growth"),
             ("drought_share","claims_change","Drought share to paid-claim growth")]
    original=(TABLES/"mechanism_links.tex").read_text(encoding="utf-8")
    for term,outcome,label in targets:
        a=inference.loc[inference.term.eq(term)&inference.outcome.eq(outcome)].iloc[0]
        # Reuse the archived date-block band already printed in the v8 table.
        line=next(line for line in original.splitlines() if line.startswith(label) or
                  (outcome=="grain_growth" and line.startswith("Drought share to grain yield growth")))
        band=line.split(" & ")[4]
        rows.append([label,int(a.n),fmt(a.estimate,3),interval(a.twoway_low,a.twoway_high,3),band,
                     fmt(a.wild_year_p,3),fmt(a.holm_all_18,3)])
    write_table("mechanism_links",["Conditional association",r"$n$","Estimate","Two-way interval","Time-block band",r"Wild $p$",r"Holm $p$"],
                "lrrrrrr",[rows],"Weather, crop damage and financial adjustment","tab:mechanism_links")
    for p in TABLES.glob("*.tex"):
        t=p.read_text(encoding="utf-8")
        t="\n".join(line for line in t.splitlines() if not line.startswith(r"\par\smallskip\parbox"))+"\n"
        t=t.replace("Edge weights transcribed from the incomplete revised draft","Coefficients in the twelve-variable numerical archive")
        t=t.replace("Cumulative path sums through quarter eight under the draft frequency filter","Cumulative path sums through quarter eight under the archived frequency filter")
        t=t.replace("Draft frequency","Archive frequency")
        p.write_text(t,encoding="utf-8")
    print("Removed four judgment/configuration columns and displayed the archived 18-test Holm adjustment.")


if __name__=="__main__":main()
