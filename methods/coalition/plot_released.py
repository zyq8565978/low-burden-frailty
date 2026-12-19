"""Run only on a human-released aggregate archive; never accesses the private location."""
import csv, io, sys, zipfile, hashlib, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main(released,out):
    with zipfile.ZipFile(released) as z:
        if z.testzip():raise ValueError("bad released archive")
        manifest=json.loads(z.read("MEMBER_SHA256.json"))
        def get(name):
            options=[k for k in z.namelist() if k.rsplit("/",1)[-1]==name]
            if len(options)!=1:raise ValueError("required released coalition result missing or ambiguous")
            k=options[0];b=z.read(k)
            if hashlib.sha256(b).hexdigest()!=manifest[k]:raise ValueError("invalid source manifest")
            return [r for r in csv.DictReader(io.StringIO(b.decode("utf-8-sig"))) if r["unit"]=="equal_questionnaire_raw"
                    and r["setting"]=="A" and r["game"]=="w" and r["status"].startswith("estimated")]
        p=get("source_shapley.csv");q=get("source_interactions.csv")
    src=["HRS","ELSA","MHAS","SHARE"];ix={s:i for i,s in enumerate(src)}
    if len(p)!=4 or len(q)!=6:raise ValueError("incomplete A/w: no empirical figure")
    p.sort(key=lambda r:ix[r["source"]]);x=np.array([float(r["estimate"]) for r in p])
    lo=[float(r["lower95"]) for r in p];hi=[float(r["upper95"]) for r in p]
    a=np.full((4,4),np.nan)
    for r in q:
        i,j=[ix[s] for s in r["pair"].split(":")];a[j,i]=float(r["estimate"])
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8,3.3),layout="constrained")
    ax.axvline(0,linewidth=.7,color=".6");ax.hlines(range(4),lo,hi,color="#2d5975");ax.scatter(x,range(4),color="#234b63")
    ax.set_yticks(range(4),src);ax.invert_yaxis();ax.set_xlabel("Allocated AUROC increment");ax.set_title("A   Source contributions",loc="left")
    lim=max(np.nanmax(abs(a)),.001)
    im=bx.imshow(a,cmap="RdBu_r",vmin=-lim,vmax=lim)
    bx.set_xticks(range(4),src);bx.set_yticks(range(4),src);bx.set_title("B   Pairwise interactions",loc="left")
    for i,j in zip(*np.where(np.isfinite(a))):bx.text(j,i,f"{a[i,j]:+.3f}",ha="center",va="center",color="white" if abs(a[i,j])>.60*lim else "black")
    fig.colorbar(im,ax=bx,shrink=.8,label="Interaction (AUROC)");fig.savefig(out,dpi=300);plt.close(fig)

if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
