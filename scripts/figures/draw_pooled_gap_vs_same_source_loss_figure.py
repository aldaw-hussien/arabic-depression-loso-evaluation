# Purpose : Draws Figure 4 (pooled gap against the same source in two roles).
# Inputs  : results/registered_run_analyses/same_source_loss_and_pooled_gap.csv.
# Produces: Figure 4.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Figure 4 (pooled gap and same-source loss), drawn directly with matplotlib (no Draw.io).
Data: results/registered_run_analyses/same_source_loss_and_pooled_gap.csv (registered predictions, 10,000 resamples; values as in Table 3). Usage: python3 -I draw_pooled_gap_vs_same_source_loss_figure.py OUT_PREFIX [DATA_CSV]"""
import sys,pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams["font.family"]="Liberation Serif"; plt.rcParams["pdf.fonttype"]=42
import os
d=pd.read_csv(sys.argv[2] if len(sys.argv)>2 else os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","results","registered_run_analyses","same_source_loss_and_pooled_gap.csv"))
models=[("TF-IDF LR","TF-IDF + LR"),("AraBERT","AraBERT"),("MARBERT","MARBERT"),("CAMeLBERT","CAMeLBERT")]
folds=["AraDepSu","DCAT10","AMG"]
fig,axs=plt.subplots(1,3,figsize=(7.2,4.7),sharey=True,gridspec_kw=dict(wspace=0.12))
GREY,BLUE="#B3B3B3","#2F5597"
fm=lambda v:("−" if v<0 else "")+f"{abs(v):.3f}"
for ax,f,lab in zip(axs,folds,"ABC"):
    for i,(m,ml) in enumerate(models):
        r=d[(d.model==m)&(d.unseen==f)].iloc[0]
        for k,(v,lo,hi,c,off) in enumerate([(r.gap,r.gap_lo,r.gap_hi,GREY,-0.19),(r.loss,r.loss_lo,r.loss_hi,BLUE,0.19)]):
            ax.barh(i+off,v,height=0.34,color=c,edgecolor="black",lw=0.8,zorder=2)
            ax.plot([lo,hi],[i+off]*2,color="black",lw=1.1,zorder=3)
            ax.text(max(hi,v)+0.006,i+off,fm(v),va="center",fontsize=9.5)
    ax.set_xlim(-0.04,0.34); ax.set_xticks([0,0.1,0.2,0.3]); ax.set_xticklabels(["0","0.1","0.2","0.3"],fontsize=9.5)
    ax.axvline(0,color="black",lw=1.0); ax.tick_params(axis="y",left=False); ax.grid(axis="x",color="#D0D0D0",lw=0.6,zorder=0)
    for s in ("top","right","left"): ax.spines[s].set_visible(False)
    ax.set_title(f"{lab}  Unseen source: {f}",loc="left",fontsize=10,fontweight="bold")
axs[0].set_yticks(range(4)); axs[0].set_yticklabels([m[1] for m in models],fontsize=9.5); axs[0].invert_yaxis(); axs[0].tick_params(axis="y",length=0)
fig.legend(handles=[Patch(fc=GREY,ec="black",label="Pooled gap (reference part pools two sources)"),Patch(fc=BLUE,ec="black",label="Same-source loss (same source seen minus unseen)")],loc="lower center",ncol=1,frameon=False,fontsize=9.5,bbox_to_anchor=(0.5,0.0))
fig.subplots_adjust(left=0.145,right=0.975,top=0.92,bottom=0.2)
fig.savefig(sys.argv[1]+".pdf"); fig.savefig(sys.argv[1]+".png",dpi=200)
