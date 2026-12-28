# Purpose : Draws Figure 6 (change after removing word sets).
# Inputs  : results/registered_run_analyses/cue_removal_intervals_all_parts_1000_resamples.csv.
# Produces: Figure 6.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Figure 6 (cue-word removal, retraining), drawn directly with matplotlib (no Draw.io).
Data: results/registered_run_analyses/cue_removal_intervals_all_parts_1000_resamples.csv, part = unseen (vote_diff, ci_lo, ci_hi; 1,000 resamples). Usage: python3 -I draw_word_removal_figure.py OUT_PREFIX [DATA_CSV]"""
import sys,pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams["font.family"]="Liberation Serif"; plt.rcParams["pdf.fonttype"]=42
import os
d=pd.read_csv(sys.argv[2] if len(sys.argv)>2 else os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","results","registered_run_analyses","cue_removal_intervals_all_parts_1000_resamples.csv")); d=d[d.part=="unseen"]
enc=["AraBERT","MARBERT","CAMeLBERT"]; folds=["AraDepSu","DCAT10","AMG"]
conds=[("clinical","Clinical terms","#7A2A12"),("dialect_function","Dialect and function words","#F8CBA0"),("first_list","First list, 50 words","#2F6FB5"),("all_listed","First list, 50 words (repeat run)","#8C8C8C")]
fig,axs=plt.subplots(1,3,figsize=(7.2,4.5),sharey=True,gridspec_kw=dict(wspace=0.08))
for ax,f,lab in zip(axs,folds,"ABC"):
    ax.axhspan(-0.01,0.01,color="#E8E8E8",zorder=0)
    for i,e in enumerate(enc):
        for k,(c,_,colr) in enumerate(conds):
            r=d[(d.model==e)&(d.fold==f)&(d.condition==c)].iloc[0]; x=i*5+k*1.05
            ax.bar(x,r.vote_diff,width=0.95,color=colr,edgecolor="black",lw=0.7,zorder=2)
            ax.plot([x,x],[r.ci_lo,r.ci_hi],color="black",lw=1.1,zorder=3)
    ax.axhline(0,color="black",lw=1.0,zorder=1)
    ax.set_xticks([i*5+1.6 for i in range(3)]); ax.set_xticklabels(["AraBERT","MARBERT","CAMeL-\nBERT"],fontsize=9); ax.tick_params(axis="x",length=0)
    ax.set_ylim(-0.10,0.02); ax.set_yticks([-0.10,-0.08,-0.06,-0.04,-0.02,0,0.02])
    ax.set_yticklabels(["−0.10","−0.08","−0.06","−0.04","−0.02","0.00","+0.02"],fontsize=10)
    ax.grid(axis="y",color="#D8D8D8",lw=0.6,zorder=0)
    for s in ("top","right","bottom"): ax.spines[s].set_visible(False)
    ax.set_title(f"{lab}  Unseen source: {f}",loc="left",fontsize=11.5,fontweight="bold")
axs[1].tick_params(axis="y",left=False); axs[2].tick_params(axis="y",left=False)
fig.legend(handles=[Patch(fc=c,ec="black",label=l) for _,l,c in conds],loc="lower center",ncol=2,frameon=False,fontsize=9.3,bbox_to_anchor=(0.5,0.0),columnspacing=1.6,handlelength=1.3)
fig.subplots_adjust(left=0.075,right=0.99,top=0.92,bottom=0.22)
fig.savefig(sys.argv[1]+".pdf"); fig.savefig(sys.argv[1]+".png",dpi=200)
