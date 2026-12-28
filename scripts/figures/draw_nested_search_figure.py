# Purpose : Draws Figure S5 (nested search, MARBERT).
# Inputs  : Values typed in the script from the summary of the nested search (seed 1).
# Produces: Figure S5.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Figure S5 (nested search, MARBERT, seed 1), drawn directly with matplotlib (no Draw.io). Values are those of
FIG10_NESTED_SEARCH/make_fig10_nested_search.py (inner gains, number of inner folds in which a setting beat the default, outer scores).
Outer scores are shown rounded half-up to three decimals, as in Table S28 (0.8095 -> 0.810). Usage: python3 -I draw_nested_search_figure.py OUT_PREFIX"""
import sys
from decimal import Decimal, ROUND_HALF_UP
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams["font.family"]="Liberation Serif"; plt.rcParams["pdf.fonttype"]=42
r3=lambda v:str(Decimal(str(v)).quantize(Decimal("0.001"),rounding=ROUND_HALF_UP))
folds=["AraDepSu","DCAT10","AMG"]; sets=["ep5","len256","lr1e5","lr3e5","lr5e5"]
gain={"AraDepSu":[0.0199,-0.0001,0.0114,-0.0040,-0.0013],"DCAT10":[-0.0208,0.0055,-0.0157,-0.0296,-0.0339],"AMG":[-0.0045,-0.0024,0.0119,-0.0269,-0.0221]}
better={"AraDepSu":[1,0,2,1,1],"DCAT10":[0,2,0,1,1],"AMG":[1,0,2,1,1]}
chosen={"AraDepSu":"lr1e5","DCAT10":"default","AMG":"lr1e5"}
outer={"AraDepSu":(0.8057,0.8095),"DCAT10":(0.8888,0.8888),"AMG":(0.7083,0.7082)}
col={2:"#404040",1:"#A6A6A6",0:"#E6E6E6"}
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,4.7),gridspec_kw=dict(width_ratios=[1.55,1],wspace=0.3))
for i,f in enumerate(folds):
    for j,s in enumerate(sets):
        x=i*8+j*1.35; a.bar(x,gain[f][j],width=1.05,color=col[better[f][j]],edgecolor="black",lw=0.8)
        a.text(x,-0.0445-(0 if j%2==0 else 0.0035),s,ha="center",va="top",fontsize=8.5)
    a.text(i*8+2.7,-0.0575,f,ha="center",va="top",fontsize=11,fontweight="bold")
    a.text(i*8+2.7,-0.0665,"chosen: "+chosen[f],ha="center",va="top",fontsize=9.5,fontstyle="italic")
a.axhline(0,color="black",lw=1.1); a.axhline(0.01,color="black",lw=0.9,ls=(0,(4,3)))
a.text(11.2,0.0108,"declared threshold +0.01",ha="center",va="bottom",fontsize=9,fontstyle="italic")
a.set_ylim(-0.0445,0.0305); a.set_xlim(-1,21.8); a.set_xticks([]); a.set_ylabel("Mean gain over the default (macro-F1)",fontsize=9)
a.set_yticks([-0.04,-0.03,-0.02,-0.01,0,0.01,0.02,0.03]); a.set_yticklabels(["−0.04","−0.03","−0.02","−0.01","0.00","+0.01","+0.02","+0.03"],fontsize=9)
a.grid(axis="y",color="#D0D0D0",lw=0.6); a.set_axisbelow(True)
for s in ("top","right","bottom"): a.spines[s].set_visible(False)
a.set_title("A  Gain of each setting on the inner folds",loc="left",fontsize=10.5,fontweight="bold")
a.legend(handles=[Patch(fc=col[2],ec="black",label="better in both inner folds"),Patch(fc=col[1],ec="black",label="better in one only"),Patch(fc=col[0],ec="black",label="not better")],loc="upper center",bbox_to_anchor=(0.5,-0.34),ncol=3,frameon=False,fontsize=9.5)
for i,f in enumerate(folds):
    d,c=outer[f]
    b.bar(i-0.21,d,0.40,color="#E6E6E6",edgecolor="black",lw=0.8); b.bar(i+0.21,c,0.40,color="#404040",edgecolor="black",lw=0.8)
    b.text(i-0.21,d+0.006,r3(d),ha="center",fontsize=8); b.text(i+0.21,c+0.006,r3(c),ha="center",fontsize=8)
b.set_ylim(0.60,0.93); b.set_xlim(-0.6,2.6); b.set_xticks(range(3)); b.set_xticklabels(folds,fontsize=11,fontweight="bold")
b.set_yticks([0.60,0.65,0.70,0.75,0.80,0.85,0.90]); b.tick_params(axis="y",labelsize=9); b.set_ylabel("Macro-F1 on the unseen source",fontsize=9)
b.grid(axis="y",color="#D0D0D0",lw=0.6); b.set_axisbelow(True)
for s in ("top","right"): b.spines[s].set_visible(False)
b.set_title("B  Outer fold, unseen source (seed 1)",loc="left",fontsize=10.5,fontweight="bold")
b.legend(handles=[Patch(fc="#E6E6E6",ec="black",label="default"),Patch(fc="#404040",ec="black",label="chosen")],loc="upper center",bbox_to_anchor=(0.5,-0.13),ncol=2,frameon=False,fontsize=9.5)
fig.subplots_adjust(left=0.095,right=0.99,top=0.92,bottom=0.30)
fig.savefig(sys.argv[1]+".pdf"); fig.savefig(sys.argv[1]+".png",dpi=200)
