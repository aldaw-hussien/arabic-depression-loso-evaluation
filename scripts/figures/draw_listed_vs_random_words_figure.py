# Purpose : Draws Figure 7 (listed words against random words).
# Inputs  : results/random_word_control/encoders_first_list_result.txt and tfidf_baseline_random_control_table.csv.
# Produces: Figure 7.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Figure 7 (listed words against random words), drawn directly with matplotlib (no Draw.io).
Data: results/random_word_control/encoders_first_list_result.txt (encoders) and tfidf_baseline_random_control_table.csv (baseline).
Usage: python3 -I draw_listed_vs_random_words_figure.py OUT_PREFIX"""
import sys,re,csv,ast
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams["font.family"]="Liberation Serif"; plt.rcParams["pdf.fonttype"]=42
import os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","results","random_word_control")+os.sep
nm={'CAMeL-Lab_be':'CAMeLBERT','UBC-NLP_MARB':'MARBERT','aubmindlab_b':'AraBERT'}
enc={}
for l in open(R+"encoders_first_list_result.txt"):
    m=re.match(r'(\S+)\s+(\S+)\s+cue_drop ([\d.\-]+) \| random drops (.*?) \| max',l)
    if m: enc[(m[2],nm[m[1]])]=(float(m[3]),[float(x) for x in m[4].split()])
base={}
for r in csv.DictReader(open(R+"tfidf_baseline_random_control_table.csv")):
    base[(r['fold_unseen'],r['condition'])]=(float(r['listed_drop_f1']),ast.literal_eval(r['random_drops_f1']))
folds=['AraDepSu','DCAT10','AMG']; encs=['AraBERT','MARBERT','CAMeLBERT']; sets=[('all50','First list (50)'),('clinical','Clinical terms'),('dialect','Dialect, function')]
OR='#D95F02'
rowsA=[(f"{fd} · {e}",)+enc[(fd,e)] for fd in folds for e in encs]
rowsB=[(f"{fd} · {lab}",)+base[(fd,k)] for fd in folds for k,lab in sets]
nA=sum(1 for r in rowsA if r[1]>max(r[2])); nB=sum(1 for r in rowsB if r[1]>max(r[2]))
fig,axs=plt.subplots(1,2,figsize=(7.2,5.4),gridspec_kw=dict(wspace=0.95))
def panel(ax,rows,title,sub):
    n=len(rows); ys=[]; y=0
    for i,r in enumerate(rows):
        if i and i%3==0: y+=0.55
        ys.append(y); y+=1
    for g in (-0.02,0,0.02,0.04,0.06,0.08,0.10): ax.axvline(g,color="black" if g==0 else "#D0D0D0",lw=1.1 if g==0 else 0.7,zorder=0)
    for yy,(lab,L,rnd) in zip(ys,rows):
        ax.scatter(rnd,[yy]*len(rnd),s=26,c="#B8B8B8",edgecolors="#6E6E6E",linewidths=0.7,zorder=2)
        big=L>max(rnd)
        ax.scatter([L],[yy],s=78,c=OR if big else "white",edgecolors=OR,linewidths=1.5,zorder=3)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows],fontsize=8.5); ax.invert_yaxis()
    ax.set_xlim(-0.03,0.11); ax.set_xticks([-0.02,0,0.02,0.04,0.06,0.08,0.10]); ax.set_xticklabels(["−0.02","0","0.02","0.04","0.06","0.08","0.10"],fontsize=9)
    ax.set_xlabel("Drop in macro-F1 (positive = loss)",fontsize=8.8)
    for s in ("top","right","left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.set_title(title,loc="left",fontsize=10,fontweight="bold",x=-0.74,pad=22); ax.text(-0.74,1.03,sub,transform=ax.transAxes,fontsize=8.3,fontstyle="italic",ha="left")
panel(axs[0],rowsA,"A  Encoders, 50 first-list words","repeat run; listed: mean of 5 seeds")
panel(axs[1],rowsB,"B  TF-IDF baseline, three word sets","one fit per list; 5 random lists each")
h=[Line2D([],[],marker="o",ls="",mfc=OR,mec=OR,ms=9,label="Listed words: drop larger than all five random lists"),Line2D([],[],marker="o",ls="",mfc="white",mec=OR,mew=1.5,ms=9,label="Listed words, not larger"),Line2D([],[],marker="o",ls="",mfc="#B8B8B8",mec="#6E6E6E",ms=6,label="Random list (same number and frequency)")]
fig.legend(handles=h,loc="lower center",ncol=1,frameon=False,fontsize=8.8,bbox_to_anchor=(0.5,0.0))
fig.subplots_adjust(left=0.215,right=0.985,top=0.85,bottom=0.2)
fig.savefig(sys.argv[1]+".pdf"); fig.savefig(sys.argv[1]+".png",dpi=200); print(nA,nB)
