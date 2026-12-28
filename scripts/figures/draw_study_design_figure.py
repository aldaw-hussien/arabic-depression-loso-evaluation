# Purpose : Draws Figure 1 (study design) with matplotlib.
# Inputs  : Numbers typed from Table 1 and split_lists.csv.
# Produces: Figure 1 (pdf and png).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Figure 1 (study design), drawn directly with matplotlib (no Draw.io). Numbers are those of Table 1 / split_lists.csv as already verified.
Usage: python3 -I draw_study_design_figure.py OUT_PREFIX"""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
plt.rcParams["font.family"]="Liberation Serif"; plt.rcParams["pdf.fonttype"]=42
W,H=600,520
fig=plt.figure(figsize=(W/72,H/72)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(H,0); ax.axis("off")
BL=("#DCE6F2","#2F5597"); OR=("#FBE5D6","#C55A11"); GR=("#EEEEEE","#595959"); GN=("#D5E8D4","#548235"); PU=("#E4D9EC","#7030A0")
def box(x,y,w,h,c,lw=1.4,r=6,ls="-"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",fc=c[0],ec=c[1],lw=lw,ls=ls))
def sq(x,y,w,h,c,lw=1.3): ax.add_patch(Rectangle((x,y),w,h,fc=c[0],ec=c[1],lw=lw))
def t(x,y,s,sz=11,w="normal",st="normal",ha="center",va="center",col="black"): ax.text(x,y,s,fontsize=sz,fontweight=w,fontstyle=st,ha=ha,va=va,color=col,linespacing=1.25)
def panel(y,h,title):
    ax.add_patch(FancyBboxPatch((6,y),W-12,h,boxstyle="round,pad=0,rounding_size=8",fc="white",ec="#7F7F7F",lw=1.0,ls=(0,(4,3))))
    t(18,y+16,title[0],13,"bold",ha="left"); t(34,y+16,title[1],13,ha="left")
def arrow(x1,y1,x2,y2):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color="black",lw=1.2,shrinkA=0,shrinkB=0,mutation_scale=11))
# Panel A
panel(6,128,("A","From four public sources to a cleaned collection"))
box(22,44,160,76,BL); t(102,58,"Four public sources",11,"bold"); t(102,73,"rows as received:",10,st="italic")
t(102,88,"AraDepSu 20,193 · DCAT10 10,000",10,st="italic"); t(102,102,"AMG 3,083 · Alhuri 1,058",10,st="italic")
box(220,44,170,76,OR); t(305,57,"Three cleaning rules",11,"bold")
t(305,72,"R1 repeated text: keep the first",9.5,st="italic"); t(305,86,"R2 same text, different labels:",9.5,st="italic"); t(305,98,"drop every copy",9.5,st="italic"); t(305,111,"R3 text in several sources: drop everywhere",8.6,st="italic")
box(428,44,150,76,GR); t(503,58,"Cleaned collection",11,"bold"); t(503,73,"n = 34,104:",10,st="italic")
t(503,88,"AraDepSu 20,095 · DCAT10 9,898",9.5,st="italic"); t(503,102,"AMG 3,067 · Alhuri 1,044",9.5,st="italic")
arrow(182,82,219,82); arrow(390,82,427,82)
# Panel B
panel(142,236,("B","Leave-one-source-out folds: each of three sources is held out once"))
cols=[("Train",118,70),("Validation",196,70),("In-source\nreference",274,70),("Unseen\nsource",364,70),("Extra test,\nAlhuri",442,70)]
xs=[96,184,272,362,452]; ww=80
t(180,186,"two other sources pooled, split 80/10/10",9.5,st="italic"); t(412,186,"never used for training",9.5,st="italic")
ax.plot([96,306],[194,194],color="black",lw=0.8); ax.plot([356,516],[194,194],color="black",lw=0.8)
for x,s in zip(xs,["Train","Validation","In-source\nreference","Unseen\nsource","Extra test,\nAlhuri"]): t(x+ww/2-(0 if x<350 else 0),212,s,10.5,"bold")
rows=[("AraDepSu",[10372,1296,1297,20095,1044]),("DCAT10",[18529,2316,2317,9898,1044]),("AMG",[23994,2999,3000,3067,1044])]
cc=[BL,BL,BL,OR,GR]
for i,(nm,v) in enumerate(rows):
    y=234+i*40
    t(20,y+12,nm,10.5,"bold",ha="left"); t(20,y+25,"held out",8.5,st="italic",ha="left")
    for x,val,c in zip(xs,v,cc):
        sq(x,y,ww,32,c); t(x+ww/2,y+16,f"{val:,}",10.5)
t(W/2,358,"Epoch and baseline C are chosen on the validation part only; the unseen source and Alhuri are never used for selection.",9.3,st="italic")
# Panel C
panel(386,128,("C","Models and analyses"))
box(24,418,170,40,GN,lw=1.3); t(109,431,"TF-IDF + logistic regression",10.5,"bold"); t(109,447,"word 1–2 and character 2–5 grams",9,st="italic")
box(214,418,176,40,BL,lw=1.3); t(302,431,"Three Arabic encoders",10.5,"bold"); t(302,447,"AraBERT, MARBERT, CAMeLBERT; five seeds",9,st="italic")
box(410,418,168,40,PU,lw=1.3); t(494,431,"Zero-shot language model",10.5,"bold"); t(494,447,"Qwen3-8B, 4-bit, one fixed prompt",9,st="italic")
ax.plot([109,109],[458,468],color="black",lw=1.2); ax.plot([302,302],[458,468],color="black",lw=1.2); ax.plot([494,494],[458,468],color="black",lw=1.2); ax.plot([90,515],[468,468],color="black",lw=1.2)
outs=[("Generalisation gap","Section 4.1"),("Cue-word removal","Section 4.6"),("Near-duplicates","Section 4.3"),("Model families","Section 4.1")]
ox=[24,172,318,452]; ow=[132,132,120,126]
for (a,b),x,w in zip(outs,ox,ow):
    ax.add_patch(Rectangle((x,478),w,30,fc="white",ec="black",lw=1.3)); t(x+w/2,488,a,10,"bold"); t(x+w/2,501,b,9)
    arrow(x+w/2,468,x+w/2,477.5)
fig.savefig(sys.argv[1]+".pdf"); fig.savefig(sys.argv[1]+".png",dpi=200)
