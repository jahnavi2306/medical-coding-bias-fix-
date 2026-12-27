import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.family"]="DejaVu Sans"
BLUE=("#e8eefa","#34508c"); TEAL=("#dff2f0","#3a8a82"); ORG=("#fde9d3","#d08a3c"); GREY=("#f0f0f0","#777777")

def box(ax,x,y,w,h,lines,col,fs=6.6,bold_first=True):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.01,rounding_size=0.025",fc=col[0],ec=col[1],lw=0.9))
    n=len(lines)
    for i,t in enumerate(lines):
        ax.text(x+w/2,y+h/2+(n-1)*0.5*0.045-i*0.045,t,ha="center",va="center",fontsize=fs,fontweight="bold" if (i==0 and bold_first) else "normal")
def arrow(ax,x,y1,y2):
    ax.annotate("",xy=(x,y2),xytext=(x,y1),arrowprops=dict(arrowstyle="-|>",lw=0.8,color="#333"))

# ---- workflow
fig,ax=plt.subplots(figsize=(3.45,5.2)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
steps=[("CodiEsp clinical notes",["Spanish original + English translation","649 notes: 441 train + 208 dev"],BLUE),
 ("Label restriction",["50 most frequent ICD-10 diagnosis codes","multi-hot label matrix (649 x 50)"],BLUE),
 ("Tokenise and chunk",["tokenizer of the chosen encoder","128-token chunks (<= 10 per note, zero-padded)"],BLUE),
 ("PLM-ICD",["encoder + label-wise attention","BCE loss, AdamW, 8 or 15 epochs"],TEAL),
 ("5-fold cross-validation, 2 seeds",["out-of-fold probabilities for every note","identical folds for every model"],TEAL),
 ("Evaluation",["micro/macro-F1, AP, ECE, Brier","paired bootstrap over notes"],TEAL),
 ("Controls and analyses",["TF-IDF baseline, language and encoder controls,","ensembles, cross-fitted calibration, sibling codes"],ORG)]
h,gap=0.108,0.034; y=1-0.01-h
for i,(t,l,c) in enumerate(steps):
    box(ax,0.06,y,0.88,h,[t]+l,c); 
    if i<len(steps)-1: arrow(ax,0.5,y,y-gap)
    y-=h+gap
fig.savefig("fig_workflow.pdf",bbox_inches="tight",pad_inches=0.02); plt.close(fig)

# ---- cross-validation design
fig,ax=plt.subplots(figsize=(3.45,2.3)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
ax.text(0.5,0.96,"649 labelled notes, five folds",ha="center",fontsize=7.5,fontweight="bold")
for i in range(5):
    box(ax,0.02+i*0.196,0.78,0.18,0.11,[f"fold {i+1}"],BLUE,fs=7,bold_first=False)
arrow(ax,0.5,0.76,0.62); ax.text(0.54,0.69,"one round (fold 3 held out)",fontsize=6.8,va="center",color="#333")
ax.add_patch(FancyBboxPatch((0.02,0.38),0.50,0.20,boxstyle="round,pad=0.005",fc=TEAL[0],ec=TEAL[1])); ax.text(0.27,0.48,"fit\n(about 468 notes)",ha="center",va="center",fontsize=6.8)
ax.add_patch(FancyBboxPatch((0.53,0.38),0.22,0.20,boxstyle="round,pad=0.005",fc=ORG[0],ec=ORG[1])); ax.text(0.64,0.48,"checkpoint\n(about 51)",ha="center",va="center",fontsize=6.3)
ax.add_patch(FancyBboxPatch((0.76,0.38),0.22,0.20,boxstyle="round,pad=0.005",fc=BLUE[0],ec=BLUE[1])); ax.text(0.87,0.48,"held-out\n(about 130)",ha="center",va="center",fontsize=6.3)
ax.text(0.5,0.27,"fit: train  |  checkpoint: best epoch (macro-F1)\nheld-out: out-of-fold prediction",ha="center",va="center",fontsize=6.5,color="#333")
ax.text(0.5,0.09,"Every note is predicted once by a model that never saw it.\nSeeds 42 and 100 give different partitions;\nseeds 7 and 8 reuse the partition of seed 42.",ha="center",fontsize=6.5,va="center")
fig.savefig("fig_cv.pdf",bbox_inches="tight",pad_inches=0.02); plt.close(fig)

# ---- architecture
fig,ax=plt.subplots(figsize=(3.45,2.9)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
arch=[(["Input chunks (B x 10 x 128)"],BLUE,"token ids"),
 (["Encoder, each chunk separately","PubMedBERT / clinical RoBERTa","BETO / XLM-RoBERTa"],TEAL,"hidden\nsize 768"),(["Token matrix H (B x 1280 x 768)"],BLUE,"chunks joined"),
 (["Label-wise attention","50 queries, padding masked"],ORG,"label vectors\nB x 50 x 768"),
 (["Per-code scores (B x 50)"],TEAL,"sigmoid:\nprobability")]
h,gap=0.11,0.07; y=0.995-h; boxes=[]
for i,(l,c,note) in enumerate(arch):
    hh=h*1.4 if len(l)>2 else (h*1.05 if len(l)>1 else h*0.8)
    yb=y+(h-hh)/2; boxes.append((yb,yb+hh))
    box(ax,0.02,yb,0.70,hh,l,c,fs=6.8)
    if note: ax.text(0.75,y+h/2,note,fontsize=6.3,va="center",color="#444")
    y-=h+gap
for i in range(len(boxes)-1):
    arrow(ax,0.37,boxes[i][0]-0.006,boxes[i+1][1]+0.006)
fig.savefig("fig_architecture.pdf",bbox_inches="tight",pad_inches=0.02); plt.close(fig)

# ---- results figure: bars at threshold 0.5, diamonds = one global threshold chosen on the other folds
rows=[("TF-IDF + LR, English",0.2478,0.1623,0.4730,0.4185,"#9aa5b1"),("TF-IDF + LR, Spanish",0.2478,0.1525,0.4854,0.4037,"#9aa5b1"),
 ("PubMedBERT, English (8 ep.)",0.7186,0.6592,0.7169,0.6529,"#34508c"),("PubMedBERT, English (15 ep.)",0.7198,0.6659,0.7235,0.6579,"#34508c"),
 ("Two English models averaged",0.7462,0.6893,0.7454,0.6861,"#34508c"),("XLM-R, English (25 ep.)",0.6636,0.5758,0.6691,0.5618,"#8a6bb0"),
 ("XLM-R, Spanish (25 ep.)",0.7333,0.6743,0.7454,0.6653,"#8a6bb0"),("General Spanish BERT (BETO)",0.8192,0.7868,0.8227,0.7827,"#d08a3c"),
 ("Clinical Spanish RoBERTa",0.8703,0.8565,0.8748,0.8570,"#2f7d6d"),("Clinical RoBERTa, two seeds averaged",0.8807,0.8691,0.8822,0.8632,"#2f7d6d")]
fig,ax=plt.subplots(figsize=(3.45,3.4)); y=range(len(rows))
ax.barh([i-0.19 for i in y],[r[1] for r in rows],0.36,color=[r[5] for r in rows],label="micro-F1")
ax.barh([i+0.19 for i in y],[r[2] for r in rows],0.36,color=[r[5] for r in rows],alpha=0.55,hatch="///",edgecolor="white",label="macro-F1")
ax.scatter([r[3] for r in rows],[i-0.19 for i in y],marker="D",s=11,color="black",zorder=3,label="tuned threshold")
ax.scatter([r[4] for r in rows],[i+0.19 for i in y],marker="D",s=11,color="black",zorder=3)
for i,r in enumerate(rows):
    ax.text(0.012,i-0.19,f"{r[1]:.3f}",va="center",fontsize=6.0,color="white",fontweight="bold"); ax.text(0.012,i+0.19,f"{r[2]:.3f}",va="center",fontsize=6.0,color="#1a1a1a",fontweight="bold")
ax.set_yticks(list(y)); ax.set_yticklabels([r[0] for r in rows],fontsize=6.6); ax.invert_yaxis(); ax.set_xlim(0,1.0)
ax.set_xlabel("F1, out-of-fold, 649 notes",fontsize=7); ax.tick_params(axis="x",labelsize=6.5); ax.legend(fontsize=6.3,loc="lower center",bbox_to_anchor=(0.45,1.0),ncol=3,frameon=False,handlelength=1.2,columnspacing=1.0)
for s_ in ("top","right"): ax.spines[s_].set_visible(False)
fig.savefig("fig_f1.pdf",bbox_inches="tight",pad_inches=0.02); plt.close(fig)
print("ok")
