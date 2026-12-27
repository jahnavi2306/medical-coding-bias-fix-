import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
plt.rcParams.update({"font.family":"Liberation Sans","axes.linewidth":1.0})
INK="#222222"; BL="#5b7db1"; GR="#4f9a8a"; OR="#d9a05b"; LT="#eef1f6"

def box(ax,x,y,w,h,lines,fc="white",fs=7.5):
    ax.add_patch(Rectangle((x,y),w,h,fc=fc,ec=INK,lw=1.2))
    n=len(lines)
    for i,t in enumerate(lines):
        ax.text(x+w/2,y+h/2+(n-1)*0.5*0.07-i*0.07,t,ha="center",va="center",fontsize=fs,color=INK)
def arrow(ax,x,y1,y2):
    ax.annotate("",xy=(x,y2),xytext=(x,y1),arrowprops=dict(arrowstyle="->",lw=1.2,color=INK))

# architecture: four simple boxes
fig,ax=plt.subplots(figsize=(3.45,2.5)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
items=[(["note split into","128-token chunks"],"white"),(["encoder (one chunk at a time)"],"#dfe8f5"),
       (["label-wise attention","(one query per code)"],"#fbe9d0"),(["probability for each code"],"#dcefe9")]
h,gap=0.18,0.085; y=0.99-h
for i,(l,c) in enumerate(items):
    box(ax,0.08,y,0.84,h,l,fc=c); 
    if i<3: arrow(ax,0.5,y-0.005,y-gap+0.005)
    y-=h+gap
fig.savefig("fig_architecture.pdf",bbox_inches="tight",pad_inches=0.03); plt.close(fig)

# cross-validation: five folds, one held out, split of the rest
fig,ax=plt.subplots(figsize=(3.45,1.9)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
ax.text(0.5,0.95,"649 notes in 5 folds",ha="center",fontsize=7.5,color=INK)
for i in range(5):
    fc="#f4c9a0" if i==2 else "#dfe8f5"
    ax.add_patch(Rectangle((0.03+i*0.19,0.68),0.17,0.15,fc=fc,ec=INK,lw=1.2))
    ax.text(0.115+i*0.19,0.755,f"{i+1}",ha="center",va="center",fontsize=7.5,color=INK)
arrow(ax,0.5,0.66,0.52)
ax.text(0.54,0.59,"each round: one fold held out",fontsize=6.8,va="center",color=INK)
ax.add_patch(Rectangle((0.03,0.25),0.52,0.22,fc="#dcefe9",ec=INK,lw=1.2)); ax.text(0.29,0.36,"train\n(about 468 notes)",ha="center",va="center",fontsize=6.8)
ax.add_patch(Rectangle((0.55,0.25),0.2,0.22,fc="#fbe9d0",ec=INK,lw=1.2)); ax.text(0.65,0.36,"pick epoch\n(about 51)",ha="center",va="center",fontsize=6.3)
ax.add_patch(Rectangle((0.75,0.25),0.22,0.22,fc="#f4c9a0",ec=INK,lw=1.2)); ax.text(0.86,0.36,"predict\n(about 130)",ha="center",va="center",fontsize=6.3)
ax.text(0.5,0.06,"each note is predicted once, by a model that never saw it",ha="center",fontsize=6.3,color=INK)
fig.savefig("fig_cv.pdf",bbox_inches="tight",pad_inches=0.03); plt.close(fig)

# results: micro / macro F1 at threshold 0.5
rows=[("TF-IDF + LR (English)",0.2478,0.1623,"#9aa5b1"),("PubMedBERT, English",0.7186,0.6592,BL),
 ("XLM-R, English",0.6636,0.5758,"#8a6bb0"),("XLM-R, Spanish",0.7333,0.6743,"#8a6bb0"),
 ("BETO, Spanish",0.8192,0.7868,OR),("Clinical RoBERTa, Spanish",0.8703,0.8565,GR),("Clinical RoBERTa, 2 seeds avg.",0.8807,0.8691,GR)]
fig,ax=plt.subplots(figsize=(3.45,2.9)); y=range(len(rows))
ax.barh([i-0.2 for i in y],[r[1] for r in rows],0.3,color=[r[3] for r in rows],ec=INK,lw=0.9)
ax.barh([i+0.2 for i in y],[r[2] for r in rows],0.3,color="white",ec=[r[3] for r in rows],lw=1.4)
for i,r in enumerate(rows):
    ax.text(r[1]+0.01,i-0.2,f"{r[1]:.3f}",va="center",fontsize=6.3); ax.text(r[2]+0.01,i+0.2,f"{r[2]:.3f}",va="center",fontsize=6.3)
ax.set_yticks(list(y)); ax.set_yticklabels([r[0] for r in rows],fontsize=6.8); ax.invert_yaxis(); ax.set_xlim(0,1.0)
ax.set_xlabel("F1 (filled bar: micro, open bar: macro)",fontsize=7); ax.tick_params(axis="x",labelsize=6.5)
for s in ("top","right"): ax.spines[s].set_visible(False)
fig.savefig("fig_f1.pdf",bbox_inches="tight",pad_inches=0.03); plt.close(fig)

# training behaviour: final official-test runs (585 fit notes, 64 checkpoint notes, seed 42)
es_loss=[0.3574,0.2233,0.1397,0.0670,0.0410,0.0254,0.0169,0.0118,0.0088,0.0060,0.0049,0.0036,0.0029,0.0023,0.0020]
es_val=[0.000,0.119,0.616,0.741,0.806,0.805,0.820,0.824,0.851,0.848,0.853,0.832,0.836,0.844,0.844]
en_loss=[0.2767,0.2534,0.2336,0.1779,0.1175,0.0763,0.0510,0.0361]
en_val=[0.000,0.000,0.096,0.385,0.619,0.680,0.679,0.711]
fig,(a1,a2)=plt.subplots(1,2,figsize=(3.45,1.8))
for ax,(l1,l2),yl in ((a1,(es_loss,en_loss),"training loss"),(a2,(es_val,en_val),"checkpoint macro-F1")):
    ax.plot(range(1,16),l1,color=GR,lw=1.4,marker="o",ms=2.2,label="Clinical RoBERTa, ES")
    ax.plot(range(1,9),l2,color=BL,lw=1.4,marker="s",ms=2.2,label="PubMedBERT, EN")
    ax.set_xlabel("epoch",fontsize=7); ax.set_ylabel(yl,fontsize=7); ax.tick_params(labelsize=6.5)
    for s in ("top","right"): ax.spines[s].set_visible(False)
a2.axvline(11,color=GR,lw=0.8,ls="--"); a2.axvline(8,color=BL,lw=0.8,ls=":")
a1.legend(fontsize=5.8,frameon=False,loc="upper right")
fig.tight_layout(pad=0.4)
fig.savefig("fig_training.pdf",bbox_inches="tight",pad_inches=0.03); plt.close(fig)
