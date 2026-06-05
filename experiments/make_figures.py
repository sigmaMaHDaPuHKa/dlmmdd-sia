import os
import json, math
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ART = Path(os.environ.get("DLMMDD_ARTIFACTS", "artifacts"))
AA = ART / "analysis"
OE = ART / "epochs"
OC = ART / "compare"
FIG = Path(os.environ.get("DLMMDD_FIGURES", "figures")); FIG.mkdir(parents=True, exist_ok=True)

BLUE="#1f77b4"; ORANGE="#ff7f0e"; GREEN="#2ca02c"; RED="#d62728"; PURPLE="#9467bd"; BROWN="#8c564b"
BOX_FILL="#d6e4f0"; BOX_EDGE="#1f5b8a"; HL_FILL="#ffe3c2"; HL_EDGE="#cc6f1a"
plt.rcParams.update({
    "font.family":"serif","font.serif":["Times New Roman","DejaVu Serif","serif"],
    "mathtext.fontset":"stix",
    "font.size":14,"axes.titlesize":15,"axes.labelsize":14,"legend.fontsize":12,
    "xtick.labelsize":12,"ytick.labelsize":12,
    "axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#444444","axes.linewidth":0.9,
    "figure.dpi":200,"savefig.bbox":"tight","axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.6,
})

def hist2(ax,a,b,bins,xlabel,title,logy=False):
    ax.hist(a,bins=bins,alpha=0.65,label="train",color=BLUE,density=True,edgecolor="white",lw=0.3)
    ax.hist(b,bins=bins,alpha=0.65,label="test",color=ORANGE,density=True,edgecolor="white",lw=0.3)
    ax.set_xlabel(xlabel); ax.set_ylabel("density"); ax.set_title(title); ax.grid(False)
    if logy: ax.set_yscale("log")
    ax.legend(frameon=False)

tr=pd.read_csv(AA/"all_train_dims_sizes.csv"); te=pd.read_csv(AA/"all_test_dims_sizes.csv")
fig,ax=plt.subplots(1,2,figsize=(13,4.4))
hist2(ax[0],np.maximum(tr.w,tr.h),np.maximum(te.w,te.h),np.linspace(150,2100,40),"max(width, height) [px]","Image size")
cap=np.percentile(pd.concat([tr.bytes,te.bytes])/1024,99)
hist2(ax[1],tr.bytes/1024,te.bytes/1024,np.linspace(0,cap,40),"file size [KB]","File size")
fig.tight_layout(); fig.savefig(FIG/"fig_size_shift.png"); plt.close(fig); print("size ok")

m=pd.read_csv(AA/"sample_metrics.csv"); trm=m[m.split=="train"]; tem=m[m.split=="test"]
fig,ax=plt.subplots(1,2,figsize=(13,4.4))
hist2(ax[0],trm.gray_ratio,tem.gray_ratio,np.linspace(0,1,40),"grayscale ratio","Grayscale content",logy=True)
mx=max(trm.saturation.max(),tem.saturation.max())
hist2(ax[1],trm.saturation,tem.saturation,np.linspace(0,mx,40),"saturation","Saturation")
fig.tight_layout(); fig.savefig(FIG/"fig_lowlevel_shift.png"); plt.close(fig); print("lowlevel ok")

d=pd.read_csv(OE/"epoch_curve.csv")
fig,ax=plt.subplots(figsize=(8.4,4.8))
ax.plot(d.epoch,d.clean_val,"o-",color=BLUE,lw=2.4,ms=7,label="clean hold-out")
ax.plot(d.epoch,d.corrupt_val,"s--",color=ORANGE,lw=2.4,ms=7,label="degraded hold-out")
ax.set_xlabel("training epochs"); ax.set_ylabel("balanced accuracy")
ax.set_title("Hold-out accuracy vs. training length (EfficientNetV2-S)")
ax.set_xticks(d.epoch); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG/"fig_epochs_curve.png"); plt.close(fig); print("epochs ok")

R=json.load(open(OC/"results.json"))["balanced_acc"]
STEPS=[0,1,2,3]; xlbl=["Plain","1 step","2 steps","3 steps"]
style={"ResNet-50":(BROWN,"-","o",2.0),"XceptionNet":(PURPLE,"-","o",2.0),
       "ConvNeXt-Tiny":(GREEN,"-","o",2.2),"EfficientNetV2-S":(BLUE,"-","o",2.2),
       "Ens (ConvNeXt+EffV2)":(RED,"--","D",3.0),"Ens (all)":(ORANGE,"--","s",2.6)}
def ci95(p,n=700):
    return 1.96*((p*(1-p)/n)**0.5)
fig,ax=plt.subplots(figsize=(10.0,6.0))
for name,(c,ls,mk,lw) in style.items():
    if name not in R: continue
    ys=[R[name].get(f"{k}step") for k in STEPS]
    lab=name.replace("Ens (","Ens. (")
    ax.plot(STEPS,ys,marker=mk,ls=ls,lw=lw,ms=8,color=c,label=lab)
    if name=="Ens (ConvNeXt+EffV2)":
        lo=[y-ci95(y) for y in ys]; hi=[y+ci95(y) for y in ys]
        ax.fill_between(STEPS,lo,hi,color=c,alpha=0.15,lw=0)
ax.set_xticks(STEPS); ax.set_xticklabels(xlbl)
ax.set_ylabel("balanced accuracy"); ax.set_title("Closed-set attribution vs. post-processing depth")
ax.legend(frameon=False,fontsize=12,ncol=2,loc="lower left")
fig.tight_layout(); fig.savefig(FIG/"fig_degradation_curve.png"); plt.close(fig); print("degradation ok")

PB_FILL="#eef4fb"; PB_EDGE="#2f6da3"; PH_FILL="#fdecd6"; PH_EDGE="#d9821e"; ARR="#6b8197"
BH=13.0
def box(ax,x,y,w,h,txt,hl=False):
    fc=PH_FILL if hl else PB_FILL; ec=PH_EDGE if hl else PB_EDGE
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.25,rounding_size=1.4",
                 fc=fc,ec=ec,lw=2.0,mutation_aspect=0.75))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=15,
            color="#143a5a" if not hl else "#7a4708",weight="bold" if hl else "normal")
def arrow(ax,x1,y,x2):
    ax.add_patch(FancyArrowPatch((x1,y),(x2,y),arrowstyle="-|>",mutation_scale=20,
                 color=ARR,lw=2.2,shrinkA=1,shrinkB=1))
def pill(ax,x,y,w,h,txt,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.2,rounding_size=2.6",
                 fc=color,ec="none"))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=14,color="white",weight="bold")

fig,ax=plt.subplots(figsize=(13,6.6)); ax.set_xlim(0,100); ax.set_ylim(0,40); ax.axis("off")
def row(y,label,items,color):
    pill(ax,0.5,y+(BH-9)/2,12,9,label,color)
    L=15.0; w=14.6; gap=(99.5-L-len(items)*w)/(len(items)+1); cx=[]
    for i,(txt,hl) in enumerate(items):
        x=L+gap+i*(w+gap); box(ax,x,y,w,BH,txt,hl=hl); cx.append((x,x+w))
    for i in range(len(items)-1): arrow(ax,cx[i][1],y+BH/2,cx[i+1][0])
    return cx
ax.text(50,38.2,"Post-processing-aware training and matched inference",
        ha="center",fontsize=17,style="italic",color="#333333")
ax.text(50,33.4,"disclosed test-time degradations are simulated during training at the original resolution (orange step)",
        ha="center",fontsize=12.5,color=PH_EDGE,style="italic")
row(17,"TRAIN",[("Clean train\nimage",False),("Degrade 1–3 ops\n@ original res",True),
                ("Resize 416 +\nrandom-resized\ncrop 384",False),("EfficientNet\nV2-S",False),
                ("Cross-entropy\nloss",False)],PB_EDGE)
row(1.5,"INFER",[("Degraded test\nimage",False),("Resize 384",False),
               ("EffV2-S\n(+ ConvNeXt)",False),("h-flip TTA\n(avg logits)",False),
               ("argmax →\nsource",False)],PH_EDGE)
fig.savefig(FIG/"fig_pipeline.png",pad_inches=0.06); plt.close(fig); print("pipeline ok")
print("DONE")
