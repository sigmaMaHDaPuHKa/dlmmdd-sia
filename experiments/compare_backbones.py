import os, io, gc, json, math, random, time, traceback
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import timm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

SEED=1102; IMG=384; NC=10; MAXS=768; EPOCHS=5; EVAL_REPEATS=5
TIME_BUDGET=10.5*3600
OUT=Path("/kaggle/working"); OUT.mkdir(exist_ok=True, parents=True)
DEV="cuda" if torch.cuda.is_available() else "cpu"
T0=time.time()
def el(): return time.time()-T0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark=True
SRC=["AuraFlow","Freepik","Lumina","Photon","Pixart","Playground2.5","SD3","SD3.5","SDXL-Turbo","Hunyuan"]

def find_root():
    comp="dlmmdd-workshop-synthetic-source-attribution-challenge"
    for r in [Path(f"/kaggle/input/competitions/{comp}/Data/Data"),Path(f"/kaggle/input/{comp}/Data/Data"),
              Path(f"/kaggle/input/competitions/{comp}/Data"),Path(f"/kaggle/input/{comp}/Data")]:
        if (r/"training.csv").exists(): return r
    for p in Path("/kaggle/input").rglob("training.csv"): return p.parent
    raise FileNotFoundError
ROOT=find_root(); PAR=ROOT.parent
def rp(v):
    s=str(v).replace("\\","/"); b=Path(s).name
    for c in [Path(s),ROOT/s,PAR/s,ROOT/"Training"/b,ROOT/"Test"/b,PAR/"Data"/"Training"/b,PAR/"Data"/"Test"/b]:
        if c.exists(): return c
    raise FileNotFoundError(v)

class Deg:
    """Apply EXACTLY n_ops distinct operators (n in [a,b]); clean_prob to skip."""
    def __init__(s,a=1,b=3,cp=0.0): s.a,s.b,s.cp=a,b,cp; s.ops=[s.jpeg,s.webp,s.jpeg_ai,s.rsz,s.crop,s.rot,s.gray,s.cb,s.blur,s.sr]; s.w=[.18,.14,.14,.15,.12,.09,.12,.08,.07,.11]
    def __call__(s,im):
        im=im.convert("RGB")
        if s.cp>0 and random.random()<s.cp: return im
        n=random.randint(s.a,s.b); idx=list(range(len(s.ops))); ws=s.w[:]
        for _ in range(n):
            j=random.choices(range(len(idx)),weights=[ws[k] for k in range(len(idx))],k=1)[0]
            op=s.ops[idx[j]]; idx.pop(j); ws.pop(j); im=op(im).convert("RGB"); im=s.lim(im)
        return im
    @staticmethod
    def lim(im):
        w,h=im.size; m=max(w,h); return im if m<=MAXS else im.resize((max(32,int(w*MAXS/m)),max(32,int(h*MAXS/m))),Image.BICUBIC)
    @staticmethod
    def jpeg(im):
        b=io.BytesIO(); im.save(b,"JPEG",quality=random.randint(24,95),subsampling=random.choice([0,1,2])); b.seek(0); o=Image.open(b).convert("RGB"); o.load(); return o
    @staticmethod
    def webp(im):
        b=io.BytesIO(); im.save(b,"WEBP",quality=random.randint(20,95),method=4); b.seek(0); o=Image.open(b).convert("RGB"); o.load(); return o
    @staticmethod
    def crop(im):
        w,h=im.size; sc=random.uniform(.58,.96); cw,ch=int(w*sc),int(h*sc); dx=max(1,int((w-cw)*.18)); dy=max(1,int((h-ch)*.18))
        cx=w//2+random.randint(-dx,dx); cy=h//2+random.randint(-dy,dy); l=min(max(0,cx-cw//2),w-cw); t=min(max(0,cy-ch//2),h-ch); return im.crop((l,t,l+cw,t+ch))
    @staticmethod
    def rsz(im):
        w,h=im.size; sc=random.uniform(.35,.98) if random.random()<.75 else random.uniform(1.03,1.55)
        sx=sc*random.uniform(.88,1.08) if random.random()<.3 else sc; sy=sc*random.uniform(.88,1.08) if random.random()<.3 else sc
        return im.resize((max(32,int(w*sx)),max(32,int(h*sy))),random.choice([Image.BILINEAR,Image.BICUBIC,Image.LANCZOS]))
    @staticmethod
    def rot(im):
        w,h=im.size; a=random.uniform(-8,8); r=im.rotate(a,resample=Image.BICUBIC,expand=True); th=abs(math.radians(a)); ss=min(.98,max(.86,1/(math.cos(th)+math.sin(th)))); rw,rh=r.size; cw,ch=int(w*ss),int(h*ss)
        return r.crop(((rw-cw)//2,(rh-ch)//2,(rw-cw)//2+cw,(rh-ch)//2+ch))
    @staticmethod
    def cb(im):
        im=ImageEnhance.Brightness(im).enhance(random.uniform(.7,1.3)); im=ImageEnhance.Contrast(im).enhance(random.uniform(.7,1.35))
        return ImageEnhance.Color(im).enhance(random.uniform(.75,1.2)) if random.random()<.25 else im
    @staticmethod
    def blur(im): return im.filter(ImageFilter.GaussianBlur(radius=random.uniform(.25,2.2)))
    @staticmethod
    def gray(im):
        g=ImageOps.grayscale(im).convert("RGB"); return g if random.random()<.82 else Image.blend(im,g,alpha=random.uniform(.7,.96))
    @staticmethod
    def sr(im):
        w,h=im.size; ds=random.uniform(.32,.7); low=im.resize((max(32,int(w*ds)),max(32,int(h*ds))),random.choice([Image.BILINEAR,Image.BICUBIC]))
        uf=random.choice([1.,1.25,1.5,2.]); up=low.resize((max(32,int(w*uf)),max(32,int(h*uf))),Image.LANCZOS)
        up=up.filter(ImageFilter.UnsharpMask(radius=random.uniform(.8,1.6),percent=random.randint(80,180),threshold=2))
        return up.filter(ImageFilter.SMOOTH_MORE) if random.random()<.35 else up
    @staticmethod
    def jpeg_ai(im):
        w,h=im.size; sc=random.uniform(.45,.95); t=im.resize((max(32,int(w*sc)),max(32,int(h*sc))),Image.BICUBIC)
        rs=random.choice([.75,.9,1.,1.15]); t=t.resize((max(32,int(w*rs)),max(32,int(h*rs))),Image.BICUBIC)
        if random.random()<.7: t=t.filter(ImageFilter.SMOOTH)
        b=io.BytesIO(); t.save(b,"JPEG",quality=random.randint(35,92),subsampling=random.choice([0,1,2])); b.seek(0); o=Image.open(b).convert("RGB"); o.load(); return o

BIC=transforms.InterpolationMode.BICUBIC
def train_tfm(mean,std):
    d=Deg(1,3,cp=0.12)
    return transforms.Compose([transforms.Lambda(lambda im:d(im)),
        transforms.Resize((IMG+32,IMG+32),interpolation=BIC,antialias=True),
        transforms.RandomResizedCrop(IMG,scale=(.9,1.),ratio=(.94,1.06),interpolation=BIC,antialias=True),
        transforms.RandomHorizontalFlip(.5),transforms.ToTensor(),transforms.Normalize(mean,std)])
def eval_tfm(mean,std,deg):
    st=[transforms.Lambda(lambda im:deg(im))] if deg is not None else []
    st+=[transforms.Resize((IMG,IMG),interpolation=BIC,antialias=True),transforms.ToTensor(),transforms.Normalize(mean,std)]
    return transforms.Compose(st)

class DS(Dataset):
    def __init__(s,df,t): s.df=df.reset_index(drop=True); s.t=t
    def __len__(s): return len(s.df)
    def __getitem__(s,i):
        r=s.df.iloc[i]
        with Image.open(rp(r["path"])) as im: im=im.convert("RGB")
        return s.t(im), int(r["y"])

def mk_model(name):
    m=timm.create_model(name,pretrained=True,num_classes=NC)
    if DEV=="cuda": m=m.to(memory_format=torch.channels_last)
    return m.to(DEV)
def dcfg(name):
    p=timm.create_model(name,pretrained=True,num_classes=NC); c=timm.data.resolve_model_data_config(p); del p; gc.collect(); return c["mean"],c["std"]
def pgroups(m):
    hid=set(); hp=[]
    for n in ["classifier","head","fc"]:
        l=getattr(m,n,None)
        if l is not None:
            for p in l.parameters(): hid.add(id(p)); hp.append(p)
    bp=[p for p in m.parameters() if id(p) not in hid]; return [{"params":bp,"lr":1e-4},{"params":hp,"lr":4e-4}]

def train(name,df,bs,workers=2):
    mean,std=dcfg(name); m=mk_model(name)
    trl=DataLoader(DS(df,train_tfm(mean,std)),batch_size=bs,shuffle=True,num_workers=workers,pin_memory=True)
    opt=torch.optim.AdamW(pgroups(m),weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS*len(trl),eta_min=1e-6)
    sc=torch.amp.GradScaler(DEV,enabled=DEV=="cuda"); lf=nn.CrossEntropyLoss(label_smoothing=0.06)
    for ep in range(1,EPOCHS+1):
        m.train(); tot=cor=0; ls=0.
        for x,y in trl:
            x=x.to(DEV); y=y.to(DEV)
            if DEV=="cuda": x=x.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEV,enabled=DEV=="cuda"): o=m(x); loss=lf(o,y)
            sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(m.parameters(),1.0)
            old=sc.get_scale(); sc.step(opt); sc.update()
            if sc.get_scale()>=old: sch.step()
            bs_=y.size(0); tot+=bs_; ls+=loss.item()*bs_; cor+=(o.detach().argmax(1)==y).sum().item()
        print(f"   [{name}] ep{ep}/{EPOCHS} loss={ls/tot:.4f} acc={cor/tot:.4f} t={el()/3600:.2f}h",flush=True)
    return m,(mean,std)

@torch.no_grad()
def run_probs(m,df,tfm):
    m.eval(); P=[]
    dl=DataLoader(DS(df,tfm),batch_size=32,shuffle=False,num_workers=0,pin_memory=True)
    for x,_ in dl:
        x=x.to(DEV)
        if DEV=="cuda": x=x.contiguous(memory_format=torch.channels_last)
        p=torch.softmax(m(x),1)+torch.softmax(m(torch.flip(x,dims=[3])),1)
        P.append((p/2).float().cpu().numpy())
    return np.vstack(P)

@torch.no_grad()
def probs_by_step(m,df,mean,std,k):
    if k==0: return run_probs(m,df,eval_tfm(mean,std,None))
    acc=np.zeros((len(df),NC))
    for r in range(EVAL_REPEATS):
        random.seed(20250000+k*1000+r)
        acc+=run_probs(m,df,eval_tfm(mean,std,Deg(k,k,cp=0.0)))
    return acc/EVAL_REPEATS

df=pd.read_csv(ROOT/"training.csv")
tr,ho=train_test_split(df,test_size=.10,stratify=df["y"],random_state=SEED)
tr=tr.reset_index(drop=True); ho=ho.reset_index(drop=True); ylab=ho["y"].to_numpy()
print("train",tr.shape,"holdout",ho.shape,"dev",DEV,flush=True)

MODELS=[("ResNet-50","resnet50",32),
        ("XceptionNet","legacy_xception",24),
        ("ConvNeXt-Tiny","convnext_tiny.fb_in22k_ft_in1k_384",24),
        ("EfficientNetV2-S","tf_efficientnetv2_s.in21k_ft_in1k",24)]
STEPS=[0,1,2,3]
probs={}
results={"meta":{"holdout":len(ho),"eval_repeats":EVAL_REPEATS,"epochs":EPOCHS},"balanced_acc":{}}

for disp,name,bs in MODELS:
    if el()>TIME_BUDGET: print("time budget, skip",name,flush=True); continue
    try:
        print(f"\n=== train {disp} ({name}) ===",flush=True)
        m,(mean,std)=train(name,tr,bs)
        pk={}
        for k in STEPS:
            pp=probs_by_step(m,ho,mean,std,k); pk[k]=pp
            ba=balanced_accuracy_score(ylab,pp.argmax(1))
            results["balanced_acc"].setdefault(disp,{})[f"{k}step"]=ba
            print(f"   {disp} {k}-step balanced_acc={ba:.4f}",flush=True)
        probs[disp]=pk
        np.save(OUT/f"probs_{name.split('.')[0]}.npy", np.stack([pk[k] for k in STEPS]))
        del m; gc.collect(); torch.cuda.empty_cache()
        json.dump(results,open(OUT/"results.json","w"),indent=2)
    except Exception as e:
        results.setdefault("errors",{})[disp]=traceback.format_exc(); json.dump(results,open(OUT/"results.json","w"),indent=2)
        print(f"{disp} FAILED:",e,flush=True)

def ens(names,label):
    have=[n for n in names if n in probs]
    if len(have)<2: return
    for k in STEPS:
        pp=np.mean([probs[n][k] for n in have],axis=0)
        results["balanced_acc"].setdefault(label,{})[f"{k}step"]=balanced_accuracy_score(ylab,pp.argmax(1))
    results.setdefault("ensemble_members",{})[label]=have
ens(["ConvNeXt-Tiny","EfficientNetV2-S"],"Ens (ConvNeXt+EffV2)")
ens(["ResNet-50","XceptionNet","ConvNeXt-Tiny","EfficientNetV2-S"],"Ens (all)")
json.dump(results,open(OUT/"results.json","w"),indent=2)

rows=[]
order=[d for d,_,_ in MODELS]+["Ens (ConvNeXt+EffV2)","Ens (all)"]
for r in order:
    if r in results["balanced_acc"]:
        d=results["balanced_acc"][r]; rows.append({"model":r,"Plain":d.get("0step"),"1step":d.get("1step"),"2step":d.get("2step"),"3step":d.get("3step")})
tab=pd.DataFrame(rows); tab.to_csv(OUT/"balanced_acc_by_steps.csv",index=False); print(tab.to_string(index=False),flush=True)

BLUE="#4C72B0"; pal=["#999999","#8c6bb1","#41ab5d","#4C72B0","#C44E52","#dd8452"]
plt.rcParams.update({"font.size":13,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(figsize=(7.8,5.0))
for i,r in enumerate(order):
    if r not in results["balanced_acc"]: continue
    d=results["balanced_acc"][r]; ys=[d.get(f"{k}step") for k in STEPS]
    ls="--" if r.startswith("Ens") else "-"; lw=2.6 if r.startswith("Ens") else 1.8
    ax.plot(STEPS,ys,marker="o",ls=ls,lw=lw,ms=6,color=pal[i%len(pal)],label=r)
ax.set_xticks(STEPS); ax.set_xticklabels(["Plain","1 step","2 steps","3 steps"])
ax.set_ylabel("balanced accuracy"); ax.set_title("Closed-set attribution vs. post-processing depth")
ax.grid(alpha=0.3); ax.legend(frameon=False,fontsize=10)
fig.tight_layout(); fig.savefig(OUT/"fig_degradation_curve.png",dpi=200,bbox_inches="tight"); plt.close(fig); print("curve ok",flush=True)

if "ConvNeXt-Tiny" in probs and "EfficientNetV2-S" in probs:
    pe=np.mean([probs["ConvNeXt-Tiny"][3],probs["EfficientNetV2-S"][3]],axis=0); pr=pe.argmax(1)
    cm=confusion_matrix(ylab,pr,labels=list(range(NC))).astype(float); cmn=cm/cm.sum(1,keepdims=True).clip(min=1)
    fig,ax=plt.subplots(figsize=(6.4,5.6)); im=ax.imshow(cmn,cmap="Blues",vmin=0,vmax=1)
    ax.set_xticks(range(NC)); ax.set_yticks(range(NC)); ax.set_xticklabels(SRC,rotation=45,ha="right",fontsize=8); ax.set_yticklabels(SRC,fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ba3=balanced_accuracy_score(ylab,pr); ax.set_title(f"Ensemble (ConvNeXt+EffV2), 3-step (bal.acc={ba3:.3f})",fontsize=10)
    for i in range(NC):
        for j in range(NC):
            if cmn[i,j]>0.02: ax.text(j,i,f"{cmn[i,j]:.2f}",ha="center",va="center",fontsize=6,color="white" if cmn[i,j]>0.5 else "black")
    fig.colorbar(im,fraction=0.046,pad=0.04); fig.tight_layout(); fig.savefig(OUT/"fig_confusion_ensemble.png",dpi=200,bbox_inches="tight"); plt.close(fig); print("confusion ok",flush=True)

results["meta"]["runtime_h"]=el()/3600; json.dump(results,open(OUT/"results.json","w"),indent=2)
print("DONE",f"{el()/3600:.2f}h",flush=True)
