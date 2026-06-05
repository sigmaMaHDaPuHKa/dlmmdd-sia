import os, io, gc, json, math, random, time
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import timm

SEED=1102; IMG=384; NC=10; MAXS=768; EPOCHS=15
OUT=Path("/kaggle/working"); OUT.mkdir(exist_ok=True, parents=True)
DEV="cuda" if torch.cuda.is_available() else "cpu"
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark=True

def find_root():
    comp="dlmmdd-workshop-synthetic-source-attribution-challenge"
    for r in [Path(f"/kaggle/input/competitions/{comp}/Data/Data"),
              Path(f"/kaggle/input/{comp}/Data/Data"),
              Path(f"/kaggle/input/competitions/{comp}/Data"),
              Path(f"/kaggle/input/{comp}/Data")]:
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
    def __init__(s,a=1,b=3,cp=0.0): s.a,s.b,s.cp=a,b,cp; s.ops=[s.jpeg,s.webp,s.jpeg_ai,s.rsz,s.crop,s.rot,s.gray,s.cb,s.blur,s.sr]; s.w=[.18,.14,.14,.15,.12,.09,.12,.08,.07,.11]
    def __call__(s,im):
        im=im.convert("RGB")
        if random.random()<s.cp: return im
        n=random.randint(s.a,s.b); idx=list(range(len(s.ops))); ws=s.w[:]
        for _ in range(n):
            j=random.choices(range(len(idx)),weights=[ws[k] for k in range(len(idx))],k=1)[0]
            op=s.ops[idx[j]]; idx.pop(j); ws.pop(j); im=op(im).convert("RGB"); im=s.lim(im)
        return im
    @staticmethod
    def lim(im):
        w,h=im.size; m=max(w,h)
        return im if m<=MAXS else im.resize((max(32,int(w*MAXS/m)),max(32,int(h*MAXS/m))),Image.BICUBIC)
    @staticmethod
    def jpeg(im):
        b=io.BytesIO(); im.save(b,format="JPEG",quality=random.randint(24,95),subsampling=random.choice([0,1,2])); b.seek(0); o=Image.open(b).convert("RGB"); o.load(); return o
    @staticmethod
    def webp(im):
        b=io.BytesIO(); im.save(b,format="WEBP",quality=random.randint(20,95),method=4); b.seek(0); o=Image.open(b).convert("RGB"); o.load(); return o
    @staticmethod
    def crop(im):
        w,h=im.size; sc=random.uniform(.58,.96); cw,ch=int(w*sc),int(h*sc)
        dx=max(1,int((w-cw)*.18)); dy=max(1,int((h-ch)*.18)); cx=w//2+random.randint(-dx,dx); cy=h//2+random.randint(-dy,dy)
        l=min(max(0,cx-cw//2),w-cw); t=min(max(0,cy-ch//2),h-ch); return im.crop((l,t,l+cw,t+ch))
    @staticmethod
    def rsz(im):
        w,h=im.size; sc=random.uniform(.35,.98) if random.random()<.75 else random.uniform(1.03,1.55)
        sx=sc*random.uniform(.88,1.08) if random.random()<.3 else sc; sy=sc*random.uniform(.88,1.08) if random.random()<.3 else sc
        return im.resize((max(32,int(w*sx)),max(32,int(h*sy))),random.choice([Image.BILINEAR,Image.BICUBIC,Image.LANCZOS]))
    @staticmethod
    def rot(im):
        w,h=im.size; a=random.uniform(-8,8); r=im.rotate(a,resample=Image.BICUBIC,expand=True)
        th=abs(math.radians(a)); ss=min(.98,max(.86,1/(math.cos(th)+math.sin(th)))); rw,rh=r.size; cw,ch=int(w*ss),int(h*ss)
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
        b=io.BytesIO(); t.save(b,format="JPEG",quality=random.randint(35,92),subsampling=random.choice([0,1,2])); b.seek(0); o=Image.open(b).convert("RGB"); o.load(); return o

BIC=transforms.InterpolationMode.BICUBIC
def train_tfm(mean,std):
    d=Deg(1,3,cp=0.12)
    return transforms.Compose([transforms.Lambda(lambda im:d(im)),
        transforms.Resize((IMG+32,IMG+32),interpolation=BIC,antialias=True),
        transforms.RandomResizedCrop(IMG,scale=(.9,1.),ratio=(.94,1.06),interpolation=BIC,antialias=True),
        transforms.RandomHorizontalFlip(.5),transforms.ToTensor(),transforms.Normalize(mean,std)])
def eval_tfm(mean,std,corrupt):
    st=[]
    if corrupt: d=Deg(1,3,cp=0.0); st.append(transforms.Lambda(lambda im:d(im)))
    st+=[transforms.Resize((IMG,IMG),interpolation=BIC,antialias=True),transforms.ToTensor(),transforms.Normalize(mean,std)]
    return transforms.Compose(st)

class DS(Dataset):
    def __init__(s,df,t): s.df=df.reset_index(drop=True); s.t=t
    def __len__(s): return len(s.df)
    def __getitem__(s,i):
        r=s.df.iloc[i]
        with Image.open(rp(r["path"])) as im: im=im.convert("RGB")
        return s.t(im), int(r["y"])
def ld(ds,sh,bs=24,w=2):
    g=torch.Generator(); g.manual_seed(SEED)
    return DataLoader(ds,batch_size=bs,shuffle=sh,num_workers=w,pin_memory=True,generator=g)

@torch.no_grad()
def ev(model,df,tfm,reps=1):
    model.eval(); lab=df["y"].to_numpy(); acc=0; allg=None
    for _ in range(reps):
        lg=[]
        for x,y in ld(DS(df,tfm),False,32):
            x=x.to(DEV);
            if DEV=="cuda": x=x.contiguous(memory_format=torch.channels_last)
            o=model(x); o=(o+model(torch.flip(x,dims=[3])))/2
            lg.append(o.float().cpu().numpy())
        lg=np.vstack(lg); allg=lg if allg is None else allg+lg
    return accuracy_score(lab,(allg/reps).argmax(1))

df=pd.read_csv(ROOT/"training.csv")
tr,ho=train_test_split(df,test_size=.10,stratify=df["y"],random_state=SEED)
tr=tr.reset_index(drop=True); ho=ho.reset_index(drop=True)
print("train",tr.shape,"holdout",ho.shape,"dev",DEV,flush=True)

name="tf_efficientnetv2_s.in21k_ft_in1k"
probe=timm.create_model(name,pretrained=True,num_classes=NC); dc=timm.data.resolve_model_data_config(probe); mean,std=dc["mean"],dc["std"]; del probe; gc.collect()
model=timm.create_model(name,pretrained=True,num_classes=NC).to(memory_format=torch.channels_last).to(DEV)
head=set(); hp=[]
for n in ["classifier","head","fc"]:
    l=getattr(model,n,None)
    if l is not None:
        for p in l.parameters(): head.add(id(p)); hp.append(p)
bp=[p for p in model.parameters() if id(p) not in head]
opt=torch.optim.AdamW([{"params":bp,"lr":1e-4},{"params":hp,"lr":4e-4}],weight_decay=1e-4)
trl=ld(DS(tr,train_tfm(mean,std)),True,24)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS*len(trl),eta_min=1e-6)
scaler=torch.amp.GradScaler(DEV,enabled=DEV=="cuda"); lossf=nn.CrossEntropyLoss(label_smoothing=0.06)
ct=eval_tfm(mean,std,False); dt=eval_tfm(mean,std,True)
rows=[]; t0=time.time()
for ep in range(1,EPOCHS+1):
    model.train()
    for x,y in trl:
        x=x.to(DEV); y=y.to(DEV)
        if DEV=="cuda": x=x.contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=DEV,enabled=DEV=="cuda"):
            o=model(x); loss=lossf(o,y)
        scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),1.0)
        old=scaler.get_scale(); scaler.step(opt); scaler.update()
        if scaler.get_scale()>=old: sch.step()
    ca=ev(model,ho,ct,1); da=ev(model,ho,dt,2)
    rows.append({"epoch":ep,"clean_val":ca,"corrupt_val":da})
    pd.DataFrame(rows).to_csv(OUT/"epoch_curve.csv",index=False)
    print(f"epoch {ep}/{EPOCHS} clean={ca:.4f} corrupt={da:.4f} t={(time.time()-t0)/3600:.2f}h",flush=True)
print("DONE",flush=True)
