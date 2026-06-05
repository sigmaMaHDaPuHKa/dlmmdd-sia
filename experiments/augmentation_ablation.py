import os, io, gc, json, math, random, time, traceback
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import timm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T_START = time.time()
TIME_BUDGET_S = 9.5 * 3600
SEED = 1102
IMG_SIZE = 384
NUM_CLASSES = 10
MAX_AUG_SIDE = 768
OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SOURCE_NAMES = ["AuraFlow","Freepik","Lumina","Photon","Pixart","Playground2.5",
                "SD3","SD3.5","SDXL-Turbo","Hunyuan"]

RESULTS = {"meta": {"device": DEVICE, "seed": SEED, "img_size": IMG_SIZE,
                    "time_budget_s": TIME_BUDGET_S}, "experiments": {}}

def elapsed():
    return time.time() - T_START

def budget_left():
    return TIME_BUDGET_S - elapsed()

def flush():
    with open(OUT / "results.json", "w") as f:
        json.dump(RESULTS, f, indent=2)
    print(f"[flush] t={elapsed()/3600:.2f}h results.json updated", flush=True)

def seed_everything(seed):
    random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

def find_data_root():
    comp = "dlmmdd-workshop-synthetic-source-attribution-challenge"
    cands = [Path(f"/kaggle/input/{comp}/Data/Data"),
             Path(f"/kaggle/input/competitions/{comp}/Data/Data"),
             Path(f"/kaggle/input/{comp}/Data"),
             Path(f"/kaggle/input/competitions/{comp}/Data")]
    for r in cands:
        if (r / "training.csv").exists():
            return r

    for base in [Path("/kaggle/input")]:
        for p in base.rglob("training.csv"):
            return p.parent
    raise FileNotFoundError("training.csv not found")

DATA_ROOT = find_data_root()
DATA_PARENT = DATA_ROOT.parent
print("DATA_ROOT:", DATA_ROOT, "| DEVICE:", DEVICE, flush=True)

def resolve_image_path(path_value):
    s = str(path_value).replace("\\", "/")
    base = Path(s).name
    for c in [Path(s), DATA_ROOT / s, DATA_PARENT / s,
              DATA_ROOT / "Training" / base, DATA_ROOT / "Test" / base,
              DATA_PARENT / "Data" / "Training" / base,
              DATA_PARENT / "Data" / "Test" / base]:
        if c.exists():
            return c
    raise FileNotFoundError(f"image not found: {path_value}")

class TestSetPostProcess:
    def __init__(self, min_ops=1, max_ops=3, clean_prob=0.0):
        self.min_ops, self.max_ops, self.clean_prob = min_ops, max_ops, clean_prob
        self.ops = [
            (self.jpeg_compression, 0.18), (self.webp_compression, 0.14),
            (self.jpeg_ai_compression_like, 0.14), (self.resizing, 0.15),
            (self.random_central_crop, 0.12), (self.small_rotation_aspect_crop, 0.09),
            (self.grayscale, 0.12), (self.contrast_brightness, 0.08),
            (self.gaussian_blur, 0.07), (self.ai_super_resolution_like, 0.11)]
    def __call__(self, img):
        img = img.convert("RGB")
        if random.random() < self.clean_prob:
            return img
        n = random.randint(self.min_ops, self.max_ops)
        choices = self.ops.copy()
        for _ in range(n):
            w = [w for _, w in choices]
            idx = random.choices(range(len(choices)), weights=w, k=1)[0]
            op, _ = choices.pop(idx)
            img = op(img).convert("RGB")
            img = self.limit_side(img)
        return img
    @staticmethod
    def limit_side(img):
        w, h = img.size; m = max(w, h)
        if m <= MAX_AUG_SIDE: return img
        s = MAX_AUG_SIDE / m
        return img.resize((max(32, int(w*s)), max(32, int(h*s))), Image.BICUBIC)
    @staticmethod
    def jpeg_compression(img):
        q = random.randint(24, 95); buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q, subsampling=random.choice([0,1,2]))
        buf.seek(0); o = Image.open(buf).convert("RGB"); o.load(); return o
    @staticmethod
    def webp_compression(img):
        q = random.randint(20, 95); buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=q, method=4)
        buf.seek(0); o = Image.open(buf).convert("RGB"); o.load(); return o
    @staticmethod
    def random_central_crop(img):
        w, h = img.size; sc = random.uniform(0.58, 0.96)
        cw, ch = int(w*sc), int(h*sc)
        mdx = max(1, int((w-cw)*0.18)); mdy = max(1, int((h-ch)*0.18))
        cx = w//2 + random.randint(-mdx, mdx); cy = h//2 + random.randint(-mdy, mdy)
        left = min(max(0, cx-cw//2), w-cw); top = min(max(0, cy-ch//2), h-ch)
        return img.crop((left, top, left+cw, top+ch))
    @staticmethod
    def resizing(img):
        w, h = img.size
        sc = random.uniform(0.35,0.98) if random.random()<0.75 else random.uniform(1.03,1.55)
        sx = sc*random.uniform(0.88,1.08) if random.random()<0.30 else sc
        sy = sc*random.uniform(0.88,1.08) if random.random()<0.30 else sc
        return img.resize((max(32,int(w*sx)), max(32,int(h*sy))),
                          random.choice([Image.BILINEAR, Image.BICUBIC, Image.LANCZOS]))
    @staticmethod
    def small_rotation_aspect_crop(img):
        w, h = img.size; ang = random.uniform(-8, 8)
        rot = img.rotate(ang, resample=Image.BICUBIC, expand=True)
        th = abs(math.radians(ang)); ss = 1.0/(math.cos(th)+math.sin(th))
        ss = min(0.98, max(0.86, ss)); rw, rh = rot.size
        cw, ch = int(w*ss), int(h*ss)
        return rot.crop((max(0,(rw-cw)//2), max(0,(rh-ch)//2),
                         max(0,(rw-cw)//2)+cw, max(0,(rh-ch)//2)+ch))
    @staticmethod
    def contrast_brightness(img):
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.70,1.30))
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.70,1.35))
        if random.random()<0.25: img = ImageEnhance.Color(img).enhance(random.uniform(0.75,1.20))
        return img
    @staticmethod
    def gaussian_blur(img):
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.25,2.2)))
    @staticmethod
    def grayscale(img):
        g = ImageOps.grayscale(img).convert("RGB")
        if random.random()<0.82: return g
        return Image.blend(img, g, alpha=random.uniform(0.70,0.96))
    @staticmethod
    def ai_super_resolution_like(img):
        w, h = img.size; ds = random.uniform(0.32,0.70)
        low = img.resize((max(32,int(w*ds)), max(32,int(h*ds))),
                         random.choice([Image.BILINEAR, Image.BICUBIC]))
        uf = random.choice([1.0,1.25,1.5,2.0])
        up = low.resize((max(32,int(w*uf)), max(32,int(h*uf))), Image.LANCZOS)
        up = up.filter(ImageFilter.UnsharpMask(radius=random.uniform(0.8,1.6),
                       percent=random.randint(80,180), threshold=2))
        if random.random()<0.35: up = up.filter(ImageFilter.SMOOTH_MORE)
        return up
    @staticmethod
    def jpeg_ai_compression_like(img):
        w, h = img.size; sc = random.uniform(0.45,0.95)
        tmp = img.resize((max(32,int(w*sc)), max(32,int(h*sc))), Image.BICUBIC)
        rs = random.choice([0.75,0.90,1.0,1.15])
        tmp = tmp.resize((max(32,int(w*rs)), max(32,int(h*rs))), Image.BICUBIC)
        if random.random()<0.70: tmp = tmp.filter(ImageFilter.SMOOTH)
        buf = io.BytesIO(); tmp.save(buf, format="JPEG", quality=random.randint(35,92),
                                     subsampling=random.choice([0,1,2]))
        buf.seek(0); o = Image.open(buf).convert("RGB"); o.load(); return o

SINGLE_OPS = {
    "jpeg": TestSetPostProcess.jpeg_compression, "webp": TestSetPostProcess.webp_compression,
    "jpeg_ai": TestSetPostProcess.jpeg_ai_compression_like, "resize": TestSetPostProcess.resizing,
    "crop": TestSetPostProcess.random_central_crop, "rotate": TestSetPostProcess.small_rotation_aspect_crop,
    "grayscale": TestSetPostProcess.grayscale, "contrast": TestSetPostProcess.contrast_brightness,
    "blur": TestSetPostProcess.gaussian_blur, "superres": TestSetPostProcess.ai_super_resolution_like}

BICUBIC = transforms.InterpolationMode.BICUBIC

def build_train_tfms(mean, std, aug_mode):
    norm = transforms.Normalize(mean, std)
    if aug_mode == "clean":
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=BICUBIC, antialias=True),
            transforms.RandomHorizontalFlip(0.5), transforms.ToTensor(), norm])
    if aug_mode == "after_resize":
        deg = TestSetPostProcess(1, 3, clean_prob=0.12)
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=BICUBIC, antialias=True),
            transforms.Lambda(lambda im: deg(im)),
            transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=BICUBIC, antialias=True),
            transforms.RandomHorizontalFlip(0.5), transforms.ToTensor(), norm])

    deg = TestSetPostProcess(1, 3, clean_prob=0.12)
    return transforms.Compose([
        transforms.Lambda(lambda im: deg(im)),
        transforms.Resize((IMG_SIZE+32, IMG_SIZE+32), interpolation=BICUBIC, antialias=True),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.90,1.0), ratio=(0.94,1.06),
                                     interpolation=BICUBIC, antialias=True),
        transforms.RandomHorizontalFlip(0.5), transforms.ToTensor(), norm])

def build_eval_tfms(mean, std, corrupt=False, single_op=None):
    norm = transforms.Normalize(mean, std)
    steps = []
    if single_op is not None:
        steps.append(transforms.Lambda(lambda im: single_op(im.convert("RGB")).convert("RGB")))
    elif corrupt:
        deg = TestSetPostProcess(1, 3, clean_prob=0.0)
        steps.append(transforms.Lambda(lambda im: deg(im)))
    steps += [transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=BICUBIC, antialias=True),
              transforms.ToTensor(), norm]
    return transforms.Compose(steps)

class SIADataset(Dataset):
    def __init__(self, df, tfm, with_label=True):
        self.df = df.reset_index(drop=True); self.tfm = tfm; self.with_label = with_label
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(resolve_image_path(row["path"])) as im:
            im = im.convert("RGB")
        x = self.tfm(im)
        if self.with_label:
            return x, int(row["y"])
        return x, int(row["ID"])

def loader(ds, shuffle, bs, workers=2):
    g = torch.Generator(); g.manual_seed(SEED)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, persistent_workers=False, generator=g, drop_last=False)

def make_model(name):
    m = timm.create_model(name, pretrained=True, num_classes=NUM_CLASSES)
    if DEVICE == "cuda":
        m = m.to(memory_format=torch.channels_last)
    return m.to(DEVICE)

def data_cfg(name):
    probe = timm.create_model(name, pretrained=True, num_classes=NUM_CLASSES)
    c = timm.data.resolve_model_data_config(probe); del probe; gc.collect()
    return c["mean"], c["std"]

def param_groups(model, lr_b=1e-4, lr_h=4e-4):
    head_ids, head = set(), []
    for n in ["classifier", "head", "fc"]:
        layer = getattr(model, n, None)
        if layer is not None:
            for p in layer.parameters(): head_ids.add(id(p)); head.append(p)
    back = [p for p in model.parameters() if id(p) not in head_ids]
    return [{"params": back, "lr": lr_b}, {"params": head, "lr": lr_h}]

def train_model(name, aug_mode, epochs, train_df, bs=24, workers=2):
    mean, std = data_cfg(name)
    model = make_model(name)
    tr_loader = loader(SIADataset(train_df, build_train_tfms(mean, std, aug_mode), True),
                       True, bs, workers)
    opt = torch.optim.AdamW(param_groups(model), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs*len(tr_loader), eta_min=1e-6)
    scaler = torch.amp.GradScaler(DEVICE, enabled=(DEVICE == "cuda"))
    lossf = nn.CrossEntropyLoss(label_smoothing=0.06)
    for ep in range(1, epochs+1):
        model.train(); tot=0; corr=0; lsum=0.0
        for x, y in tr_loader:
            x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
            if DEVICE == "cuda": x = x.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE, enabled=(DEVICE=="cuda")):
                out = model(x); loss = lossf(out, y)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old = scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale() >= old: sched.step()
            bs_ = y.size(0); tot += bs_; lsum += loss.item()*bs_
            corr += (out.detach().argmax(1) == y).sum().item()
        print(f"   [{name}|{aug_mode}] ep{ep}/{epochs} loss={lsum/tot:.4f} acc={corr/tot:.4f} t={elapsed()/3600:.2f}h", flush=True)
    return model, (mean, std)

@torch.no_grad()
def predict(model, df, tfm, bs=32, workers=2, tta_flip=True, repeats=1):
    model.eval(); all_logits = None
    labels = df["y"].to_numpy()
    for r in range(repeats):
        ld = loader(SIADataset(df, tfm, True), False, bs, workers)
        logits = []
        for x, y in ld:
            x = x.to(DEVICE, non_blocking=True)
            if DEVICE == "cuda": x = x.contiguous(memory_format=torch.channels_last)
            o = model(x)
            if tta_flip: o = (o + model(torch.flip(x, dims=[3]))) / 2.0
            logits.append(o.float().cpu().numpy())
        logits = np.vstack(logits)
        all_logits = logits if all_logits is None else all_logits + logits
    all_logits /= repeats
    preds = all_logits.argmax(1)
    return accuracy_score(labels, preds), preds, labels

def free(model):
    del model; gc.collect()
    if DEVICE == "cuda": torch.cuda.empty_cache()

seed_everything(SEED)
train_df = pd.read_csv(DATA_ROOT / "training.csv")
print("train shape:", train_df.shape, "cols:", list(train_df.columns), flush=True)
tr_df, ho_df = train_test_split(train_df, test_size=0.10, stratify=train_df["y"],
                                random_state=SEED)
tr_df = tr_df.reset_index(drop=True); ho_df = ho_df.reset_index(drop=True)
print("train_sub:", tr_df.shape, "holdout:", ho_df.shape, flush=True)
RESULTS["meta"]["train_sub"] = len(tr_df); RESULTS["meta"]["holdout"] = len(ho_df)
flush()

MAIN_BACKBONE = "tf_efficientnetv2_s.in21k_ft_in1k"

try:
    print("\n=== EXP0: main model + diagnostics ===", flush=True)
    model, (mean, std) = train_model(MAIN_BACKBONE, "orig_res", epochs=10, train_df=tr_df)
    clean_tfm = build_eval_tfms(mean, std, corrupt=False)
    corr_tfm  = build_eval_tfms(mean, std, corrupt=True)
    clean_acc, _, _ = predict(model, ho_df, clean_tfm, repeats=1)
    corr_acc, preds, labels = predict(model, ho_df, corr_tfm, repeats=2)
    print(f"   EXP0 clean={clean_acc:.4f} corrupt={corr_acc:.4f}", flush=True)
    RESULTS["experiments"]["main_model"] = {
        "backbone": MAIN_BACKBONE, "epochs": 10, "aug": "orig_res",
        "clean_val": clean_acc, "corrupt_val": corr_acc}
    flush()

    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    cmn = cm.astype(float) / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(SOURCE_NAMES, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(SOURCE_NAMES, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix (degraded holdout, acc={corr_acc:.3f})", fontsize=9)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if cmn[i, j] > 0.02:
                ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center",
                        fontsize=6, color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04); fig.tight_layout()
    fig.savefig(OUT / "fig5_confusion_matrix.png", dpi=200); plt.close(fig)

    per_class = cm.diagonal() / cm.sum(1).clip(min=1)
    pd.DataFrame({"class": range(NUM_CLASSES), "source": SOURCE_NAMES,
                  "accuracy": per_class}).to_csv(OUT / "per_class_accuracy.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar(range(NUM_CLASSES), per_class, color="#3b6ea5")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(SOURCE_NAMES, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0, 1.0); ax.set_ylabel("Accuracy"); ax.set_title("Per-class accuracy (degraded holdout)", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig6_per_class.png", dpi=200); plt.close(fig)

    rob = {}
    for op_name, op_fn in SINGLE_OPS.items():
        if budget_left() < 0.4 * 3600:
            rob[op_name] = None; continue
        tfm = build_eval_tfms(mean, std, single_op=op_fn)
        acc, _, _ = predict(model, ho_df, tfm, repeats=2)
        rob[op_name] = acc
        print(f"   op {op_name}: {acc:.4f}", flush=True)
    RESULTS["experiments"]["per_operator"] = rob
    pd.DataFrame([{"operator": k, "accuracy": v} for k, v in rob.items()]).to_csv(
        OUT / "per_operator_robustness.csv", index=False)
    flush(); free(model)
except Exception as e:
    RESULTS["experiments"]["main_model_error"] = traceback.format_exc()
    flush(); print("EXP0 FAILED:", e, flush=True)

aug_rows = []
for mode in ["clean", "after_resize", "orig_res"]:
    if budget_left() < 1.2 * 3600:
        print(f"   skip aug={mode} (time budget)", flush=True); continue
    try:
        print(f"\n=== EXP1: aug ablation [{mode}] ===", flush=True)
        model, (mean, std) = train_model(MAIN_BACKBONE, mode, epochs=6, train_df=tr_df)
        clean_acc, _, _ = predict(model, ho_df, build_eval_tfms(mean, std, corrupt=False))
        corr_acc, _, _  = predict(model, ho_df, build_eval_tfms(mean, std, corrupt=True), repeats=2)
        aug_rows.append({"aug_mode": mode, "epochs": 6, "clean_val": clean_acc, "corrupt_val": corr_acc})
        RESULTS["experiments"][f"aug_{mode}"] = aug_rows[-1]
        print(f"   aug[{mode}] clean={clean_acc:.4f} corrupt={corr_acc:.4f}", flush=True)
        flush(); free(model)
    except Exception as e:
        RESULTS["experiments"][f"aug_{mode}_error"] = traceback.format_exc(); flush()
        print(f"aug {mode} FAILED:", e, flush=True)
if aug_rows:
    pd.DataFrame(aug_rows).to_csv(OUT / "aug_ablation.csv", index=False)

backbones = [
    ("resnet50", 32), ("convnext_tiny.fb_in22k_ft_in1k_384", 24),
    ("tf_efficientnetv2_s.in21k_ft_in1k", 24),
    ("swinv2_base_window12to24_192to384.ms_in22k_ft_in1k", 12),
    ("vit_base_patch16_clip_384.openai_ft_in1k", 16)]
bb_rows = []
for name, bs in backbones:
    if budget_left() < 1.2 * 3600:
        print(f"   skip backbone={name} (time budget)", flush=True); continue
    try:
        print(f"\n=== EXP2: backbone [{name}] ===", flush=True)
        model, (mean, std) = train_model(name, "orig_res", epochs=6, train_df=tr_df, bs=bs)
        clean_acc, _, _ = predict(model, ho_df, build_eval_tfms(mean, std, corrupt=False), bs=bs)
        corr_acc, _, _  = predict(model, ho_df, build_eval_tfms(mean, std, corrupt=True), bs=bs, repeats=2)
        try: n_params = sum(p.numel() for p in model.parameters()) / 1e6
        except Exception: n_params = None
        bb_rows.append({"backbone": name, "params_M": n_params, "epochs": 6,
                        "clean_val": clean_acc, "corrupt_val": corr_acc})
        RESULTS["experiments"][f"backbone_{name}"] = bb_rows[-1]
        print(f"   backbone[{name}] clean={clean_acc:.4f} corrupt={corr_acc:.4f}", flush=True)
        flush(); free(model)
    except Exception as e:
        RESULTS["experiments"][f"backbone_{name}_error"] = traceback.format_exc(); flush()
        print(f"backbone {name} FAILED:", e, flush=True)
if bb_rows:
    pd.DataFrame(bb_rows).to_csv(OUT / "backbone_benchmark.csv", index=False)

RESULTS["meta"]["total_runtime_h"] = elapsed() / 3600
flush()
print("\n=== DONE === total", f"{elapsed()/3600:.2f}h", flush=True)
