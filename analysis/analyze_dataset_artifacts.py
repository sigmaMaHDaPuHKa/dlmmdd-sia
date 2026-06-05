import io
import math
import random
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from tqdm.auto import tqdm

ZIP_PATH = Path("dlmmdd-workshop-synthetic-source-attribution-challenge.zip")
OUT = Path("analysis_artifacts")
OUT.mkdir(exist_ok=True)
RNG = random.Random(997)

def read_csv_from_zip(zf, name):
    with zf.open(name) as f:
        return pd.read_csv(f)

def read_text_from_zip(zf, name):
    with zf.open(name) as f:
        return f.read().decode("utf-8", errors="replace")

def open_image(zf, zip_path):
    with zf.open(zip_path) as f:
        img = Image.open(io.BytesIO(f.read())).convert("RGB")
    return img

def resolve_zip_path(path_value, split):
    filename = Path(str(path_value)).name
    return f"Data/Data/{split}/{filename}"

def laplacian_var(gray):
    g = gray.astype(np.float32)
    lap = (
        -4 * g[1:-1, 1:-1]
        + g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
    )
    return float(np.var(lap))

def jpeg_blockiness(gray):
    g = gray.astype(np.float32)
    if min(g.shape) < 16:
        return 0.0
    v_boundary = np.abs(g[:, 8::8] - g[:, 7:-1:8]).mean() if g.shape[1] > 16 else 0.0
    h_boundary = np.abs(g[8::8, :] - g[7:-1:8, :]).mean() if g.shape[0] > 16 else 0.0
    v_inside = np.abs(g[:, 1:] - g[:, :-1]).mean()
    h_inside = np.abs(g[1:, :] - g[:-1, :]).mean()
    denom = (v_inside + h_inside) / 2 + 1e-6
    return float(((v_boundary + h_boundary) / 2) / denom)

def saturation_mean(arr):
    arrf = arr.astype(np.float32) / 255.0
    mx = arrf.max(axis=2)
    mn = arrf.min(axis=2)
    return float(np.mean(mx - mn))

def grayscale_ratio(arr):
    d1 = np.abs(arr[:, :, 0].astype(np.int16) - arr[:, :, 1].astype(np.int16))
    d2 = np.abs(arr[:, :, 1].astype(np.int16) - arr[:, :, 2].astype(np.int16))
    return float(np.mean((d1 <= 2) & (d2 <= 2)))

def dark_corner_ratio(arr):
    h, w = arr.shape[:2]
    m = max(4, min(h, w) // 12)
    corners = np.concatenate(
        [
            arr[:m, :m].reshape(-1, 3),
            arr[:m, -m:].reshape(-1, 3),
            arr[-m:, :m].reshape(-1, 3),
            arr[-m:, -m:].reshape(-1, 3),
        ],
        axis=0,
    )
    return float(np.mean(corners.mean(axis=1) < 8))

def metrics_for_image(img):
    small = img.resize((256, 256), Image.Resampling.BICUBIC)
    arr = np.asarray(small)
    gray = np.asarray(small.convert("L"))
    return {
        "width": img.width,
        "height": img.height,
        "aspect": img.width / img.height,
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "saturation": saturation_mean(arr),
        "gray_ratio": grayscale_ratio(arr),
        "lap_var": laplacian_var(gray),
        "blockiness": jpeg_blockiness(gray),
        "dark_corner_ratio": dark_corner_ratio(arr),
    }

def summarize(df, cols):
    rows = []
    for col in cols:
        rows.append(
            {
                "metric": col,
                "mean": df[col].mean(),
                "std": df[col].std(),
                "p05": df[col].quantile(0.05),
                "p50": df[col].quantile(0.50),
                "p95": df[col].quantile(0.95),
            }
        )
    return pd.DataFrame(rows)

def make_sheet(zf, rows, split, out_path, title, thumb=112, cols=10):
    rows = list(rows)
    label_h = 24
    title_h = 28
    sheet = Image.new("RGB", (cols * thumb, math.ceil(len(rows) / cols) * (thumb + label_h) + title_h), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 6), title, fill=(0, 0, 0))
    for i, row in enumerate(rows):
        img = open_image(zf, resolve_zip_path(row["path"], split))
        img.thumbnail((thumb, thumb), Image.Resampling.LANCZOS)
        x = (i % cols) * thumb + (thumb - img.width) // 2
        y = title_h + (i // cols) * (thumb + label_h)
        sheet.paste(img, (x, y))
        text = f'{row["ID"]}'
        if "y" in row:
            text += f' y={row["y"]}'
        draw.text(((i % cols) * thumb + 2, y + thumb + 3), text, fill=(0, 0, 0))
    sheet.save(out_path, quality=92)

def main():
    with zipfile.ZipFile(ZIP_PATH) as zf:
        train = read_csv_from_zip(zf, "Data/Data/training.csv")
        test = read_csv_from_zip(zf, "Data/Data/test.csv")
        sources = read_text_from_zip(zf, "Data/Data/sources.txt")

        print("sources.txt")
        print(sources)
        print("train shape", train.shape, "test shape", test.shape)
        print("train columns", train.columns.tolist(), "test columns", test.columns.tolist())
        print("train class counts", train["y"].value_counts().sort_index().to_dict())

        train_sample = (
            train.groupby("y", group_keys=False)
            .apply(lambda x: x.sample(n=min(20, len(x)), random_state=997))
            .reset_index(drop=True)
        )
        test_sample = test.sample(n=min(220, len(test)), random_state=997).reset_index(drop=True)

        records = []
        for split_name, split_dir, df in [("train", "Training", train_sample), ("test", "Test", test_sample)]:
            for _, row in tqdm_df(df, f"metrics {split_name}"):
                img = open_image(zf, resolve_zip_path(row["path"], split_dir))
                m = metrics_for_image(img)
                m.update({"split": split_name, "ID": row["ID"], "path": row["path"]})
                if "y" in row:
                    m["y"] = row["y"]
                records.append(m)

        metrics = pd.DataFrame(records)
        metrics.to_csv(OUT / "sample_metrics.csv", index=False)

        summary = (
            metrics.groupby("split")
            .apply(lambda g: summarize(g, ["width", "height", "aspect", "mean", "std", "saturation", "gray_ratio", "lap_var", "blockiness", "dark_corner_ratio"]))
            .reset_index(level=0)
        )
        summary.to_csv(OUT / "sample_metric_summary.csv", index=False)
        print(summary.to_string(index=False))

        train_dims = train_sample.merge(metrics[metrics.split == "train"][["ID", "width", "height"]], on="ID", how="left")
        test_dims = metrics[metrics.split == "test"][["ID", "width", "height"]]
        print("sample train dims", train_dims[["width", "height"]].value_counts().head(10).to_dict())
        print("sample test dims", test_dims[["width", "height"]].value_counts().head(20).to_dict())

        make_sheet(zf, train_sample.sample(n=100, random_state=1).to_dict("records"), "Training", OUT / "train_random_100.jpg", "Train random 100")
        make_sheet(zf, test_sample.sample(n=100, random_state=2).to_dict("records"), "Test", OUT / "test_random_100.jpg", "Test random 100")

        test_metrics = metrics[metrics.split == "test"].copy()
        merged_test = test_sample.merge(test_metrics, on=["ID", "path"], how="left")
        cases = [
            ("test_most_blurry.jpg", "Lowest Laplacian variance: likely blur / SR smoothing", merged_test.nsmallest(50, "lap_var")),
            ("test_most_blocky.jpg", "Highest 8x8 blockiness: likely JPEG/JPEG-AI", merged_test.nlargest(50, "blockiness")),
            ("test_most_gray.jpg", "Highest grayscale ratio: grayscale conversion", merged_test.nlargest(50, "gray_ratio")),
            ("test_dark_corners.jpg", "Highest dark corner ratio: rotation/crop fill traces", merged_test.nlargest(50, "dark_corner_ratio")),
            ("test_low_saturation.jpg", "Lowest saturation: grayscale or desaturated compression", merged_test.nsmallest(50, "saturation")),
            ("test_high_sharpness.jpg", "Highest Laplacian variance: sharp/SR/oversharpened", merged_test.nlargest(50, "lap_var")),
        ]
        for fname, title, subset in cases:
            make_sheet(zf, subset.to_dict("records"), "Test", OUT / fname, title, thumb=128, cols=10)

        by_class = metrics[metrics.split == "train"].groupby("y")[["mean", "std", "saturation", "lap_var", "blockiness"]].mean()
        by_class.to_csv(OUT / "train_metrics_by_class.csv")
        print("train metric means by class")
        print(by_class.round(4).to_string())

def tqdm_df(df, desc):
    for row in tqdm(df.iterrows(), total=len(df), desc=desc):
        yield row

if __name__ == "__main__":
    main()
