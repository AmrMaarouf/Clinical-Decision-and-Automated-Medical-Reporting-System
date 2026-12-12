"""
MICA - Lab Reports OCR (Task 5)
File 3/3 (evaluation.py): real OCR accuracy (CER against hand-typed ground
truth), psm / variant grid search, and table-row reconstruction.

Pipeline position:  preprocessing.py  ->  ocr_pipeline.py  ->  [evaluation.py]

Workflow:
  1. make_gt_template(...)  -> creates ground_truth/cbc_ground_truth.csv
  2. Fill the 'value' column by hand (type the value exactly as printed).
  3. Run this file:  python evaluation.py
"""

import re
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytesseract
from pytesseract import Output

from .config import OCR_LANGUAGES, OCR_PSM, OCR_VARIANT, TEST_DIR, TRAIN_DIR
from .ocr_pipeline import _data_to_words
from .preprocessing import get_images, preprocess_image

GT_PATH = Path("ground_truth") / "cbc_ground_truth.csv"
GT_TESTS = ["HGB", "WBC", "RBC", "HCT", "PLT", "MCV"]   # tests to check


# =====================================================================
# SHARED HELPERS: CER, number cleaning, cached preprocessing + OCR
# =====================================================================
def levenshtein(a, b):
    """Edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref, hyp):
    """Character Error Rate between a reference and a hypothesis string."""
    return levenshtein(ref, hyp) / max(len(ref), 1)


NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def clean_number(text):
    """Strip surrounding punctuation and unify the decimal separator ('10,2' -> '10.2')."""
    return str(text).strip().strip(".:;|[]()*").replace(",", ".")


def is_number(text):
    return NUM_RE.fullmatch(clean_number(text)) is not None


IMAGE_INDEX = {}            # image file name -> full path (names must be unique)
_PRE_CACHE, _OCR_CACHE = {}, {}


def build_image_index():
    IMAGE_INDEX.clear()
    for p in list(get_images(TRAIN_DIR)) + list(get_images(TEST_DIR)):
        IMAGE_INDEX.setdefault(p.name, p)
    return IMAGE_INDEX


def get_variant(image_path, variant="enhanced"):
    """variant: gray | denoised | enhanced | binary (keys of preprocess_image)."""
    key = str(image_path)
    if key not in _PRE_CACHE:
        _PRE_CACHE[key] = preprocess_image(image_path)
    return _PRE_CACHE[key][variant]


def ocr_words(image_path, variant="enhanced", psm=6, lang=None):
    """Run Tesseract once per (image, variant, psm) and cache the word list."""
    key = (str(image_path), variant, psm)
    if key in _OCR_CACHE:
        return _OCR_CACHE[key]

    data = pytesseract.image_to_data(
        get_variant(image_path, variant),
        lang=lang or OCR_LANGUAGES,
        config=f"--oem 3 --psm {psm}",
        output_type=Output.DICT,
    )
    _OCR_CACHE[key] = _data_to_words(data)
    return _OCR_CACHE[key]


# =====================================================================
# STEP 1: GROUND TRUTH
# =====================================================================
def make_gt_template(images, n=8, tests=GT_TESTS, path=GT_PATH):
    """Create an empty CSV (image_name, test, value) for n evenly spaced images. Never overwrites."""
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        print(f"{path} already exists, not overwriting.")
        return
    idx = np.linspace(0, len(images) - 1, n, dtype=int)
    rows = [{"image_name": images[i].name, "test": t, "value": ""} for i in idx for t in tests]
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    print(f"Template saved to {path}: {len(rows)} rows to fill.")


def load_gt(path=GT_PATH):
    gt = pd.read_csv(path, dtype=str).fillna("")
    gt["value"] = gt["value"].str.strip()
    gt["test"] = gt["test"].str.strip().str.upper()
    return gt[gt["value"] != ""].copy()


# =====================================================================
# STEP 3 (needed by the 'row' matcher): GROUP WORDS INTO TABLE ROWS
# =====================================================================
def group_words_into_rows(words, min_conf=0, tol_factor=0.6):
    """
    Cluster words into rows using the vertical centre of each box.
    A word joins the current row if its centre is within
    tol_factor x median word height of the row centre.
    """
    ws = [w for w in words if w["confidence"] >= min_conf]
    if not ws:
        return []

    tol = tol_factor * float(np.median([w["height"] for w in ws]))
    centre = lambda w: w["top"] + w["height"] / 2

    rows = []
    for w in sorted(ws, key=centre):
        if rows and abs(centre(w) - rows[-1]["cy"]) <= tol:
            rows[-1]["words"].append(w)
            rows[-1]["cy"] = float(np.mean([centre(x) for x in rows[-1]["words"]]))
        else:
            rows.append({"cy": centre(w), "words": [w]})

    for r in rows:
        r["words"].sort(key=lambda w: w["left"])
        r["text"] = " ".join(w["text"] for w in r["words"])
        r["top"] = min(w["top"] for w in r["words"])
        r["bottom"] = max(w["top"] + w["height"] for w in r["words"])
        r["left"] = min(w["left"] for w in r["words"])
        r["right"] = max(w["left"] + w["width"] for w in r["words"])
    return rows


def show_rows(image_path, variant="enhanced", psm=6):
    """Draw one box per reconstructed row (alternating red / blue)."""
    rows = group_words_into_rows(ocr_words(image_path, variant, psm))
    canvas = cv2.cvtColor(get_variant(image_path, variant), cv2.COLOR_GRAY2BGR)
    colours = [(0, 0, 255), (255, 0, 0)]
    for i, r in enumerate(rows):
        cv2.rectangle(canvas, (r["left"], r["top"]), (r["right"], r["bottom"]), colours[i % 2], 2)
    plt.figure(figsize=(12, 16))
    plt.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    plt.title(f"{Path(image_path).name}: {len(rows)} rows")
    plt.axis("off")
    plt.show()


# Small heuristic dictionary, only for this evaluation.
# The full alias dictionary is a separate task.
CBC_ALIASES = {
    "HGB":  {"aliases": ["hemoglobin", "haemoglobin", "hgb", "hb"],
             "exclude": ["corpuscular", "mean", "mch", "mchc"]},
    "WBC":  {"aliases": ["wbc", "leukocytes", "leucocytes", "white blood"], "exclude": []},
    "RBC":  {"aliases": ["rbc", "erythrocytes", "red blood"], "exclude": ["distribution", "rdw"]},
    "HCT":  {"aliases": ["hematocrit", "haematocrit", "hct", "pcv"], "exclude": []},
    "PLT":  {"aliases": ["platelet", "platelets", "plt"],
             "exclude": ["distribution", "pdw", "mpv", "mean"]},
    "MCV":  {"aliases": ["mcv", "mean corpuscular volume"], "exclude": []},
    "MCH":  {"aliases": ["mch", "mean corpuscular hemoglobin"], "exclude": ["mchc", "concentration"]},
    "MCHC": {"aliases": ["mchc", "mean corpuscular hemoglobin concentration"], "exclude": []},
}


def row_value_for_test(rows, test_code):
    """Find the first row containing the test name; return the first number to its right."""
    spec = CBC_ALIASES.get(test_code)
    if not spec or not rows:
        return None

    for r in rows:
        tokens = [re.sub(r"[^a-z]", "", w["text"].lower()) for w in r["words"]]
        if any(ex in tokens or ex in r["text"].lower() for ex in spec["exclude"]):
            continue

        name_idx = None
        for alias in spec["aliases"]:                 # an alias can be one word or a phrase
            a = alias.split()
            for i in range(len(tokens) - len(a) + 1):
                if tokens[i:i + len(a)] == a:
                    name_idx = i + len(a) - 1         # index of the last word of the name
                    break
            if name_idx is not None:
                break
        if name_idx is None:
            continue

        for w in r["words"][name_idx + 1:]:
            if is_number(w["text"]):
                return clean_number(w["text"])
    return None


# =====================================================================
# STEP 1 (cont.): ACCURACY EVALUATOR
# =====================================================================
def closest_number(words, ref):
    """'global' matcher: among ALL numeric tokens on the page, the one closest to ref."""
    nums = [clean_number(w["text"]) for w in words if is_number(w["text"])]
    if not nums:
        return None
    return min(nums, key=lambda n: levenshtein(ref, n))


def evaluate_ocr(gt, psm=6, variant="enhanced", matcher="global"):
    """
    matcher="global": closest numeric token anywhere on the page (optimistic).
    matcher="row"   : value read from the table row of that test (stricter).
    A missing prediction counts as CER = 1.0.
    Returns (per-value DataFrame, summary stats dict).
    """
    details, n_words, confs = [], [], []

    for img_name, grp in gt.groupby("image_name"):
        path = IMAGE_INDEX.get(img_name)
        if path is None:
            print("Image not found:", img_name)
            continue

        words = ocr_words(path, variant, psm)
        n_words.append(len(words))
        confs += [w["confidence"] for w in words if w["confidence"] >= 0]
        rows = group_words_into_rows(words) if matcher == "row" else None

        for _, r in grp.iterrows():
            ref = clean_number(r["value"])
            pred = row_value_for_test(rows, r["test"]) if matcher == "row" else closest_number(words, ref)
            error = 1.0 if pred is None else min(cer(ref, pred), 1.0)
            details.append({
                "image_name": img_name, "test": r["test"], "gt": ref, "pred": pred,
                "cer": round(error, 3), "exact": pred == ref,
            })

    df = pd.DataFrame(details)
    stats = {
        "psm": psm, "variant": variant, "matcher": matcher,
        "values": len(df),
        "found_%": round(100 * df["pred"].notna().mean(), 1) if len(df) else 0,
        "exact_%": round(100 * df["exact"].mean(), 1) if len(df) else 0,
        "mean_CER": round(df["cer"].mean(), 3) if len(df) else None,
        "avg_words": round(float(np.mean(n_words)), 1) if n_words else 0,
        "avg_conf": round(float(np.mean(confs)), 1) if confs else 0,
    }
    return df, stats


# =====================================================================
# STEP 2: COMPARE --psm MODES AND IMAGE VARIANTS
# =====================================================================
def compare_settings(gt, psms=(4, 6, 11), variants=("gray", "enhanced", "binary"), matcher="global"):
    """Grid search over image variant x psm; sorted by lowest mean CER."""
    results = []
    for variant in variants:
        for psm in psms:
            _, stats = evaluate_ocr(gt, psm=psm, variant=variant, matcher=matcher)
            results.append(stats)
            print(f"done: variant={variant}, psm={psm}")
    return (
        pd.DataFrame(results)
        .sort_values(["mean_CER", "exact_%"], ascending=[True, False])
        .reset_index(drop=True)
    )


def plot_settings(settings_df):
    plot_df = settings_df.copy()
    plot_df["mean_CER"] = pd.to_numeric(plot_df["mean_CER"], errors="coerce")
    plot_df = plot_df.dropna(subset=["mean_CER"])

    if plot_df.empty:
        print("No CER data available. Fill in the ground-truth CSV values first.")
        return

    ax = (
        plot_df.assign(setting=lambda d: d["variant"] + " / psm " + d["psm"].astype(str))
        .set_index("setting")["mean_CER"]
        .plot(kind="bar", figsize=(10, 5))
    )
    ax.set_ylabel("Mean CER (lower is better)")
    ax.set_title("Number accuracy by preprocessing variant and psm")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()


# =====================================================================
# MAIN
# =====================================================================
def main():
    build_image_index()
    train_images = get_images(TRAIN_DIR)

    make_gt_template(train_images)
    gt = load_gt()
    print("Ground truth values:", len(gt), "| images:", gt["image_name"].nunique())

    if gt.empty:
        print(f"\nGround truth is empty. Fill the 'value' column in: {GT_PATH}")
        print("Then run this file again.")
        return

    # Step 1: baseline (current pipeline = CLAHE image, psm 6, global matcher)
    baseline_df, baseline_stats = evaluate_ocr(gt, psm=6, variant="enhanced", matcher="global")
    print("\nBASELINE (global):", baseline_stats)
    print(baseline_df[baseline_df["cer"] > 0])          # only the mistakes

    # Step 3: stricter row-based matcher
    row_df, row_stats = evaluate_ocr(gt, psm=6, variant="enhanced", matcher="row")
    print("\nROW matcher:", row_stats)
    print(row_df[row_df["cer"] > 0])

    # Step 2: grid search (row matcher is the more trustworthy one)
    print("\nGrid search (global matcher):")
    plot_settings(compare_settings(gt, matcher="global"))
    print("\nGrid search (row matcher):")
    settings_row_df = compare_settings(gt, matcher="row")
    print(settings_row_df)
    print("\nBest setting for the final pipeline:\n", settings_row_df.iloc[0])

    # --- optional experiment tracking (no-op unless MLFLOW_TRACKING_URI is set) ---
    from .tracking import track_run

    with track_run("mica-labs", run_name=f"ocr-eval-{OCR_VARIANT}-psm{OCR_PSM}",
                   tags={"service": "labs", "source": "eval"}) as tracker:
        if tracker.active:
            params = {
                "ocr_languages": OCR_LANGUAGES,
                "ocr_psm": OCR_PSM,
                "ocr_variant": OCR_VARIANT,
                "oem": 3,
                "grid_psms": "4,6,11",
                "grid_variants": "gray,enhanced,binary",
                "baseline_psm": 6,
                "baseline_variant": "enhanced",
                "baseline_matcher": "global",
                "row_matcher": "row",
                "ground_truth": str(GT_PATH),
                "images": int(gt["image_name"].nunique()),
                "values": len(gt),
            }
            try:
                params["tesseract_version"] = str(pytesseract.get_tesseract_version())
            except Exception:
                pass
            tracker.log_params(params)

            for prefix, stats in (("baseline_global", baseline_stats), ("row", row_stats)):
                tracker.log_metrics({
                    f"{prefix}_values": stats.get("values"),
                    f"{prefix}_found_pct": stats.get("found_%"),
                    f"{prefix}_exact_pct": stats.get("exact_%"),
                    f"{prefix}_mean_CER": stats.get("mean_CER"),
                    f"{prefix}_avg_words": stats.get("avg_words"),
                    f"{prefix}_avg_conf": stats.get("avg_conf"),
                })

            best = settings_row_df.iloc[0]
            tracker.log_params({"best_row_psm": best["psm"], "best_row_variant": best["variant"]})
            tracker.log_metrics({
                "best_row_mean_CER": best["mean_CER"],
                "best_row_exact_pct": best["exact_%"],
                "best_row_found_pct": best["found_%"],
                "best_row_avg_conf": best["avg_conf"],
            })

            tracker.log_table(baseline_df, "baseline_global_values.csv")
            tracker.log_table(row_df, "row_values.csv")
            tracker.log_table(settings_row_df, "grid_row.csv")


if __name__ == "__main__":
    main()
