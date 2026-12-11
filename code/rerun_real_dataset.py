"""
Real-dataset rerun for the Silicon Root of Trust paper (Contribution 2).

Loads a REAL benchmark dataset (CSV or Parquet), maps it to binary
benign-vs-attack, trains the SAME four models as code/detection.py
(Random Forest, MLP (64-32), Logistic Regression, rule-based baseline)
over 5 different train/test splits/seeds, and reports mean +/- 95% CI
(t-distribution, df=4) for accuracy, precision, recall, F1, ROC-AUC,
PR-AUC and FPR, plus per-attack-category recall for the best model.

Usage:
    python3 rerun_real_dataset.py <dataset.csv|dataset.parquet> \
        [--label-col type] [--benign-value normal] [--max-rows 100000] \
        [--out-name ton_iot]

Label handling:
  * --label-col, or auto-detect from: label, Label, type, Attack_type,
    Target, attack, class, Category, cat (in that priority order, with a
    preference for a non-binary column so per-attack recall is possible).
  * Binary mapping: a row is benign (0) if its label, lower-cased, is in
    {normal, benign, benigntraffic, 0, 0.0, false} or equals --benign-value;
    every other value is attack (1). The native label is kept as the
    attack-category column for per-attack recall.

Preprocessing:
  * Bookkeeping columns (sample_id, source_file, source_row_index, split)
    and any other label-like columns are dropped.
  * Non-numeric feature columns are ordinal-encoded (sorted unique values).
  * +/-inf -> NaN; NaN median-imputed (median fitted on the training split).
  * If the dataset exceeds --max-rows, a stratified subsample (seed 42) is
    taken BEFORE the 5 split seeds run; the subsample size is recorded.

Rule-based baseline (no learning, documented):
  Take the 12 numeric features with the highest variance on the training
  split. A feature "fires" when its value exceeds its 95th percentile on
  the training split. Score = number of firing features; predict attack
  when score >= 3; pseudo-probability = score / 12.

Outputs (under results/real/<out-name>/ and figures/real/<out-name>/):
  metrics_per_seed.csv, per_attack_recall.csv, summary.json,
  roc_curve.png, pr_curve.png, per_attack_recall.png
All numbers in summary.json are computed from metrics_per_seed.csv /
per_attack_recall.csv, so they are exactly reproducible from the outputs.
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             roc_curve, precision_recall_curve)

SEEDS = [42, 1, 2, 3, 4]
T_CRIT_95_DF4 = 2.776  # t(0.975, df=4) for 5 seeds
BENIGN_TOKENS = {"normal", "benign", "benigntraffic", "benign traffic", "0", "0.0", "false", "none"}
LABEL_CANDIDATES = ["type", "Attack_type", "Label", "label", "Target", "attack",
                    "class", "Category", "cat", "attack_cat", "attack_class", "subcategory"]
DROP_COLS = {"sample_id", "source_file", "source_row_index", "split", "Unnamed: 0"}


def load_dataset(path):
    if path.lower().endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def pick_label_col(df, requested):
    if requested:
        if requested not in df.columns:
            raise SystemExit(f"--label-col {requested!r} not in columns {list(df.columns)}")
        return requested
    present = [c for c in LABEL_CANDIDATES if c in df.columns]
    if not present:
        raise SystemExit(f"No label column found. Columns: {list(df.columns)}")
    # Prefer a column with >2 distinct values (keeps attack categories);
    # fall back to the first binary candidate.
    for c in present:
        if df[c].nunique(dropna=True) > 2:
            return c
    return present[0]


def rule_based_fit_predict(Xtr, Xte, n_top=12, q=95, thresh=3):
    var = Xtr.var(numeric_only=True).sort_values(ascending=False)
    feats = list(var.head(n_top).index)
    cuts = Xtr[feats].quantile(q / 100.0)
    def score(X):
        return (X[feats] > cuts).sum(axis=1)
    s_te = score(Xte)
    pred = (s_te >= thresh).astype(int)
    prob = (s_te / len(feats)).clip(0, 1)
    return pred.values, prob.values


def metrics_row(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, prob) if len(np.unique(y)) == 2 else float("nan"),
            "pr_auc": average_precision_score(y, prob),
            "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--benign-value", default=None)
    ap.add_argument("--max-rows", type=int, default=100000)
    ap.add_argument("--out-name", default=None)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_name = args.out_name or os.path.splitext(os.path.basename(args.dataset))[0]
    res_dir = os.path.join(root, "results", "real", out_name)
    fig_dir = os.path.join(root, "figures", "real", out_name)
    os.makedirs(res_dir, exist_ok=True); os.makedirs(fig_dir, exist_ok=True)

    df = load_dataset(args.dataset)
    n_loaded = len(df)
    label_col = pick_label_col(df, args.label_col)
    labels_raw = df[label_col].astype(str)
    if args.benign_value is not None:
        y = (labels_raw.str.lower() != str(args.benign_value).lower()).astype(int)
    else:
        y = (~labels_raw.str.lower().isin(BENIGN_TOKENS)).astype(int)
    category = labels_raw

    drop = [c for c in df.columns if c in DROP_COLS or c == label_col
            or ("label" in c.lower() or c.lower() in {"attack_class", "attack_cat"})
            and c != label_col]
    # Also drop any other label-candidate columns so labels never leak as features.
    drop += [c for c in LABEL_CANDIDATES if c in df.columns and c not in drop]
    X = df.drop(columns=[c for c in set(drop) if c in df.columns]).copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.Categorical(X[c].astype(str)).codes.astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    feature_names = list(X.columns)

    data = X.copy(); data["_y"] = y.values; data["_cat"] = category.values
    if len(data) > args.max_rows:
        n_total = len(data)
        parts = [g.sample(n=int(round(args.max_rows * len(g) / n_total)), random_state=42)
                 for _, g in data.groupby("_y")]
        data = pd.concat(parts).sample(frac=1.0, random_state=42).reset_index(drop=True)
    X = data[feature_names]; y = data["_y"].astype(int); category = data["_cat"]
    class_balance = category.value_counts().to_dict()
    print(f"dataset={args.dataset} rows_loaded={n_loaded} rows_used={len(data)} "
          f"features={len(feature_names)} label_col={label_col}")
    print("class balance:", class_balance)

    rows, per_attack_rows = [], []
    curves = {}
    for seed in SEEDS:
        Xtr, Xte, ytr, yte, ctr, cte = train_test_split(
            X, y, category, test_size=0.30, random_state=seed, stratify=y)
        med = Xtr.median(numeric_only=True)
        Xtr_i = Xtr.fillna(med); Xte_i = Xte.fillna(med)
        models = {
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
            "MLP (sklearn, 64-32)": make_pipeline(StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=seed)),
            "Logistic Regression": make_pipeline(StandardScaler(),
                LogisticRegression(max_iter=1000, random_state=seed)),
        }
        seed_preds = {}
        for name, model in models.items():
            t0 = time.perf_counter()
            model.fit(Xtr_i, ytr)
            prob = model.predict_proba(Xte_i)[:, 1]
            pred = (prob >= 0.5).astype(int)
            m = metrics_row(yte.values, pred, prob)
            m.update(model=name, seed=seed, train_time_s=round(time.perf_counter() - t0, 2))
            rows.append(m); seed_preds[name] = (pred, prob)
            if seed == SEEDS[0]:
                fpr_, tpr_, _ = roc_curve(yte, prob); curves[name] = ("roc", fpr_, tpr_)
                pr, rc, _ = precision_recall_curve(yte, prob); curves[name + " PR"] = ("pr", rc, pr)
        pred_rb, prob_rb = rule_based_fit_predict(Xtr_i, Xte_i)
        m = metrics_row(yte.values, pred_rb, prob_rb)
        m.update(model="Rule-based (percentile)", seed=seed, train_time_s=0.0)
        rows.append(m); seed_preds["Rule-based (percentile)"] = (pred_rb, prob_rb)
        if seed == SEEDS[0]:
            fpr_, tpr_, _ = roc_curve(yte, prob_rb); curves["Rule-based (percentile)"] = ("roc", fpr_, tpr_)
            pr, rc, _ = precision_recall_curve(yte, prob_rb); curves["Rule-based (percentile) PR"] = ("pr", rc, pr)
        # per-attack recall for every model; best model selected after all seeds
        for name, (pred, prob) in seed_preds.items():
            for cat in sorted(category.unique()):
                if cat.lower() in BENIGN_TOKENS or (args.benign_value and cat.lower() == str(args.benign_value).lower()):
                    continue
                mask = (cte == cat).values
                if mask.sum():
                    per_attack_rows.append({"model": name, "seed": seed, "attack": cat,
                                            "n_test": int(mask.sum()),
                                            "recall": float(np.mean(pred[mask]))})
        print(f"seed {seed} done")

    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(res_dir, "metrics_per_seed.csv"), index=False)
    pa = pd.DataFrame(per_attack_rows)
    pa.to_csv(os.path.join(res_dir, "per_attack_recall_all_models.csv"), index=False)

    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "fpr"]
    summary_models, best_name, best_f1 = {}, None, -1
    for name, g in met.groupby("model"):
        s = {}
        for c in metric_cols:
            mu, sd = g[c].mean(), g[c].std(ddof=1)
            half = T_CRIT_95_DF4 * sd / np.sqrt(len(g))
            s[c] = {"mean": round(float(mu), 4), "std": round(float(sd), 4),
                    "ci95_half_width": round(float(half), 4),
                    "ci95": [round(float(mu - half), 4), round(float(mu + half), 4)]}
        summary_models[name] = s
        if s["f1"]["mean"] > best_f1:
            best_f1, best_name = s["f1"]["mean"], name

    pa_best = pa[pa["model"] == best_name].groupby("attack").agg(
        n_test=("n_test", "first"), recall_mean=("recall", "mean"),
        recall_std=("recall", "std")).reset_index()
    pa_best.to_csv(os.path.join(res_dir, "per_attack_recall.csv"), index=False)

    # Figures (curves from seed 42 split; per-attack = mean over 5 seeds, best model)
    order = ["Random Forest", "MLP (sklearn, 64-32)", "Logistic Regression", "Rule-based (percentile)"]
    fig, ax = plt.subplots(figsize=(5, 4))
    for name in order:
        _, x_, y_ = curves[name]; ax.plot(x_, y_, label=name)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves — {out_name} (real data, seed 42 split)"); ax.legend(fontsize=7)
    fig.savefig(os.path.join(fig_dir, "roc_curve.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    for name in order:
        _, x_, y_ = curves[name + " PR"]; ax.plot(x_, y_, label=name)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"Precision-recall curves — {out_name} (real data, seed 42 split)"); ax.legend(fontsize=7)
    fig.savefig(os.path.join(fig_dir, "pr_curve.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    pb = pa_best.sort_values("recall_mean")
    ax.barh(pb["attack"], pb["recall_mean"] * 100, color="#2b6cb0")
    ax.set_xlabel("Per-attack recall (%)"); ax.set_xlim(0, 100)
    ax.set_title(f"Per-attack recall — {best_name} (mean of 5 seeds)")
    for i, v in enumerate(pb["recall_mean"] * 100):
        ax.text(min(v + 1, 96), i, f"{v:.1f}%", va="center", fontsize=8)
    fig.savefig(os.path.join(fig_dir, "per_attack_recall.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

    summary = {
        "dataset_file": os.path.abspath(args.dataset), "dataset_name": out_name,
        "rows_loaded": int(n_loaded), "rows_used": int(len(data)),
        "max_rows_cap": args.max_rows, "n_features": len(feature_names),
        "features": feature_names, "label_column": label_col,
        "benign_definition": (f"label != {args.benign_value!r}" if args.benign_value
                              else f"label (lower-cased) in {sorted(BENIGN_TOKENS)}"),
        "class_balance_rows_used": {str(k): int(v) for k, v in class_balance.items()},
        "seeds": SEEDS, "split": "70/30 stratified per seed",
        "ci_method": "mean +/- t(0.975, df=4)=2.776 * std/sqrt(5)",
        "rule_baseline": "12 highest-variance numeric features; fire = value > train 95th percentile; attack if >=3 fire; prob = fires/12",
        "best_model_by_mean_f1": best_name,
        "models": summary_models,
        "per_attack_recall_best_model": pa_best.assign(
            recall_mean=lambda d: d["recall_mean"].round(4),
            recall_std=lambda d: d["recall_std"].round(4)).to_dict("records"),
        "outputs": {"metrics_per_seed": os.path.join(res_dir, "metrics_per_seed.csv"),
                    "figures_dir": fig_dir},
    }
    with open(os.path.join(res_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k in
                      ("best_model_by_mean_f1", "models")}, indent=2))


if __name__ == "__main__":
    main()
