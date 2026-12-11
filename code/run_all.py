"""
End-to-end runner: python run_all.py
Regenerates data/, results/ (CSVs + results_summary.json), figures/ (300 dpi PNG).
results_summary.json is the single source of truth for every number in the paper.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from common import SEED, paths
import puf_simulation, detection, response_simulation

P = paths()
for d in P.values(): os.makedirs(d, exist_ok=True)
plt.rcParams.update({"figure.dpi": 300, "savefig.dpi": 300, "font.size": 9})
R = lambda x: round(float(x), 4)

def save(fig, name):
    fig.savefig(os.path.join(P["figures"], name), dpi=300, bbox_inches="tight"); plt.close(fig)
    return name

def main():
    figures = []
    # ---------- Dataset ----------
    df = detection.generate_dataset()
    df.to_csv(os.path.join(P["data"], "synthetic_dataset_seed42.csv"), index=False)
    balance = df["label"].value_counts().to_dict()

    # ---------- Contribution 1: PUF ----------
    puf_df, puf_latency_ms = puf_simulation.run_puf()
    puf_df.to_csv(os.path.join(P["results"], "puf_authentication.csv"), index=False)

    # ---------- Contribution 2: detection ----------
    results, curves, per_attack, per_attack_np, importance, no_puf_det, Xte, yte = detection.run_detection(df)
    det_df = pd.DataFrame(results).T
    det_df.to_csv(os.path.join(P["results"], "detection_metrics.csv"))
    per_attack = per_attack.merge(per_attack_np, on="attack")
    per_attack.to_csv(os.path.join(P["results"], "per_attack_detection.csv"), index=False)
    importance.to_csv(os.path.join(P["results"], "feature_importance.csv"), index=False)
    rf = results["Random Forest"]
    cm = confusion_matrix(yte, (np.array([rf["tn"], rf["fp"]]) is not None) and None or None) if False else None
    # Confusion matrix recomputed from stored counts (tn, fp, fn, tp) for exact consistency
    cm_arr = np.array([[rf["tn"], rf["fp"]], [rf["fn"], rf["tp"]]])

    # ---------- Contribution 3: response / self-healing ----------
    policies, ablations = response_simulation.run_response()
    pol_df = pd.DataFrame(policies).T; pol_df.to_csv(os.path.join(P["results"], "response_policies.csv"))
    abl_df = pd.DataFrame(ablations).T; abl_df.to_csv(os.path.join(P["results"], "ablation_response.csv"))
    # Detection-side ablation row (no-PUF) merged into an ablation summary table
    abl_rows = []
    full = policies["Full system (agent + PUF attestation + self-healing)"]
    abl_map = {"Full system": ("Full system", rf), "No PUF attestation": ("No PUF attestation", no_puf_det),
               "No agent (rule-based SOAR)": ("No agent (rule-based SOAR)", rf), "No self-healing": ("No self-healing", rf)}
    for label, (key, det) in abl_map.items():
        a = ablations[key]
        abl_rows.append({"variant": label, "detection_f1": R(det["f1"]), "detection_roc_auc": R(det["roc_auc"]),
                         "response_time_s": R(a["response_time_s"]), "isolation_effectiveness_pct": R(a["isolation_effectiveness_pct"]),
                         "recovery_time_min": R(a["recovery_time_min"]), "services_restored_pct": R(a["services_restored_pct"])})
    abl_summary = pd.DataFrame(abl_rows); abl_summary.to_csv(os.path.join(P["results"], "ablation_summary.csv"), index=False)

    # ---------- Overhead table ----------
    overhead = pd.DataFrame([
        {"component": "PUF authentication", "latency": f"{puf_latency_ms:.4f} ms per verification", "messages_per_incident": "", "model_size_kb": ""},
        {"component": "Random Forest detector", "latency": f"{rf['inference_latency_ms_per_sample']} ms per flow", "messages_per_incident": "", "model_size_kb": rf["model_size_kb"]},
        {"component": "MLP detector", "latency": f"{results['MLP (sklearn, 64-32)']['inference_latency_ms_per_sample']} ms per flow", "messages_per_incident": "", "model_size_kb": results["MLP (sklearn, 64-32)"]["model_size_kb"]},
        {"component": "Agent response (full system)", "latency": f"{full['response_time_s']:.2f} s mean response", "messages_per_incident": round(full["messages_per_incident"], 1), "model_size_kb": ""},
    ])
    overhead.to_csv(os.path.join(P["results"], "overhead_table.csv"), index=False)

    # ---------- Figures ----------
    fig, ax = plt.subplots(figsize=(5, 4))
    for name in ["Random Forest", "MLP (sklearn, 64-32)", "Logistic Regression", "Rule-based signature"]:
        kind, x, y = curves[name]; ax.plot(x, y, label=name)
    ax.plot([0, 1], [0, 1], "--", color="grey"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (synthetic simulation data)"); ax.legend(fontsize=7); figures.append(save(fig, "roc_curve.png"))

    fig, ax = plt.subplots(figsize=(5, 4))
    for name in ["Random Forest", "MLP (sklearn, 64-32)", "Logistic Regression", "Rule-based signature"]:
        kind, x, y = curves[name + " PR"]; ax.plot(x, y, label=name)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall curves (synthetic simulation data)"); ax.legend(fontsize=7)
    figures.append(save(fig, "pr_curve.png"))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm_arr, display_labels=["Benign", "Attack"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix — Random Forest"); figures.append(save(fig, "confusion_matrix.png"))

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(per_attack["attack"], per_attack["detection_rate_recall"] * 100, color="#2b6cb0")
    ax.set_xlabel("Detection rate (%)"); ax.set_xlim(0, 100); ax.set_title("Per-attack detection rate — Random Forest")
    for i, v in enumerate(per_attack["detection_rate_recall"] * 100): ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=8)
    figures.append(save(fig, "per_attack_detection.png"))

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(puf_df["noise_std"], puf_df["FAR"] * 100, "o-", label="FAR (%)"); ax.plot(puf_df["noise_std"], puf_df["FRR"] * 100, "s-", label="FRR (%)")
    ax.set_xlabel("PUF readout noise (std)"); ax.set_ylabel("Rate (%)"); ax.set_title("FAR / FRR vs noise (temperature rises with noise)"); ax.legend()
    figures.append(save(fig, "far_frr_vs_noise.png"))

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(puf_df["temperature_C"], puf_df["authentication_reliability_pct"], "o-", color="#2f855a")
    ax.set_xlabel("Temperature (°C)"); ax.set_ylabel("Authentication reliability (%)"); ax.set_title("PUF authentication reliability vs temperature")
    figures.append(save(fig, "puf_reliability_vs_temperature.png"))

    labels = [k.split(" (")[0] for k in policies]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    axes[0].bar(labels, [policies[k]["response_time_s"] for k in policies], color="#2b6cb0")
    axes[0].set_ylabel("Mean response time (s)"); axes[0].set_title("Threat response time"); axes[0].tick_params(axis="x", rotation=20, labelsize=7)
    axes[1].bar(labels, [policies[k]["recovery_time_min"] for k in policies], color="#c05621")
    axes[1].set_ylabel("Mean recovery time (min)"); axes[1].set_title("System recovery time"); axes[1].tick_params(axis="x", rotation=20, labelsize=7)
    figures.append(save(fig, "response_recovery_comparison.png"))

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = np.arange(len(abl_summary)); w = 0.38
    ax.bar(x - w/2, abl_summary["isolation_effectiveness_pct"], w, label="Isolation effectiveness (%)")
    ax.bar(x + w/2, abl_summary["services_restored_pct"], w, label="Services restored (%)")
    ax.set_xticks(x); ax.set_xticklabels(abl_summary["variant"], rotation=15, fontsize=7.5); ax.set_ylim(0, 105); ax.legend(fontsize=7.5)
    ax.set_title("Ablation: isolation effectiveness and service restoration"); figures.append(save(fig, "ablation_comparison.png"))

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    axes[0].bar(labels, [policies[k]["messages_per_incident"] for k in policies], color="#6b46c1")
    axes[0].set_ylabel("Messages / incident"); axes[0].set_title("Communication overhead"); axes[0].tick_params(axis="x", rotation=20, labelsize=7)
    axes[1].bar(["RF", "MLP"], [rf["inference_latency_ms_per_sample"], results["MLP (sklearn, 64-32)"]["inference_latency_ms_per_sample"]], color="#2c7a7b")
    axes[1].set_ylabel("Inference latency (ms / flow)"); axes[1].set_title("Computational overhead"); figures.append(save(fig, "overhead_chart.png"))

    fig, ax = plt.subplots(figsize=(6, 3.8))
    top = importance.head(10).iloc[::-1]; ax.barh(top["feature"], top["importance"], color="#2b6cb0")
    ax.set_xlabel("Random Forest feature importance"); ax.set_title("Top-10 detection features"); figures.append(save(fig, "feature_importance.png"))

    # ---------- Summary JSON: single source of truth ----------
    nominal = puf_df.iloc[0]; extreme = puf_df.iloc[-1]
    summary = {
        "paper": "Silicon Root of Trust: An Agentic AI-Driven Autonomous Cyber Defense Framework for Hardware-Attested Security, Threat Detection, and Self-Healing Resilience in Semiconductor-Based IoT Ecosystems",
        "author": "MM Alam", "seed": SEED, "dataset_status": "SYNTHETIC SIMULATION DATA - not real traffic (see research/dataset_note.md)",
        "dataset": {"n_samples": int(len(df)), "n_features": len(detection.FEATURES), "class_balance": {k: int(v) for k, v in balance.items()},
                    "train_test_split": "70/30 stratified, seed 42"},
        "puf_authentication": {"response_bits": 128, "threshold_bits": 19,
            "nominal_25C": {"FAR": R(nominal["FAR"]), "FRR": R(nominal["FRR"]), "reliability_pct": R(nominal["authentication_reliability_pct"])},
            "extreme_105C": {"FAR": R(extreme["FAR"]), "FRR": R(extreme["FRR"]), "reliability_pct": R(extreme["authentication_reliability_pct"])},
            "authentication_latency_ms_per_verification": R(puf_latency_ms)},
        "detection": {name: {k: (R(v) if isinstance(v, float) else v) for k, v in m.items()} for name, m in results.items()},
        "detection_confusion_matrix_random_forest": {"tn": rf["tn"], "fp": rf["fp"], "fn": rf["fn"], "tp": rf["tp"]},
        "per_attack_detection_random_forest": per_attack[["attack", "n_test", "detection_rate_recall"]].to_dict("records"),
        "response_policies": {k: {kk: R(vv) for kk, vv in v.items()} for k, v in policies.items()},
        "ablation": abl_rows,
        "ablation_no_puf_detection": {k: R(v) for k, v in no_puf_det.items()},
        "overhead": {"agent_messages_per_incident_full_system": R(full["messages_per_incident"]),
                     "agent_bytes_per_incident_full_system": R(full["bytes_per_incident"]),
                     "rf_inference_latency_ms_per_flow": rf["inference_latency_ms_per_sample"],
                     "rf_model_size_kb": rf["model_size_kb"], "rf_train_time_s": rf["train_time_s"],
                     "mlp_inference_latency_ms_per_flow": results["MLP (sklearn, 64-32)"]["inference_latency_ms_per_sample"],
                     "mlp_model_size_kb": results["MLP (sklearn, 64-32)"]["model_size_kb"]},
        "figures": figures,
    }
    with open(os.path.join(P["results"], "results_summary.json"), "w") as f: json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
