"""
Contribution 2: AI-based threat detection.

Dataset status: SYNTHETIC SIMULATION DATA (see research/dataset_note.md).
CICIoT2023 / TON_IoT / Edge-IIoTset are multi-GB, form-/account-gated downloads;
they could not be retrieved in this environment, so a clearly labelled synthetic
dataset (network-flow + device-telemetry features) was generated with seed 42.
No result in this module is measured on real traffic.
"""
import time, pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix, roc_curve, precision_recall_curve)
from common import SEED

FEATURES = ["flow_duration_s","packet_count","byte_count","mean_packet_size","packet_rate",
    "syn_ratio","dst_port_entropy","unique_dst_ips","tcp_flag_anomaly","payload_entropy",
    "cpu_util","memory_util","power_draw_w","firmware_hash_mismatch","attestation_score",
    "rssi_dbm","retransmission_rate","inter_arrival_std","failed_auth_attempts","packet_size_std"]
CLASSES = ["benign","ddos","port_scan","malware_c2","firmware_tampering","rogue_device"]
N_PER_ATTACK = 2400
N_BENIGN = 12000

def _gen_benign_like(rng, n):
    """Benign-profile feature block used for the stealthy attack fraction."""
    return _gen(rng, "benign", n) if n > 0 else pd.DataFrame(columns=FEATURES)

def _gen(rng, cls, n):
    """Per-class feature generation with overlapping (non-separable) distributions."""
    g = lambda mu, sd: rng.normal(mu, sd, n)
    d = {
        "flow_duration_s": g(12, 6), "packet_count": g(60, 30), "byte_count": g(30000, 15000),
        "mean_packet_size": g(500, 150), "packet_rate": g(8, 4), "syn_ratio": g(0.25, 0.10),
        "dst_port_entropy": g(1.2, 0.5), "unique_dst_ips": g(3, 2), "tcp_flag_anomaly": g(0.05, 0.05),
        "payload_entropy": g(5.0, 0.8), "cpu_util": g(0.35, 0.15), "memory_util": g(0.45, 0.15),
        "power_draw_w": g(3.0, 0.8), "firmware_hash_mismatch": (rng.random(n) < 0.01).astype(float),
        "attestation_score": np.clip(g(0.93, 0.05), 0, 1), "rssi_dbm": g(-55, 8),
        "retransmission_rate": g(0.03, 0.02), "inter_arrival_std": g(0.08, 0.04),
        "failed_auth_attempts": rng.poisson(0.3, n).astype(float), "packet_size_std": g(180, 60),
    }
    if cls == "ddos":
        d.update(packet_count=g(650,380), byte_count=g(280000,200000), packet_rate=g(140,90),
                 syn_ratio=g(0.65,0.18), flow_duration_s=g(7,4), cpu_util=g(0.72,0.16),
                 retransmission_rate=g(0.11,0.06), power_draw_w=g(4.1,1.1))
    elif cls == "port_scan":
        d.update(dst_port_entropy=g(2.8,0.9), unique_dst_ips=g(16,11), packet_count=g(150,80),
                 mean_packet_size=g(160,90), syn_ratio=g(0.78,0.15), packet_size_std=g(80,45),
                 flow_duration_s=g(5,3), tcp_flag_anomaly=g(0.28,0.16))
    elif cls == "malware_c2":
        d.update(payload_entropy=g(6.4,1.0), unique_dst_ips=g(3,2), flow_duration_s=g(32,18),
                 inter_arrival_std=g(0.04,0.03), byte_count=g(60000,35000), packet_rate=g(13,7),
                 attestation_score=np.clip(g(0.78,0.14),0,1))
    elif cls == "firmware_tampering":
        d.update(firmware_hash_mismatch=(rng.random(n) < 0.55).astype(float),
                 attestation_score=np.clip(g(0.55,0.20),0,1), cpu_util=g(0.50,0.19),
                 failed_auth_attempts=rng.poisson(1.2,n).astype(float), power_draw_w=g(3.5,1.0))
    elif cls == "rogue_device":
        d.update(attestation_score=np.clip(g(0.38,0.20),0,1),
                 failed_auth_attempts=rng.poisson(3.5,n).astype(float), rssi_dbm=g(-70,10),
                 firmware_hash_mismatch=(rng.random(n) < 0.30).astype(float),
                 dst_port_entropy=g(1.7,0.8), unique_dst_ips=g(6,4))
    df = pd.DataFrame(d)
    if cls != "benign":
        # Stealthy fraction: 10% of attack samples mimic benign telemetry/flow profiles,
        # which creates realistic class overlap and prevents near-perfect separability.
        stealth = rng.random(n) < 0.10
        if stealth.any():
            benign_like = _gen_benign_like(rng, int(stealth.sum()))
            for c in FEATURES:
                df.loc[stealth, c] = benign_like[c].values
    df["label"] = cls
    return df

def generate_dataset():
    rng = np.random.default_rng(SEED)
    parts = [_gen(rng, "benign", N_BENIGN)] + [_gen(rng, c, N_PER_ATTACK) for c in CLASSES[1:]]
    df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    for c in ["flow_duration_s","packet_count","byte_count","packet_rate","unique_dst_ips"]:
        df[c] = df[c].clip(lower=0)
    df["cpu_util"] = df["cpu_util"].clip(0, 1); df["memory_util"] = df["memory_util"].clip(0, 1)
    df["syn_ratio"] = df["syn_ratio"].clip(0, 1); df["retransmission_rate"] = df["retransmission_rate"].clip(0, 1)
    return df

def _metrics(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob),
            "fpr": fp / (fp + tn), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

def rule_based_predict(X):
    """Signature baseline: hand-written thresholds, no learning, no attestation fusion."""
    score = ((X["packet_rate"] > 100).astype(int) + (X["syn_ratio"] > 0.7).astype(int)
             + (X["dst_port_entropy"] > 3.0).astype(int) + (X["firmware_hash_mismatch"] > 0).astype(int)
             + (X["failed_auth_attempts"] > 4).astype(int) + (X["payload_entropy"] > 6.8).astype(int))
    return (score >= 2).astype(int), (score / 6.0)

def run_detection(df):
    from sklearn.model_selection import train_test_split
    y_bin = (df["label"] != "benign").astype(int)
    Xtr, Xte, ytr, yte, ltr, lte = train_test_split(df[FEATURES], y_bin, df["label"],
                                                    test_size=0.30, random_state=SEED, stratify=y_bin)
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        "MLP (sklearn, 64-32)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=SEED)),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
    }
    results, curves, trained = {}, {}, {}
    for name, model in models.items():
        t0 = time.perf_counter(); model.fit(Xtr, ytr); train_s = time.perf_counter() - t0
        t0 = time.perf_counter(); prob = model.predict_proba(Xte)[:, 1]; infer_s = time.perf_counter() - t0
        pred = (prob >= 0.5).astype(int)
        m = _metrics(yte.values, pred, prob); m["train_time_s"] = round(train_s, 3)
        m["inference_latency_ms_per_sample"] = round(infer_s / len(Xte) * 1000, 4)
        m["model_size_kb"] = round(len(pickle.dumps(model)) / 1024, 1)
        results[name] = m; trained[name] = model
        fpr_, tpr_, _ = roc_curve(yte, prob); curves[name] = ("roc", fpr_, tpr_)
        prec, rec, _ = precision_recall_curve(yte, prob); curves[name + " PR"] = ("pr", rec, prec)
    pred_rb, prob_rb = rule_based_predict(Xte)
    results["Rule-based signature"] = _metrics(yte.values, pred_rb.values, prob_rb.values)
    results["Rule-based signature"].update(train_time_s=0.0, inference_latency_ms_per_sample=0.0, model_size_kb=0.0)
    fpr_, tpr_, _ = roc_curve(yte, prob_rb); curves["Rule-based signature"] = ("roc", fpr_, tpr_)
    prec, rec, _ = precision_recall_curve(yte, prob_rb); curves["Rule-based signature PR"] = ("pr", rec, prec)

    # Per-attack detection (recall per attack class, Random Forest, binary head per class subset)
    rf = trained["Random Forest"]; prob_te = rf.predict_proba(Xte)[:, 1]; pred_te = (prob_te >= 0.5).astype(int)
    per_attack = []
    for cls in CLASSES[1:]:
        mask = (lte == cls).values
        per_attack.append({"attack": cls, "n_test": int(mask.sum()),
                           "detection_rate_recall": float(np.mean(pred_te[mask]))})
    # Ablation (detection side): RF without attestation-derived features
    drop = ["attestation_score", "firmware_hash_mismatch", "failed_auth_attempts"]
    rf2 = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf2.fit(Xtr.drop(columns=drop), ytr); prob2 = rf2.predict_proba(Xte.drop(columns=drop))[:, 1]
    no_puf_det = _metrics(yte.values, (prob2 >= 0.5).astype(int), prob2)
    per_attack_no_puf = []
    pred2 = (prob2 >= 0.5).astype(int)
    for cls in CLASSES[1:]:
        mask = (lte == cls).values
        per_attack_no_puf.append({"attack": cls, "detection_rate_recall_no_puf": float(np.mean(pred2[mask]))})
    importance = pd.DataFrame({"feature": FEATURES, "importance": rf.feature_importances_}).sort_values("importance", ascending=False)
    return results, curves, pd.DataFrame(per_attack), pd.DataFrame(per_attack_no_puf), importance, no_puf_det, Xte, yte

if __name__ == "__main__":
    df = generate_dataset(); print(df["label"].value_counts().to_dict())
    res, *_ = run_detection(df); print(pd.DataFrame(res).T)
