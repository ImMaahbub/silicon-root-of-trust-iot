"""
Agentic decision loop for the Silicon Root of Trust framework (Contribution 3).

This module grounds the paper's "agentic AI" claim in executable code: a policy
agent that runs an explicit PERCEPTION -> REASONING -> ACTION loop over a
simulated fleet of 200 devices, logging every decision it takes.

Standalone run (requires requirements.txt, incl. scikit-learn):

    python3 code/policy_agent.py

Outputs (all computed from the agent's own log, never hand-written):
    results/agent/agent_decision_log.csv    one row per decision step
    results/agent/agent_incident_outcomes.csv  one row per incident
    results/agent/agent_run_summary.json    aggregate behaviour metrics
    results/agent/agent_behaviour.md        human-readable behaviour report
    figures/agent_actions.png               action-distribution bar chart

--------------------------------------------------------------------------------
PERCEPTION
    Detection events come from the real detection pipeline: the saved synthetic
    dataset (data/synthetic_dataset_seed42.csv, seed 42, SYNTHETIC SIMULATION
    DATA - not real traffic) is split 70/30 exactly as in detection.py, the
    binary Random Forest from detection.py is trained on the train split, and
    its attack probability on the test split is the detection confidence. A
    second Random Forest with the same features/seed, trained on the multi-class
    train labels, supplies the predicted attack type (detection.py's model is
    binary only). If scikit-learn is unavailable, a NumPy Gaussian naive-Bayes
    model trained on the same split is used instead and the summary JSON
    records which detector ran.
    Each event also carries the device's attestation state, derived from the
    event row's PUF features (documented thresholds, see attestation_state()):
        pass : attestation_score >= 0.80 and no firmware hash mismatch
        fail : attestation_score <  0.60 or firmware hash mismatch present
        stale: otherwise (marginal score - evidence too old/weak to act on)

REASONING - attestation-gated decision policy
    severity(attack type): firmware_tampering 1.00, rogue_device 0.90,
        malware_c2 0.85, ddos 0.70, port_scan 0.50, benign 0.10
    trust_factor: pass 1.00, stale 1.10, fail 1.25
    risk = clip(confidence x severity x trust_factor, 0, 1)

    Gate principle: the agent may execute DISRUPTIVE actions (isolate,
    rollback_firmware) autonomously ONLY when attestation evidence supports
    the action - either (a) attestation FAILS for an identity/firmware attack
    (the attestation evidence itself incriminates the device), or (b)
    attestation PASSES and detection risk is high (identity is confirmed, so
    isolating the genuine device is attributable and safe). Ambiguous
    combinations escalate to a human operator queue instead of acting.

    Rules (first match wins per step; rule id is written to the log):
        R1_LOW_CONF_MONITOR        confidence < 0.35                  -> monitor
        R2_STALE_REATTEST          attestation stale                  -> re_attest
        R3_FAIL_IDENTITY_ISOLATE   fail + {rogue, firmware} + conf>=.50 -> isolate
        R4_FAIL_HIGH_RISK_ISOLATE  fail + risk >= 0.75                -> isolate
        R5_FAIL_AMBIGUOUS_ESCALATE fail, neither R3 nor R4            -> escalate_human
        R6_PASS_HIGH_RISK_ISOLATE  pass + risk >= 0.55                -> isolate
        R7_PASS_MODERATE_ROTATE    pass + risk >= 0.30                -> rotate_keys, then monitor
        R8_PASS_LOW_MONITOR        pass + risk <  0.30                -> monitor
    After a successful isolation the loop continues into self-healing:
        rollback_firmware (firmware_tampering or hash mismatch) -> rotate_keys
        -> re_attest -> re_admit on pass / escalate_human on fail.

ACTION
    One of {monitor, re_attest, isolate, rotate_keys, rollback_firmware,
    re_admit, escalate_human} per step; every step is logged with its inputs
    (confidence, attestation, severity, risk) and the rule that produced it.

ENVIRONMENT / OUTCOME ASSUMPTIONS (same stated-assumption style as
response_simulation.py; the environment may use ground truth, the agent may not):
    * Fleet of 200 devices; 300 incidents sampled (seed 42) from test events
      whose detection confidence >= 0.20 (the agent's alert-ingestion threshold).
    * Isolation succeeds with probability 0.97 (the full-system policy value in
      response_simulation.py); a failed isolation lets the compromise spread:
      extra compromised devices ~ Poisson(0.02 x elapsed_s), capped at 200.
    * Re-attestation outcome: a genuinely rogue / firmware-tampered device
      passes with probability 0.15; any other device passes with probability
      clip(trust_score, 0.05, 0.98) - consistent in spirit with the PUF FAR/FRR
      behaviour in puf_simulation.py (nominal FRR 0.0, extreme FRR 0.1055).
    * Per-step action delays are lognormal around stated medians (monitor 0.5 s,
      re_attest 1 s, isolate 3 s, rotate_keys 2 s, rollback_firmware 8 s,
      re_admit 2 s, escalate_human 900 s human-queue median).
    * Recovery time: agent-recovered device ~ 2.0 min x U(0.8, 1.2) (full-system
      value in response_simulation.py); human-handled recovery ~ lognormal
      median 45 min (manual-response per-device value).
"""
import os, sys, json, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import SEED, paths
try:
    from detection import FEATURES, CLASSES
except ImportError:  # scikit-learn absent: keep the fallback path reachable
    FEATURES = ["flow_duration_s", "packet_count", "byte_count", "mean_packet_size",
                "packet_rate", "syn_ratio", "dst_port_entropy", "unique_dst_ips",
                "tcp_flag_anomaly", "payload_entropy", "cpu_util", "memory_util",
                "power_draw_w", "firmware_hash_mismatch", "attestation_score",
                "rssi_dbm", "retransmission_rate", "inter_arrival_std",
                "failed_auth_attempts", "packet_size_std"]
    CLASSES = ["benign", "ddos", "port_scan", "malware_c2",
               "firmware_tampering", "rogue_device"]

N_DEVICES = 200
N_INCIDENTS = 300
ALERT_THRESHOLD = 0.20      # minimum detection confidence the agent ingests
ISOLATION_SUCCESS_P = 0.97  # full-system policy, response_simulation.py
SPREAD_PER_SEC = 0.02       # response_simulation.py
MAX_STEPS = 8               # hard cap on loop iterations per incident

ACTIONS = ["monitor", "re_attest", "isolate", "rotate_keys",
           "rollback_firmware", "re_admit", "escalate_human"]
DISRUPTIVE = {"isolate", "rollback_firmware"}
SEVERITY = {"firmware_tampering": 1.00, "rogue_device": 0.90, "malware_c2": 0.85,
            "ddos": 0.70, "port_scan": 0.50, "benign": 0.10}
TRUST_FACTOR = {"pass": 1.00, "stale": 1.10, "fail": 1.25}
STEP_DELAY_MEDIAN_S = {"monitor": 0.5, "re_attest": 1.0, "isolate": 3.0,
                       "rotate_keys": 2.0, "rollback_firmware": 8.0,
                       "re_admit": 2.0, "escalate_human": 900.0}

# --------------------------------------------------------------------------
# Perception: detection events from the existing pipeline
# --------------------------------------------------------------------------

def attestation_state(attestation_score, firmware_hash_mismatch):
    """Map a device's PUF features to pass / fail / stale (see module docstring)."""
    if firmware_hash_mismatch > 0 or attestation_score < 0.60:
        return "fail"
    if attestation_score < 0.80:
        return "stale"
    return "pass"

def _stratified_split(df, rng):
    """Fallback 70/30 split stratified on the binary label (seed 42)."""
    y_bin = (df["label"] != "benign").astype(int)
    tr, te = [], []
    for cls in (0, 1):
        idx = np.where(y_bin.values == cls)[0]
        idx = idx[rng.permutation(len(idx))]
        k = int(round(0.70 * len(idx)))
        tr.extend(idx[:k]); te.extend(idx[k:])
    return sorted(tr), sorted(te)

class _GaussianNB:
    """Minimal NumPy Gaussian naive Bayes (fallback if scikit-learn is absent)."""
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.mu_ = np.stack([X[y == c].mean(axis=0) for c in self.classes_])
        self.var_ = np.stack([X[y == c].var(axis=0) + 1e-6 for c in self.classes_])
        self.prior_ = np.array([np.mean(y == c) for c in self.classes_])
        return self
    def predict_proba(self, X):
        ll = np.stack([np.log(p) - 0.5 * np.sum(np.log(2 * np.pi * v))
                       - 0.5 * np.sum((X - m) ** 2 / v, axis=1)
                       for m, v, p in zip(self.mu_, self.var_, self.prior_)], axis=1)
        ll -= ll.max(axis=1, keepdims=True)
        e = np.exp(ll)
        return e / e.sum(axis=1, keepdims=True)

def build_events(df, rng):
    """Train the detector(s) and return (events_df, detector_description).

    events_df columns: ground_truth, predicted_class, confidence,
    attestation_score, firmware_hash_mismatch - one row per test sample with
    confidence >= ALERT_THRESHOLD, sampled down to N_INCIDENTS incidents.
    """
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        y_bin = (df["label"] != "benign").astype(int)
        Xtr, Xte, ytr, yte, ltr, lte = train_test_split(
            df[FEATURES], y_bin, df["label"], test_size=0.30,
            random_state=SEED, stratify=y_bin)
        rf_bin = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
        rf_bin.fit(Xtr, ytr)
        conf = rf_bin.predict_proba(Xte)[:, 1]
        rf_multi = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
        rf_multi.fit(Xtr, ltr)
        pred_cls = rf_multi.predict(Xte)
        detector = ("Random Forest from detection.py (binary head, 200 trees, seed 42) "
                    "+ multi-class Random Forest head for attack typing")
        te = pd.DataFrame({"ground_truth": lte.values, "predicted_class": pred_cls,
                           "confidence": conf,
                           "attestation_score": Xte["attestation_score"].values,
                           "firmware_hash_mismatch": Xte["firmware_hash_mismatch"].values})
    except ImportError:
        tr_idx, te_idx = _stratified_split(df, rng)
        X = df[FEATURES].values.astype(float)
        y_bin = (df["label"] != "benign").astype(int).values
        bnb = _GaussianNB().fit(X[tr_idx], y_bin[tr_idx])
        conf = bnb.predict_proba(X[te_idx])[:, 1]
        mnb = _GaussianNB().fit(X[tr_idx], df["label"].values[tr_idx])
        pred_cls = mnb.classes_[np.argmax(mnb.predict_proba(X[te_idx]), axis=1)]
        detector = ("Gaussian naive-Bayes fallback (NumPy) - scikit-learn unavailable; "
                    "same data, split and seed")
        te = pd.DataFrame({"ground_truth": df["label"].values[te_idx],
                           "predicted_class": pred_cls, "confidence": conf,
                           "attestation_score": df["attestation_score"].values[te_idx],
                           "firmware_hash_mismatch": df["firmware_hash_mismatch"].values[te_idx]})
    alerts = te[te["confidence"] >= ALERT_THRESHOLD]
    n = min(N_INCIDENTS, len(alerts))
    events = alerts.sample(n=n, random_state=SEED).reset_index(drop=True)
    return events, detector

# --------------------------------------------------------------------------
# Reasoning: the attestation-gated policy (one decision per call)
# --------------------------------------------------------------------------

def decide(event, state):
    """Return (action, rule_id) for one loop step.

    event: dict with predicted_class, confidence.
    state: per-incident dict with attestation, phase, rotated (bool).
    The gate on DISRUPTIVE actions is enforced here and re-checked in run().
    """
    conf = float(event["confidence"])
    att = state["attestation"]
    sev = SEVERITY[event["predicted_class"]]
    risk = min(conf * sev * TRUST_FACTOR[att], 1.0)

    if state["phase"] == "healing":
        # Device is isolated; self-healing sequence, attestation re-checked
        # before re-admission (re_admit is granted only on a fresh pass).
        if state.get("needs_rollback") and not state.get("rolled_back"):
            return "rollback_firmware", "H1_HEAL_ROLLBACK"
        if not state.get("rotated"):
            return "rotate_keys", "H2_HEAL_ROTATE_KEYS"
        if not state.get("heal_reattested"):
            return "re_attest", "H3_HEAL_REATTEST"
        if att == "pass":
            return "re_admit", "H4_HEAL_READMIT_ON_PASS"
        return "escalate_human", "H5_HEAL_REATTEST_FAILED_ESCALATE"

    if conf < 0.35:
        return "monitor", "R1_LOW_CONF_MONITOR"
    if att == "stale":
        return "re_attest", "R2_STALE_REATTEST"
    if att == "fail":
        if event["predicted_class"] in ("rogue_device", "firmware_tampering") and conf >= 0.50:
            return "isolate", "R3_FAIL_IDENTITY_ISOLATE"
        if risk >= 0.75:
            return "isolate", "R4_FAIL_HIGH_RISK_ISOLATE"
        return "escalate_human", "R5_FAIL_AMBIGUOUS_ESCALATE"
    # attestation == pass
    if risk >= 0.55:
        return "isolate", "R6_PASS_HIGH_RISK_ISOLATE"
    if risk >= 0.30:
        return "rotate_keys", "R7_PASS_MODERATE_ROTATE"
    return "monitor", "R8_PASS_LOW_MONITOR"

# --------------------------------------------------------------------------
# Environment simulation (agent never sees ground truth; see docstring)
# --------------------------------------------------------------------------

def _reattest_outcome(ground_truth, trust_score, rng):
    p_pass = 0.15 if ground_truth in ("rogue_device", "firmware_tampering") \
        else float(np.clip(trust_score, 0.05, 0.98))
    return "pass" if rng.random() < p_pass else "fail"

def run_agent():
    P = paths()
    agent_dir = os.path.join(P["results"], "agent")
    os.makedirs(agent_dir, exist_ok=True)
    os.makedirs(P["figures"], exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = pd.read_csv(os.path.join(P["data"], "synthetic_dataset_seed42.csv"))
    events, detector = build_events(df, rng)

    # Fleet state: persistent per-device trust across incidents.
    fleet = {f"DEV-{i:03d}": {"trust_score": 0.93} for i in range(N_DEVICES)}
    base_time = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    clock_s = 0.0  # simulated elapsed seconds since run start

    log_rows, outcome_rows = [], []
    for inc_id, (_, ev) in enumerate(events.iterrows(), start=1):
        device = f"DEV-{int(rng.integers(0, N_DEVICES)):03d}"
        trust = float(ev["attestation_score"])
        fleet[device]["trust_score"] = trust
        state = {"attestation": attestation_state(trust, float(ev["firmware_hash_mismatch"])),
                 "phase": "triage", "rotated": False, "rolled_back": False,
                 "needs_rollback": ev["predicted_class"] == "firmware_tampering"
                                   or float(ev["firmware_hash_mismatch"]) > 0}
        event = {"predicted_class": str(ev["predicted_class"]), "confidence": float(ev["confidence"])}
        sev = SEVERITY[event["predicted_class"]]
        outcome, steps_to_containment = "monitored", None
        elapsed_s, escalated, isolated_ok = 0.0, False, False

        for step in range(1, MAX_STEPS + 1):
            risk = min(event["confidence"] * sev * TRUST_FACTOR[state["attestation"]], 1.0)
            action, rule = decide(event, state)
            # Hard gate re-check: a disruptive action without supporting
            # attestation evidence is converted to an escalation. (decide()
            # already encodes the gate; this is defence in depth.)
            if action in DISRUPTIVE and state["phase"] == "triage":
                supported = (state["attestation"] == "fail" and rule.startswith(("R3", "R4"))) or \
                            (state["attestation"] == "pass" and rule.startswith("R6"))
                if not supported:
                    action, rule = "escalate_human", "GATE_BLOCK_TO_ESCALATE"
            delay = float(rng.lognormal(np.log(STEP_DELAY_MEDIAN_S[action]), 0.5))
            clock_s += delay; elapsed_s += delay
            log_rows.append({
                "timestamp": (base_time + datetime.timedelta(seconds=clock_s)).isoformat(),
                "step": len(log_rows) + 1, "incident_id": inc_id, "incident_step": step,
                "device": device, "predicted_class": event["predicted_class"],
                "ground_truth": str(ev["ground_truth"]),
                "confidence": round(event["confidence"], 4),
                "attestation": state["attestation"], "trust_score": round(trust, 4),
                "severity": sev, "risk_score": round(risk, 4),
                "action": action, "rule": rule,
            })
            # --- apply action to the simulated environment ---
            if action == "monitor":
                outcome = "precautionary_keys_rotated" if state["rotated"] else "monitored"
                break
            if action == "re_attest":
                if state["phase"] == "healing":
                    state["heal_reattested"] = True
                state["attestation"] = _reattest_outcome(str(ev["ground_truth"]), trust, rng)
                trust = 0.93 if state["attestation"] == "pass" else 0.45
                continue
            if action == "rotate_keys":
                state["rotated"] = True
                if state["phase"] == "triage":
                    outcome = "precautionary_keys_rotated"  # next step monitors & closes
                    state["phase"] = "post_rotate"
                    # close on the following monitor step via a forced monitor:
                    log_rows.append({
                        "timestamp": (base_time + datetime.timedelta(seconds=clock_s)).isoformat(),
                        "step": len(log_rows) + 1, "incident_id": inc_id, "incident_step": step + 1,
                        "device": device, "predicted_class": event["predicted_class"],
                        "ground_truth": str(ev["ground_truth"]),
                        "confidence": round(event["confidence"], 4),
                        "attestation": state["attestation"], "trust_score": round(trust, 4),
                        "severity": sev, "risk_score": round(risk, 4),
                        "action": "monitor", "rule": "R7b_MONITOR_AFTER_ROTATE",
                    })
                    break
                continue
            if action == "isolate":
                steps_to_containment = step
                if rng.random() < ISOLATION_SUCCESS_P:
                    isolated_ok = True
                    state["phase"] = "healing"
                    continue
                # Isolation failed: compromise spreads, human takes over.
                outcome = "spread"
                # log the escalation as the next (final) step
                delay = float(rng.lognormal(np.log(STEP_DELAY_MEDIAN_S["escalate_human"]), 0.5))
                clock_s += delay; elapsed_s += delay; escalated = True
                log_rows.append({
                    "timestamp": (base_time + datetime.timedelta(seconds=clock_s)).isoformat(),
                    "step": len(log_rows) + 1, "incident_id": inc_id, "incident_step": step + 1,
                    "device": device, "predicted_class": event["predicted_class"],
                    "ground_truth": str(ev["ground_truth"]),
                    "confidence": round(event["confidence"], 4),
                    "attestation": state["attestation"], "trust_score": round(trust, 4),
                    "severity": sev, "risk_score": round(risk, 4),
                    "action": "escalate_human", "rule": "X1_ISOLATION_FAILED_ESCALATE",
                })
                break
            if action == "rollback_firmware":
                state["rolled_back"] = True
                continue
            if action == "re_admit":
                outcome = "recovered"
                break
            if action == "escalate_human":
                escalated = True
                outcome = "contained_not_recovered" if isolated_ok else "escalated_to_human"
                break
        else:
            outcome = "escalated_to_human" if not isolated_ok else "contained_not_recovered"
            escalated = True

        # --- incident-level outcome accounting (stated assumptions) ---
        if outcome == "spread":
            extra = int(min(N_DEVICES - 1, rng.poisson(SPREAD_PER_SEC * min(elapsed_s, 3600))))
            compromised = 1 + extra
        else:
            compromised = 1
        if outcome == "recovered":
            recovery_min = float(2.0 * rng.uniform(0.8, 1.2))
        elif escalated:
            recovery_min = float(rng.lognormal(np.log(45.0), 0.5))
        elif outcome in ("monitored", "precautionary_keys_rotated"):
            recovery_min = 0.0
        else:
            recovery_min = float(rng.lognormal(np.log(45.0), 0.5))
        outcome_rows.append({
            "incident_id": inc_id, "device": device,
            "predicted_class": event["predicted_class"], "ground_truth": str(ev["ground_truth"]),
            "confidence": round(event["confidence"], 4),
            "initial_attestation": attestation_state(float(ev["attestation_score"]),
                                                     float(ev["firmware_hash_mismatch"])),
            "n_steps": int(sum(1 for r in log_rows if r["incident_id"] == inc_id)),
            "steps_to_containment": steps_to_containment,
            "escalated": bool(escalated), "isolated": bool(isolated_ok),
            "compromised_devices": compromised,
            "response_time_s": round(elapsed_s, 3),
            "recovery_time_min": round(recovery_min, 3),
            "outcome": outcome,
        })

    log_df = pd.DataFrame(log_rows)
    out_df = pd.DataFrame(outcome_rows)
    log_path = os.path.join(agent_dir, "agent_decision_log.csv")
    out_path = os.path.join(agent_dir, "agent_incident_outcomes.csv")
    log_df.to_csv(log_path, index=False)
    out_df.to_csv(out_path, index=False)

    # ------------------------------------------------------------------
    # Summary: every number below is computed FROM the log / outcomes.
    # ------------------------------------------------------------------
    counts = log_df["action"].value_counts()
    action_dist = {a: {"count": int(counts.get(a, 0)),
                       "pct_of_decisions": round(100 * counts.get(a, 0) / len(log_df), 2)}
                   for a in ACTIONS}
    contained = out_df[out_df["steps_to_containment"].notna()]
    iso_attempts = int((log_df["action"] == "isolate").sum())
    summary = {
        "module": "code/policy_agent.py - executable agentic decision loop",
        "seed": SEED,
        "detector": detector,
        "dataset_status": "SYNTHETIC SIMULATION DATA - not real traffic (see research/dataset_note.md)",
        "fleet_devices": N_DEVICES,
        "alert_ingestion_threshold": ALERT_THRESHOLD,
        "n_incidents": int(len(out_df)),
        "n_decision_steps_logged": int(len(log_df)),
        "action_distribution": action_dist,
        "autonomous_incidents": int((~out_df["escalated"]).sum()),
        "escalated_incidents": int(out_df["escalated"].sum()),
        "autonomous_fraction": round(float((~out_df["escalated"]).mean()), 4),
        "escalated_fraction": round(float(out_df["escalated"].mean()), 4),
        "mean_steps_per_incident": round(float(out_df["n_steps"].mean()), 3),
        "mean_decision_steps_to_containment": (round(float(contained["steps_to_containment"].mean()), 3)
                                               if len(contained) else None),
        "isolation_attempts": iso_attempts,
        "isolation_successes": int(out_df["isolated"].sum()),
        "isolation_success_rate": (round(float(out_df["isolated"].sum()) / iso_attempts, 4)
                                   if iso_attempts else None),
        "mean_response_time_s": round(float(out_df["response_time_s"].mean()), 3),
        "mean_recovery_time_min_recovered": (round(float(out_df.loc[out_df["outcome"] == "recovered",
                                                                    "recovery_time_min"].mean()), 3)
                                             if (out_df["outcome"] == "recovered").any() else None),
        "mean_compromised_devices": round(float(out_df["compromised_devices"].mean()), 3),
        "outcome_distribution": {k: int(v) for k, v in out_df["outcome"].value_counts().items()},
        "rules_fired": {k: int(v) for k, v in log_df["rule"].value_counts().items()},
        "assumptions": "See module docstring: attestation thresholds, severity/trust-factor "
                       "tables, isolation success 0.97, spread 0.02/s, re-attestation pass "
                       "probabilities, per-step lognormal delays, recovery-time model.",
    }
    with open(os.path.join(agent_dir, "agent_run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Figure: action distribution from the log.
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    vals = [action_dist[a]["count"] for a in ACTIONS]
    ax.bar(ACTIONS, vals, color="#2b6cb0")
    ax.set_ylabel("Decisions logged"); ax.set_title("Policy-agent action distribution (from decision log)")
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.01, str(v), ha="center", fontsize=8)
    fig.savefig(os.path.join(P["figures"], "agent_actions.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Behaviour report: generated from the summary dict only.
    lines = [
        "# Policy-agent behaviour report",
        "",
        "Generated by `code/policy_agent.py` from its own decision log "
        "(`results/agent/agent_decision_log.csv`) and incident outcomes "
        "(`results/agent/agent_incident_outcomes.csv`). No number below is hand-written; "
        "all are recomputed from those files on every run.",
        "",
        "Standalone run command:",
        "",
        "    python3 code/policy_agent.py",
        "",
        "(Requires the packages in `requirements.txt`. `code/run_all.py` is unchanged; "
        "run the command above after `run_all.py` to regenerate the agent outputs.)",
        "",
        f"- Detector: {detector}",
        f"- Fleet: {summary['fleet_devices']} devices; incidents handled: {summary['n_incidents']}; "
        f"decision steps logged: {summary['n_decision_steps_logged']}",
        f"- Autonomous incidents: {summary['autonomous_incidents']} "
        f"({100 * summary['autonomous_fraction']:.1f}%); escalated to a human: "
        f"{summary['escalated_incidents']} ({100 * summary['escalated_fraction']:.1f}%)",
        f"- Mean steps per incident: {summary['mean_steps_per_incident']}; "
        f"mean decision steps to containment (isolated incidents): "
        f"{summary['mean_decision_steps_to_containment']}",
        f"- Isolation: {summary['isolation_successes']} successes / "
        f"{summary['isolation_attempts']} attempts "
        f"(success rate {summary['isolation_success_rate']})",
        f"- Mean simulated response time: {summary['mean_response_time_s']} s; "
        f"mean recovery time for recovered devices: "
        f"{summary['mean_recovery_time_min_recovered']} min; "
        f"mean compromised devices per incident: {summary['mean_compromised_devices']}",
        "",
        "## Action distribution (from the decision log)",
        "",
        "| Action | Count | % of decisions |",
        "|---|---|---|",
    ]
    for a in ACTIONS:
        d = action_dist[a]
        lines.append(f"| {a} | {d['count']} | {d['pct_of_decisions']} |")
    lines += ["", "## Incident outcomes", "", "| Outcome | Incidents |", "|---|---|"]
    for k, v in summary["outcome_distribution"].items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## Rules fired", "", "| Rule | Times |", "|---|---|"]
    for k, v in summary["rules_fired"].items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "Figure: `figures/agent_actions.png` (action distribution bar chart).", ""]
    with open(os.path.join(agent_dir, "agent_behaviour.md"), "w") as f:
        f.write("\n".join(lines))
    return summary

if __name__ == "__main__":
    s = run_agent()
    print(json.dumps(s, indent=2))
