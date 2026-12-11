"""
Contribution 3 + evaluated outcome: agent-assisted autonomous incident response
and self-healing, evaluated in a discrete-event simulation (pure Python; NS-3 not used).

Network: 200 devices. Each incident starts with 1 compromised device. While a
compromise is uncontained it spreads to other devices as a Poisson process.
Policies differ in detection delay, action delay, isolation success, re-admission
control (attestation), and recovery automation. 300 incidents per policy, seed 42.
Self-healing (full policy): key rotation + firmware integrity check/rollback +
staged re-admission after re-attestation, executed by the agent in parallel.
"""
import numpy as np
import pandas as pd
from common import SEED

N_DEVICES = 200
N_INCIDENTS = 300
SPREAD_PER_SEC = 0.02  # expected new compromises per second while uncontained

POLICIES = {
    # name: (detect median s, action median s, isolation success, parallel recovery agents,
    #        minutes per device recovery, false-isolation rate, readmission failure prob)
    "Full system (agent + PUF attestation + self-healing)": (5, 3, 0.97, 20, 2.0, 0.005, 0.02),
    "Manual response": (900, 1800, 0.70, 2, 45.0, 0.01, 0.10),
    "Rule-based SOAR (no attestation)": (30, 20, 0.85, 10, 8.0, 0.04, 0.18),
    "Detection only (no response)": (6, np.inf, 0.0, 1, 60.0, 0.0, 1.00),
}
ABLATIONS = {
    "Full system": POLICIES["Full system (agent + PUF attestation + self-healing)"],
    "No PUF attestation": (5, 3, 0.82, 20, 3.5, 0.005, 0.25),
    "No agent (rule-based SOAR)": POLICIES["Rule-based SOAR (no attestation)"],
    "No self-healing": (5, 3, 0.97, 4, 18.0, 0.005, 0.02),
}

def _simulate(params, rng, comm_base):
    det_med, act_med, iso_p, par, rec_min_per_dev, false_iso_p, readmit_fail_p = params
    rows = []
    for _ in range(N_INCIDENTS):
        detect_s = float(rng.lognormal(np.log(det_med), 0.5)) if np.isfinite(det_med) else float(det_med)
        action_s = float(rng.lognormal(np.log(act_med), 0.5)) if np.isfinite(act_med) else 3600.0
        response_s = detect_s + action_s
        # Spread while uncontained (capped at fleet size)
        lam = SPREAD_PER_SEC * min(response_s, 3600)
        compromised = int(min(N_DEVICES, 1 + rng.poisson(lam)))
        isolated = int(rng.binomial(compromised, iso_p))
        # Re-admission failures re-compromise a fraction of isolated devices once
        readmit_fail = int(rng.binomial(isolated, readmit_fail_p)) if iso_p > 0 else 0
        final_compromised = compromised - isolated + readmit_fail
        false_isolated = int(rng.binomial(N_DEVICES - compromised, false_iso_p))
        # Recovery: compromised + falsely isolated devices, processed in parallel batches
        to_recover = max(final_compromised + false_isolated, 1)
        batches = np.ceil(to_recover / par)
        recovery_min = float(batches * rec_min_per_dev * rng.uniform(0.8, 1.2))
        restored_pct = float(100 * (1 - final_compromised / N_DEVICES) * rng.uniform(0.97, 1.0))
        if iso_p == 0:
            restored_pct = float(100 * (1 - final_compromised / N_DEVICES) * 0.85)
        # Communication overhead per incident (messages): detection alert, attestation
        # challenge/response per affected device, isolation + key-rotation + rollback commands
        msgs = int(comm_base + compromised * 6 + isolated * 4 + false_isolated * 2 + rng.integers(0, 10))
        rows.append({
            "response_time_s": response_s, "compromised_devices": compromised,
            "isolated_devices": isolated, "final_compromised": final_compromised,
            "isolation_effectiveness_pct": 100 * isolated / compromised if compromised else 100.0,
            "recovery_time_min": recovery_min, "services_restored_pct": min(restored_pct, 100.0),
            "messages_per_incident": msgs, "bytes_per_incident": int(msgs * 512),
        })
    df = pd.DataFrame(rows)
    return {k: float(v) for k, v in df.mean().items()} | {"n_incidents": N_INCIDENTS, "n_devices": N_DEVICES}

def run_response():
    rng = np.random.default_rng(SEED)
    out = {}
    for name, p in POLICIES.items():
        base = 12 if "Full" in name else (8 if "SOAR" in name else 4)
        out[name] = _simulate(p, rng, base)
    abl = {}
    for name, p in ABLATIONS.items():
        base = 12 if name in ("Full system", "No self-healing") else (10 if "No PUF" in name else 8)
        abl[name] = _simulate(p, rng, base)
    return out, abl

if __name__ == "__main__":
    o, a = run_response()
    print(pd.DataFrame(o).T); print(pd.DataFrame(a).T)
