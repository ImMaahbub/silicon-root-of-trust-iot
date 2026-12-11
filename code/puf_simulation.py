"""
Contribution 1: Hardware-backed device authentication via a simulated arbiter PUF.

Model: 128-stage arbiter PUF. Each device has secret stage-delay weights w ~ N(0,1).
Challenge bits are transformed to the standard additive delay feature vector phi,
response bit = sign(phi . w). A 128-bit response is built from 128 challenges.
Environmental noise / temperature drift is modelled as Gaussian perturbation of the
stage weights at readout time. A fuzzy-extractor-style helper-data step is modelled
conceptually as (a) 3-read majority voting (repetition correction) and
(b) Hamming-distance threshold acceptance (accept if HD <= 19 of 128 bits, i.e. 15%).
No chip design or fabrication is claimed: this is a software model of a PUF.
"""
import time
import numpy as np
import pandas as pd
from common import SEED

N_BITS = 128
THRESHOLD_BITS = 19  # 15% of 128

def _responses(weights, challenges, rng, noise_std):
    """weights: (D,128), challenges: (C,128) of +/-1 -> responses (D,C) bits."""
    # phi transform: phi_k = prod_{i>=k} c_i  (standard arbiter PUF feature map)
    phi = np.cumprod(challenges[:, ::-1], axis=1)[:, ::-1]  # (C,128)
    w = weights + rng.normal(0, noise_std, size=weights.shape) if noise_std > 0 else weights
    vals = phi @ w.T  # (C,D)
    return (vals > 0).astype(np.uint8).T  # (D,C)

def run_puf():
    rng = np.random.default_rng(SEED)
    n_devices = 100
    weights = rng.normal(0, 1, size=(n_devices, N_BITS))
    challenges = rng.choice([-1.0, 1.0], size=(N_BITS, N_BITS))
    enrolled = _responses(weights, challenges, rng, 0.0)

    conditions = [
        ("Nominal (25C)", 25, 0.05),
        ("Mild (45C)", 45, 0.12),
        ("Moderate (65C)", 65, 0.20),
        ("High (85C)", 85, 0.35),
        ("Extreme (105C)", 105, 0.55),
    ]
    rows = []
    for label, temp, noise in conditions:
        # Genuine attempts: 20 per device, with 3-read majority vote (helper-data model)
        frr_trials, far_trials = [], []
        for _ in range(20):
            reads = np.stack([_responses(weights, challenges, rng, noise) for _ in range(3)])
            voted = (reads.sum(axis=0) >= 2).astype(np.uint8)
            hd_genuine = np.count_nonzero(voted != enrolled, axis=1)
            frr_trials.extend((hd_genuine > THRESHOLD_BITS).tolist())
            # Impostor: a different device's weights answering the same challenges.
            # Rotation by a random offset (1..n-1) is a guaranteed derangement:
            # a plain random permutation has ~1 fixed point per 100 devices, which
            # would falsely inflate FAR by ~1%.
            perm = np.roll(np.arange(n_devices), int(rng.integers(1, n_devices)))
            hd_impostor = np.count_nonzero(voted != enrolled[perm], axis=1)
            far_trials.extend((hd_impostor <= THRESHOLD_BITS).tolist())
        frr = float(np.mean(frr_trials)); far = float(np.mean(far_trials))
        rows.append({
            "condition": label, "temperature_C": temp, "noise_std": noise,
            "threshold_bits": THRESHOLD_BITS, "response_bits": N_BITS,
            "genuine_trials": len(frr_trials), "impostor_trials": len(far_trials),
            "FAR": far, "FRR": frr, "authentication_reliability_pct": round(100 * (1 - frr), 3),
        })
    df = pd.DataFrame(rows)

    # Authentication latency: time enrolment-check verification (HD computation)
    probe = _responses(weights[:1], challenges, rng, 0.05)
    t0 = time.perf_counter()
    reps = 5000
    for _ in range(reps):
        _ = np.count_nonzero(probe != enrolled[:1])
    latency_ms = (time.perf_counter() - t0) / reps * 1000.0
    return df, float(latency_ms)

if __name__ == "__main__":
    df, lat = run_puf()
    print(df.to_string(index=False)); print(f"auth latency ms: {lat:.4f}")
