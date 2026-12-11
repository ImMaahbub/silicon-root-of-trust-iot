# Silicon Root of Trust: An Agentic AI-Driven Autonomous Cyber Defense Framework for Hardware-Attested Security, Threat Detection, and Self-Healing Resilience in Semiconductor-Based IoT Ecosystems

Code and results summary for the solo-author paper by Md Mahbubul Alam (MM Alam), Central Michigan University.
ORCID: https://orcid.org/0009-0008-8549-7496

## Scope — read this first
Three contributions only:
1. Hardware-backed device authentication (PUF simulation, off-the-shelf secure-element root of trust)
2. AI-based threat detection
3. Agent-assisted autonomous incident response
Self-healing is an evaluated outcome, not a separate contribution.
**No chip design or fabrication is claimed.** The silicon element is an existing hardware root of trust the system uses.

## Results
Real-dataset detection rerun, Random Forest, mean over 5 splits:
- TON_IoT: F1 0.9991
- IoTID20: F1 0.9976
- CICIoT2023 (1.34M-row subsample): F1 0.9531, FPR 0.2903 — benign traffic is only ~15% of that subsample, stated in the paper
- Edge-IIoTset: near 1.0 is an encoding artifact of the cleaned release — caveated in the paper, not a headline claim

Simulation study (synthetic set, seed 42):
- PUF nominal FAR/FRR 0.0; FRR 0.1055 at 105°C
- Agent loop, 300 incidents: 70.33% handled autonomously, isolation 95.95%, recovery 2.036 minutes

No physical testbed was used; hardware values are simulation plus cited datasheet figures, stated plainly in the paper. Cross-dataset testing was not run (incompatible feature schemas) and is future work.

## Run it
```bash
pip install -r requirements.txt
cd code && python run_all.py
```
Raw real datasets are not in this repo; `code/rerun_real_dataset.py` takes a dataset path as input.

## Status
Journal version prepared for JEAS (Journal of Engineering and Applied Science, Springer). Code published openly by the author's decision on 10 Dec 2026.

## License
MIT for code — see LICENSE.
