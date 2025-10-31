# Physics-Informed Inverse Thermometry for Laser Additive Manufacturing

Author: **Anna Piakina** (Skolkovo Institute of Science and Technology, 2025)  
Supervisor: Stanislav Evlashin  
Course: Technologies of Science-Informed Machine Learning (TSIML)

---

### 📘 Project Summary
This repository implements a **differentiable advection–diffusion solver** for steady-state heat transfer with a moving Gaussian laser source.  
The model infers process parameters (laser power P, scan speed v) from sparse noisy temperature probes using gradient-based optimization through the PDE solver.

**Goal:** demonstrate how physics-informed learning recovers physically consistent temperature fields under sparse sensing.

---

### 🧩 Contents
- `solver.py` — steady-state advection–diffusion solver (5-point Laplacian + upwind)
- `inverse.py` — physics-informed inverse optimization
- `baselines.py` — grid-search and MLP comparison
- `eval_fast.py` — pipeline for baselines + PI run + plots
- `config.yaml` — experiment configuration
- `data.py` — synthetic probe dataset generation

---

### 🚀 Run Experiment

```bash
python data.py
python eval_fast.py --cfg config.yaml --K 4 --snr 15
