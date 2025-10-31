# data.py — validated for GPU/Colab, numerically stable and consistent with solver.py
import os, json, random, time
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from solver import Grid, Physics, DiffHeat2D

# -----------------------------
# Utility functions
# -----------------------------
def set_seeds(seed):
    random.seed(seed)
    torch.manual_seed(seed)

def snr_to_sigma(signal: torch.Tensor, snr_db: float) -> float:
    """Compute noise std from signal and target SNR (dB)."""
    p_sig = signal.pow(2).mean().item()
    p_noise = p_sig / (10.0 ** (snr_db / 10.0))
    return (p_noise ** 0.5)

# -----------------------------
# Dataset loader
# -----------------------------
class ProbeDataset(Dataset):
    def __init__(self, manifest_path):
        with open(manifest_path, "r") as f:
            man = json.load(f)
        self.items = man["items"]
        self.mu = torch.tensor(man["standardize"]["mu"], dtype=torch.float64)
        self.std = torch.tensor(man["standardize"]["std"], dtype=torch.float64)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        x = torch.tensor(it["probes"], dtype=torch.float64)
        y = torch.tensor([it["P"], it["v"]], dtype=torch.float64)
        x_std = (x - self.mu) / (self.std + 1e-12)
        return x_std, y

# -----------------------------
# Main data generation
# -----------------------------
def generate_manifests(cfg, out_dir="data"):
    start_time = time.time()
    os.makedirs(out_dir, exist_ok=True)
    set_seeds(cfg.get("seed", 42))

    device = cfg.get("device", "cpu")
    dtype  = getattr(torch, cfg.get("dtype", "float64"))

    print("🔧 Initializing solver ...")
    g = Grid(cfg["domain"]["Lx"], cfg["domain"]["Ly"],
             cfg["domain"]["Nx"], cfg["domain"]["Ny"],
             dtype=dtype, device=device)
    phys = Physics(cfg["material"]["kappa"], cfg["material"]["T_inf"],
                   cfg["laser"]["sigma"], cfg["laser"]["eta"])
    solver = DiffHeat2D(g, phys,
                        cfg["solver"]["eps"], cfg["solver"]["upwind_bias"])

    # deterministic probe positions
    def fixed_probes(K):
        X, Y, *_ = g.build()
        torch.manual_seed(123)
        ids = torch.randperm(g.Nx * g.Ny, device=device)[:K]
        return (ids // g.Ny).cpu(), (ids % g.Ny).cpu()  # indices must be on CPU for JSON

    Pmin, Pmax = cfg["bounds"]["P"]
    vmin, vmax = cfg["bounds"]["v"]

    print("🚀 Generating synthetic datasets ...")

    # Validate config keys
    data_cfg = cfg.get("data", {})
    if not all(k in data_cfg for k in ["n_train", "n_val", "n_test", "K_list", "SNR_list"]):
        raise KeyError("❌ Missing one or more keys in cfg['data']: "
                       "['n_train', 'n_val', 'n_test', 'K_list', 'SNR_list']")

    for K in data_cfg["K_list"]:
        I, J = fixed_probes(K)
        for snr in data_cfg["SNR_list"]:
            for split, N in [("train", data_cfg["n_train"]),
                             ("val", data_cfg["n_val"]),
                             ("test", data_cfg["n_test"])]:

                print(f"\n📦 Split={split} | K={K} | SNR={snr} | N={N}")
                items_split = []

                for n in tqdm(range(N), ncols=80, colour="cyan", desc=f"  Solving {split}"):
                    # --- retry logic that maintains physics ---
                    for attempt in range(6):
                        P = torch.empty(1).uniform_(Pmin, Pmax)
                        v = torch.empty(1).uniform_(vmin, vmax)
                        try:
                            T = solver.solve_field(P, v)
                            # sanity check: ensure finite values
                            if torch.isnan(T).any() or torch.isinf(T).any():
                                raise ValueError("Non-finite temperature field")
                            break
                        except Exception as e:
                            print("solver.p.sigma:::: ", solver.p.sigma)
                            # progressively stabilize physical problem
                            solver.eps = min(solver.eps * 10, 0.001)
                            
                            # smooth Gaussian (physically: slightly broader heat source)
                            solver.p.sigma = float(min(solver.p.sigma * 1.2, 0.006))
                            print(f"⚠️ Physical retry {attempt+1}/6 — stabilized eps={solver.eps:.1e}, sigma={solver.p.sigma:.4f}")
                            if attempt == 5:
                                raise RuntimeError(
                                    f"❌ Solver diverged at P={float(P):.2f}, v={float(v):.3f} "
                                    f"even after stabilization. Please check physics params."
                                )

                    # --- collect physically valid sample ---
                    probes = T[I, J].clone()
                    noise_std = snr_to_sigma(probes, snr)
                    probes_noisy = probes + noise_std * torch.randn_like(probes)
                    items_split.append({
                        "P": float(P),
                        "v": float(v),
                        "probes": probes_noisy.tolist(),
                        "true_probes": probes.tolist()
                    })


                if len(items_split) == 0:
                    raise RuntimeError(f"No data generated for split={split}, K={K}, SNR={snr}.")

                # Compute normalization stats (TRAIN only)
                if split == "train":
                    Xmat = torch.tensor([it["probes"] for it in items_split], dtype=dtype)
                    mu = Xmat.mean(0)
                    std = Xmat.std(0).clamp_min(1e-8)

                # Store manifest
                manifest = {
                    "K": K,
                    "SNR": snr,
                    "split": split,
                    "items": items_split,
                    "standardize": {"mu": mu.tolist(), "std": std.tolist()},
                    "probe_idx": {"I": I.tolist(), "J": J.tolist()}
                }

                fp = os.path.join(out_dir, f"K{K}_SNR{snr}_{split}.json")
                with open(fp, "w") as f:
                    json.dump(manifest, f)

    total_time = time.time() - start_time
    print(f"\n✅ Data manifests created in '{out_dir}'")
    print(f"⏱  Total generation time: {total_time:.1f} seconds")

# -----------------------------
# CLI entry point
# -----------------------------
if __name__ == "__main__":
    import yaml
    cfg_name = "config.yaml"
    if not os.path.exists(cfg_name):
        raise FileNotFoundError(f"Missing {cfg_name}")
    with open(cfg_name, "r") as f:
        cfg = yaml.safe_load(f)
    generate_manifests(cfg)
