#eval_fast.py
import os, yaml, pandas as pd
import matplotlib.pyplot as plt
from baselines import grid_search, train_mlp
from inverse import run_pi

def run_case(K, snr, cfg_path="config_fast.yaml"):
    with open(cfg_path, "r") as f: cfg = yaml.safe_load(f)
    mdir = "data"

    print(f"\n📦 Evaluating (K={K}, SNR={snr}) ...")
    gs = grid_search(mdir, K, snr, cfg["baselines"]["grid_P"], cfg["baselines"]["grid_v"], cfg["bounds"], cfg["solver"])
    print("   ✅ Grid search done.")
    mlp = train_mlp(mdir, K, snr, cfg["baselines"])
    print("   ✅ MLP baseline done.")

    losses, pi = run_pi(mdir, K, snr, cfg, return_curve=True)
    print("   ✅ Physics-informed inversion done.")

    os.makedirs("figs", exist_ok=True)
    plt.figure(); plt.plot(losses); plt.grid(True)
    plt.xlabel("Adam step"); plt.ylabel("Loss"); plt.title(f"PINO loss (K={K}, SNR={snr})")
    fig_path = f"figs/loss_K{K}_SNR{snr}.png"; plt.savefig(fig_path, dpi=150); plt.close()
    print(f"   📈 Saved {fig_path}")

    row = pd.DataFrame([{ "K": K, "SNR": snr,
                          "grid.P": gs["test"]["P"], "grid.v": gs["test"]["v"],
                          "mlp.P":  mlp["test"]["P"], "mlp.v":  mlp["test"]["v"],
                          "pi.P":   pi["test"]["P"],  "pi.v":   pi["test"]["v"] }])
    out_csv = "results_fast.csv"
    mode = "a" if os.path.exists(out_csv) else "w"
    row.to_csv(out_csv, index=False, mode=mode, header=(mode=="w"))
    print(f"   📁 Appended results to {out_csv}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="config_fast.yaml")
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--snr", type=int, required=True)
    args = ap.parse_args()
    run_case(args.K, args.snr, args.cfg)
