# eval.py — enhanced with progress bars, timing, and clear prints
import os, yaml, json, time
from collections import defaultdict
from tqdm import tqdm
from baselines import grid_search, train_mlp
from inverse import run_pi

def main():
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    out = defaultdict(dict)
    results_path = os.path.join("results.csv")

    print("🚀 Starting evaluation across K × SNR combinations ...\n")

    # write CSV header
    with open(results_path, "w") as f:
        f.write("K,SNR,grid.P,grid.v,mlp.P,mlp.v,pi.P,pi.v\n")

    total_start = time.time()

    for K in tqdm(cfg["data"]["K_list"], desc="Probe count K", ncols=80, colour="green"):
        for snr in tqdm(cfg["data"]["SNR_list"], desc=f"  SNR loop for K={K}", ncols=80, colour="cyan", leave=False):
            mdir = "data"
            combo_start = time.time()

            print(f"\n📦 Evaluating (K={K}, SNR={snr}) ...")

            # --- Grid Search Baseline ---
            t0 = time.time()
            gs = grid_search(
                mdir, K, snr,
                cfg["baselines"]["grid_P"],
                cfg["baselines"]["grid_v"],
                cfg["bounds"], cfg["solver"]
            )
            print(f"   ✅ Grid search done in {time.time() - t0:.1f}s")

            # --- MLP Baseline ---
            t0 = time.time()
            mlp = train_mlp(mdir, K, snr, cfg["baselines"])
            print(f"   ✅ MLP baseline done in {time.time() - t0:.1f}s")

            # --- Physics-Informed Inverse ---
            t0 = time.time()
            pi = run_pi(mdir, K, snr, cfg)
            print(f"   ✅ Physics-informed inversion done in {time.time() - t0:.1f}s")

            # store
            out[(K, snr)] = {"grid": gs["test"], "mlp": mlp["test"], "pi": pi["test"]}

            # append to results file
            with open(results_path, "a") as f:
                f.write(f"{K},{snr},{gs['test']['P']:.3f},{gs['test']['v']:.3f},"
                        f"{mlp['test']['P']:.3f},{mlp['test']['v']:.3f},"
                        f"{pi['test']['P']:.3f},{pi['test']['v']:.3f}\n")

            print(f"⏱  Total time for (K={K}, SNR={snr}): {time.time() - combo_start:.1f}s")

    total_time = time.time() - total_start
    print("\n✅ All evaluations finished!")
    print(f"📄 Results saved to {results_path}")
    print(f"⏱  Total runtime: {total_time/60:.1f} minutes\n")

    # pretty table summary
    print("K,SNR,grid.P,grid.v,mlp.P,mlp.v,pi.P,pi.v")
    for (K, snr), res in out.items():
        print(f"{K},{snr},{res['grid']['P']:.3f},{res['grid']['v']:.3f},"
              f"{res['mlp']['P']:.3f},{res['mlp']['v']:.3f},"
              f"{res['pi']['P']:.3f},{res['pi']['v']:.3f}")

if __name__ == "__main__":
    main()
