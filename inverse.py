# inverse.py
import os, yaml, json
import torch
from solver import Grid, Physics, DiffHeat2D
from data import ProbeDataset
import matplotlib.pyplot as plt
import numpy as np
import os

# -------------------------- robust casting helpers -------------------------- #
def _canon_dtype(x):
    # Accept torch.dtype or a string like "float64" / "double" / "float32" / "float"
    if isinstance(x, torch.dtype):
        return x
    if isinstance(x, str):
        s = x.strip().lower()
        aliases = {
            "float64": "float64", "double": "float64", "fp64": "float64",
            "float32": "float32", "float": "float32", "fp32": "float32",
        }
        key = aliases.get(s, s)
        if hasattr(torch, key):
            return getattr(torch, key)
    # Fallback
    return torch.float64

def _canon_device(x):
    # Accept "cuda", "cuda:0", "cpu" or torch.device; fallback to cpu
    if isinstance(x, torch.device):
        return x
    if isinstance(x, str):
        return torch.device(x)
    return torch.device("cpu")

def _as_float(x):
    if isinstance(x, (int, float)):
        return float(x)
    try:
        return float(str(x))
    except Exception:
        return float("nan")

def _as_int(x):
    if isinstance(x, (int, float)):
        return int(x)
    try:
        return int(str(x))
    except Exception:
        return 0

def _list_of_float(xs):
    return [ _as_float(v) for v in xs ]

# -------------------------- utils -------------------------- #
def param_bounds(cfg):
    Pmin, Pmax = cfg["bounds"]["P"]
    vmin, vmax = cfg["bounds"]["v"]
    return Pmin, Pmax, vmin, vmax

def paramize(theta_P, theta_v, Pmin, Pmax, vmin, vmax):
    # bounds-safe parameterization (differentiable)
    P = torch.nn.functional.softplus(theta_P) + Pmin
    v = vmin + torch.sigmoid(theta_v) * (vmax - vmin)
    return P, v

def fisher_probe_step(solver, probes_IJ, P, v, step=0.1):
    # Single-step toy Fisher placement; robust and device-safe
    I, J = probes_IJ
    T0 = solver.solve_field(P, v)
    base = T0[I, J]
    d = torch.as_tensor(1e-3, dtype=P.dtype, device=P.device)
    Tp = solver.solve_field(P + d, v); Jp = ((Tp[I, J] - base)/d).unsqueeze(1)
    Tv = solver.solve_field(P, v + d); Jv = ((Tv[I, J] - base)/d).unsqueeze(1)
    Jmat = torch.cat([Jp, Jv], dim=1)
    scores = (Jmat**2).sum(1)
    weak = torch.argmin(scores); strong = torch.argmax(scores)
    Iw, Jw = I[weak].item(),  J[weak].item()
    Is, Js = I[strong].item(), J[strong].item()
    I[weak] = int(round((1-step)*Iw + step*Is))
    J[weak] = int(round((1-step)*Jw + step*Js))
    return I, J

# -------------------------- main --------------------------- #
def run_pi(manifest_dir, K, SNR, cfg, return_curve=False):
    """
    Physics-informed inverse for (P, v).
    - Robust to string dtypes/devices/numbers in YAML.
    - Keeps original naming (cont_v, n_restarts, etc.).
    - Prints progress. Returns (loss_curve, results) if return_curve=True.
    """
    # ---- Load data manifests
    val_ds  = ProbeDataset(os.path.join(manifest_dir, f"K{K}_SNR{SNR}_val.json"))
    test_ds = ProbeDataset(os.path.join(manifest_dir, f"K{K}_SNR{SNR}_test.json"))
    with open(os.path.join(manifest_dir, f"K{K}_SNR{SNR}_train.json"), "r") as f:
        man_train = json.load(f)

    # ---- Global config (use passed cfg dict; fallback to file if None)
    full_cfg = cfg
    if full_cfg is None:
        with open("config.yaml","r") as f:
            full_cfg = yaml.safe_load(f)

    device = _canon_device(full_cfg.get("device", "cpu"))
    dtype  = _canon_dtype(full_cfg.get("dtype", "float64"))

    # ---- Probes + normalization (on device)
    I   = torch.tensor(man_train["probe_idx"]["I"], device=device, dtype=torch.long)
    J   = torch.tensor(man_train["probe_idx"]["J"], device=device, dtype=torch.long)
    mu  = torch.tensor(man_train["standardize"]["mu"], dtype=dtype, device=device)
    std = torch.tensor(man_train["standardize"]["std"], dtype=dtype, device=device)
    mu_mean  = mu.mean()
    std_mean = std.mean().clamp_min(torch.as_tensor(1e-12, dtype=dtype, device=device))

    # ---- Solver
    g = Grid(full_cfg["domain"]["Lx"], full_cfg["domain"]["Ly"],
             full_cfg["domain"]["Nx"], full_cfg["domain"]["Ny"],
             dtype=dtype, device=device)
    phys = Physics(full_cfg["material"]["kappa"], full_cfg["material"]["T_inf"],
                   full_cfg["laser"]["sigma"], full_cfg["laser"]["eta"])
    solver = DiffHeat2D(g, phys, full_cfg["solver"]["eps"], full_cfg["solver"]["upwind_bias"])

    # ---- Bounds (normalize to floats to avoid string math)
    Pmin, Pmax, vmin, vmax = param_bounds(full_cfg)
    Pmin = _as_float(Pmin); Pmax = _as_float(Pmax)
    vmin = _as_float(vmin); vmax = _as_float(vmax)

    # ---- One representative validation example (length K)
    x_std, y_true = val_ds[0]
    x_std = x_std.to(device=device, dtype=dtype)  # shape (K,)

    # ---- Optional Fisher probe improvement (single step)
    if full_cfg["pi"].get("fisher_probe_opt", False):
        I[:], J[:] = fisher_probe_step(
            solver, (I.clone(), J.clone()),
            torch.tensor([0.5*(Pmin+Pmax)], dtype=dtype, device=device),
            torch.tensor([0.5*(vmin+vmax)], dtype=dtype, device=device),
            step=full_cfg["pi"].get("fisher_step", 0.2)
        )

    # ---- Hyperparams (normalize all potential string numbers)
    cont_v         = _list_of_float(full_cfg["pi"]["cont_v"])
    n_restarts     = _as_int(full_cfg["pi"]["n_restarts"])
    adam_lr        = _as_float(full_cfg["pi"]["adam_lr"])
    adam_steps     = _as_int(full_cfg["pi"]["adam_steps"])
    rar_every      = _as_int(full_cfg["pi"]["rar_every"])
    rar_add        = _as_int(full_cfg["pi"]["rar_add"])
    rar_cap        = _as_int(full_cfg["pi"]["rar_cap"])
    param_reg_val  = _as_float(full_cfg["pi"]["param_reg"])
    param_reg      = torch.tensor(param_reg_val, dtype=dtype, device=device)
    lbfgs_max_iter = _as_int(full_cfg["pi"]["lbfgs_max_iter"])

    # ---- Continuation + multi-start
    best_overall = None
    all_losses = []

    for v_curr in cont_v:
        print(f"🔁 v_curr={v_curr:.3f}")
        for r in range(n_restarts):
            print(f"   restart={r+1}")

            theta_P = torch.nn.Parameter(torch.randn(1, dtype=dtype, device=device)*0.1)
            theta_v = torch.nn.Parameter(torch.randn(1, dtype=dtype, device=device)*0.1)
            opt = torch.optim.Adam([theta_P, theta_v], lr=adam_lr)

            # RAR seeds at the K probes; will grow as needed
            coll_I, coll_J = I.clone(), J.clone()

            for t in range(adam_steps):
                # Forward pass
                P, v = paramize(theta_P, theta_v, Pmin, Pmax, vmin, vmax)
                T = solver.solve_field(P, v)

                # Probe loss (use original K probes only)
                probes_pred = (T[I, J] - mu_mean) / std_mean  # shape (K,)
                probe_loss = torch.mean((probes_pred - x_std)**2)

                # PDE residual penalty (RAR points)
                rfield  = solver.pde_residual(T, P, v)
                rar_pen = torch.mean(rfield[coll_I, coll_J]**2)

                # Regularization (use tensor copy of v_curr on same device/dtype)
                v_curr_t = torch.as_tensor(v_curr, dtype=dtype, device=device)
                reg = param_reg * ((P - 0.5*(Pmin+Pmax))**2 + (v - v_curr_t)**2)

                loss = probe_loss + reg + 1e-6 * rar_pen
                all_losses.append(float(loss.item()))

                if (t + 1) % 25 == 0:
                    print(f"      step {t+1:4d}: loss={loss.item():.3e}, P={P.item():.2f}, v={v.item():.3f}")

                # Backprop
                opt.zero_grad()
                loss.backward()
                opt.step()

                # RAR: add new high-residual points (guard sizes)
                if ((t + 1) % rar_every == 0) and (len(coll_I) < rar_cap):
                    with torch.no_grad():
                        r_flat = rfield.abs().reshape(-1)
                        k_room = max(0, rar_cap - len(coll_I))
                        k_add_real = min(rar_add, k_room, r_flat.numel())
                        if k_add_real > 0:
                            flat_idx = torch.topk(r_flat, k=k_add_real).indices
                            new_I = (flat_idx // g.Ny).to(dtype=torch.long)
                            new_J = (flat_idx %  g.Ny).to(dtype=torch.long)
                            coll_I = torch.cat([coll_I, new_I])
                            coll_J = torch.cat([coll_J, new_J])

            # ---- L-BFGS polish
            def closure():
                opt_lbfgs.zero_grad()
                P_c, v_c = paramize(theta_P, theta_v, Pmin, Pmax, vmin, vmax)
                T_c = solver.solve_field(P_c, v_c)
                probes_pred_c = (T_c[I, J] - mu_mean) / std_mean
                probe_loss_c  = torch.mean((probes_pred_c - x_std)**2)
                r_c           = solver.pde_residual(T_c, P_c, v_c)
                rar_pen_c     = torch.mean(r_c[coll_I, coll_J]**2)
                v_curr_t_c    = torch.as_tensor(v_curr, dtype=dtype, device=device)
                reg_c         = param_reg * ((P_c - 0.5*(Pmin+Pmax))**2 + (v_c - v_curr_t_c)**2)
                loss_c        = probe_loss_c + reg_c + 1e-6 * rar_pen_c
                loss_c.backward()
                return loss_c

            opt_lbfgs = torch.optim.LBFGS([theta_P, theta_v], max_iter=lbfgs_max_iter)
            opt_lbfgs.step(closure)

            # Candidate quality (on the same val sample)
            with torch.no_grad():
                P_est, v_est = paramize(theta_P, theta_v, Pmin, Pmax, vmin, vmax)
                T = solver.solve_field(P_est, v_est)
                probes_pred = (T[I, J] - mu_mean) / std_mean
                fit = torch.mean((probes_pred - x_std)**2).item()
                cand = (fit, float(P_est), float(v_est))
                if (best_overall is None) or (cand[0] < best_overall[0]):
                    best_overall = cand

    # Fallback (paranoid guard)
    if best_overall is None:
        best_overall = (float("inf"), float(0.5*(Pmin+Pmax)), float(0.5*(vmin+vmax)))

    P_hat, v_hat = best_overall[1], best_overall[2]

    # ---- Metrics on test set
    def eval_ds(ds):
        rels = []
        for i in range(len(ds)):
            _, y_true_i = ds[i]
            y_true_i = y_true_i.double()
            y_pred = torch.tensor([P_hat, v_hat], dtype=torch.float64)  # host ok
            rel = torch.abs(y_pred - y_true_i) / (torch.abs(y_true_i) + 1e-12)
            rels.append(rel)
        R = torch.stack(rels).mean(0)
        return {"P": float(R[0]), "v": float(R[1])}

    res = {
        "val":  eval_ds(val_ds),
        "test": eval_ds(test_ds),
        "est":  {"P": P_hat, "v": v_hat}
    }
    
    os.makedirs("figs", exist_ok=True)

    # 1. Plot loss curve
    if len(all_losses) > 2:
        plt.figure()
        plt.plot(all_losses, color='dodgerblue')
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.title(f"PINO Training Loss (K={K}, SNR={SNR})")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"figs/loss_curve_K{K}_SNR{SNR}.png", dpi=150)
        plt.close()

    # 2. Compare fields: true vs predicted
    # Recompute using estimated parameters
    with torch.no_grad():
        P_est, v_est = torch.tensor(P_hat), torch.tensor(v_hat)
        g_vis = Grid(full_cfg["domain"]["Lx"], full_cfg["domain"]["Ly"],
                     full_cfg["domain"]["Nx"], full_cfg["domain"]["Ny"],
                     dtype=dtype, device=device)
        phys_vis = Physics(full_cfg["material"]["kappa"], full_cfg["material"]["T_inf"],
                           full_cfg["laser"]["sigma"], full_cfg["laser"]["eta"])
        solver_vis = DiffHeat2D(g_vis, phys_vis,
                                full_cfg["solver"]["eps"], full_cfg["solver"]["upwind_bias"])

        # predicted and reference
        T_pred = solver_vis.solve_field(P_est, v_est).cpu()
        T_true = solver_vis.solve_field(
            torch.tensor([float(y_true[0])], dtype=dtype),
            torch.tensor([float(y_true[1])], dtype=dtype)
        ).cpu()

        diff = (T_pred - T_true)

        # Plot 2D fields
        def plot_field(ax, data, title, cmap='inferno'):
            im = ax.imshow(data.T, origin='lower', cmap=cmap)
            ax.set_title(title)
            plt.colorbar(im, ax=ax, fraction=0.046)

        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        plot_field(axs[0], T_true, "Ground Truth T")
        plot_field(axs[1], T_pred, "Predicted T")
        plot_field(axs[2], diff, "Difference (Pred - True)", cmap='coolwarm')
        plt.tight_layout()
        plt.savefig(f"figs/T_fields_K{K}_SNR{SNR}.png", dpi=150)
        plt.close()

        # 3. 3D optional
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        X = np.linspace(0, full_cfg["domain"]["Lx"], full_cfg["domain"]["Nx"])
        Y = np.linspace(0, full_cfg["domain"]["Ly"], full_cfg["domain"]["Ny"])
        X, Y = np.meshgrid(X, Y, indexing='ij')

        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection='3d')
        surf = ax.plot_surface(X, Y, T_pred.numpy(), cmap='inferno')
        ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('T')
        ax.set_title(f"Predicted Temperature Field (K={K}, SNR={SNR})")
        plt.tight_layout()
        plt.savefig(f"figs/T_pred_3D_K{K}_SNR{SNR}.png", dpi=150)
        plt.close()
    return (all_losses, res) if return_curve else res


