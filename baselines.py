import json, os
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from data import ProbeDataset

def grid_search(manifest_dir, K, SNR, grid_P, grid_v, bounds, cfg_solver):
    # --- Load train statistics for standardization
    train_path = os.path.join(manifest_dir, f"K{K}_SNR{SNR}_train.json")
    with open(train_path, "r") as f:
        man_train = json.load(f)

    import yaml
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    device = cfg["device"]
    dtype = getattr(torch, cfg["dtype"])

    # Normalization tensors on correct device/dtype
    mu = torch.tensor(man_train["standardize"]["mu"], dtype=dtype, device=device)
    std = torch.tensor(man_train["standardize"]["std"], dtype=dtype, device=device)

    # --- Validation/test datasets
    val_ds = ProbeDataset(os.path.join(manifest_dir, f"K{K}_SNR{SNR}_val.json"))
    test_ds = ProbeDataset(os.path.join(manifest_dir, f"K{K}_SNR{SNR}_test.json"))
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    Pmin, Pmax = bounds["P"]
    vmin, vmax = bounds["v"]
    Pgrid = torch.linspace(Pmin, Pmax, grid_P, dtype=dtype, device=device)
    vgrid = torch.linspace(vmin, vmax, grid_v, dtype=dtype, device=device)

    # --- Build solver
    from solver import Grid, Physics, DiffHeat2D
    g = Grid(cfg["domain"]["Lx"], cfg["domain"]["Ly"], cfg["domain"]["Nx"], cfg["domain"]["Ny"],
             dtype=dtype, device=device)
    phys = Physics(cfg["material"]["kappa"], cfg["material"]["T_inf"],
                   cfg["laser"]["sigma"], cfg["laser"]["eta"])
    solver = DiffHeat2D(g, phys, cfg["solver"]["eps"], cfg["solver"]["upwind_bias"])

    I = torch.tensor(man_train["probe_idx"]["I"], dtype=torch.long, device=device)
    J = torch.tensor(man_train["probe_idx"]["J"], dtype=torch.long, device=device)

    # --- Precompute probe responses for grid anchors
    def probes_for(P, v):
        T = solver.solve_field(torch.tensor([P], dtype=dtype, device=device),
                               torch.tensor([v], dtype=dtype, device=device))
        return (T[I, J] - mu) / (std + 1e-12)

    cache = {(float(P), float(v)): probes_for(float(P), float(v))
             for P in Pgrid for v in vgrid}

    # --- Nearest-neighbor lookup
    def pick(x_std):
        best = None
        best_err = float("inf")
        for (Pgv, vgv), pv in cache.items():
            err = torch.mean((x_std.to(device, dtype=dtype) - pv)**2).item()
            if err < best_err:
                best_err, best = err, (Pgv, vgv)
        return best

    # --- Evaluation helper
    def eval_loader(loader):
        preds, reals = [], []
        for x, y in loader:
            for i in range(x.size(0)):
                P_hat, v_hat = pick(x[i])
                preds.append([P_hat, v_hat])
                reals.append(y[i].tolist())
        E = torch.tensor(preds, dtype=dtype)
        Y = torch.tensor(reals, dtype=dtype)
        rel_err = torch.mean(torch.abs(E - Y) / (torch.abs(Y) + 1e-12), 0)
        return {"P": float(rel_err[0]), "v": float(rel_err[1])}

    return {"val": eval_loader(val_loader), "test": eval_loader(test_loader)}


# -------------------- Baseline MLP -------------------- #

class MLP(nn.Module):
    def __init__(self, d_in, hidden=128, layers=2, d_out=2):
        super().__init__()
        mods = [nn.Linear(d_in, hidden), nn.ReLU()]
        for _ in range(layers - 1):
            mods += [nn.Linear(hidden, hidden), nn.ReLU()]
        mods += [nn.Linear(hidden, d_out)]
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)

def train_mlp(manifest_dir, K, SNR, cfg):
    # cfg here is the *baselines* section; load full config for device safely
    import yaml
    with open("config.yaml", "r") as f:
        full_cfg = yaml.safe_load(f)
    device = full_cfg.get("device", "cpu")

    train_ds = ProbeDataset(os.path.join(manifest_dir, f"K{K}_SNR{SNR}_train.json"))
    val_ds   = ProbeDataset(os.path.join(manifest_dir, f"K{K}_SNR{SNR}_val.json"))
    test_ds  = ProbeDataset(os.path.join(manifest_dir, f"K{K}_SNR{SNR}_test.json"))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=64, shuffle=False)

    model = MLP(d_in=len(train_ds[0][0]),
                hidden=cfg["mlp_hidden"],
                layers=cfg["mlp_layers"],
                d_out=2).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.HuberLoss(delta=1.0)

    best, patience = None, cfg["early_stop_patience"]
    for epoch in range(cfg["max_epochs"]):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device).float(), yb.to(device).double()
            opt.zero_grad()
            pred = model(xb).double()
            loss = crit(pred, yb)
            loss.backward()
            opt.step()

        # validation
        model.eval()
        with torch.no_grad():
            errs = []
            for xb, yb in val_loader:
                xb, yb = xb.to(device).float(), yb.to(device).double()
                pred = model(xb).double()
                re = torch.mean(torch.abs(pred - yb) / (torch.abs(yb) + 1e-12), 0)
                errs.append(re)
            val_err = torch.stack(errs).mean(0).sum().item()

        if best is None or val_err < best[0]:
            best = (val_err, model.state_dict())
            patience = cfg["early_stop_patience"]
        else:
            patience -= 1
            if patience == 0:
                break

    model.load_state_dict(best[1])

    def eval_loader(loader):
        with torch.no_grad():
            preds, reals = [], []
            for xb, yb in loader:
                xb, yb = xb.to(device).float(), yb.to(device).double()
                pred = model(xb).double()
                preds.append(pred.cpu())
                reals.append(yb.cpu())
            E = torch.cat(preds)
            Y = torch.cat(reals)
            rel = torch.mean(torch.abs(E - Y) / (torch.abs(Y) + 1e-12), 0)
            return {"P": float(rel[0]), "v": float(rel[1])}

    return {"val": eval_loader(val_loader), "test": eval_loader(test_loader)}
