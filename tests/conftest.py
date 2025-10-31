# tests/conftest.py
import yaml, torch, pytest
from solver import Grid, Physics, DiffHeat2D

@pytest.fixture(scope="session")
def tiny_solver():
    with open("config.yaml","r") as f: cfg = yaml.safe_load(f)
    cfg["domain"]["Nx"] = 16; cfg["domain"]["Ny"] = 16
    g = Grid(cfg["domain"]["Lx"], cfg["domain"]["Ly"], cfg["domain"]["Nx"], cfg["domain"]["Ny"],
             dtype=getattr(torch, cfg["dtype"]), device=cfg["device"])
    p = Physics(cfg["material"]["kappa"], cfg["material"]["T_inf"], cfg["laser"]["sigma"], cfg["laser"]["eta"])
    return DiffHeat2D(g, p, cfg["solver"]["eps"], cfg["solver"]["upwind_bias"])
