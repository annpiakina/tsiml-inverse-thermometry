# tests/test_solver_props.py
import torch

def test_linearity_in_P(tiny_solver):
    P1, v = torch.tensor([200.0], dtype=tiny_solver.g.dtype), torch.tensor([0.1], dtype=tiny_solver.g.dtype)
    P2 = P1*1.7
    T1 = tiny_solver.solve_field(P1, v)
    T2 = tiny_solver.solve_field(P2, v)
    ratio = (T2 - tiny_solver.p.T_inf).abs().mean() / (T1 - tiny_solver.p.T_inf).abs().mean()
    assert torch.allclose(ratio, torch.tensor(1.7, dtype=ratio.dtype), rtol=0.03, atol=1e-6)

def test_dirichlet_enforced(tiny_solver):
    P, v = torch.tensor([200.0], dtype=tiny_solver.g.dtype), torch.tensor([0.1], dtype=tiny_solver.g.dtype)
    T = tiny_solver.solve_field(P, v)
    assert torch.isfinite(T).all()
    assert torch.allclose(T[0,:], torch.tensor(tiny_solver.p.T_inf, dtype=T.dtype))
    assert torch.allclose(T[-1,:], torch.tensor(tiny_solver.p.T_inf, dtype=T.dtype))
    assert torch.allclose(T[:,0], torch.tensor(tiny_solver.p.T_inf, dtype=T.dtype))
    assert torch.allclose(T[:,-1], torch.tensor(tiny_solver.p.T_inf, dtype=T.dtype))
