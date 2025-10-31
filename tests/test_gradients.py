# tests/test_gradients.py
import torch

def rel_err(a,b):
    return (a-b).abs().max() / (b.abs().max()+1e-12)

def test_grad_P_v_finite_diff(tiny_solver):
    torch.manual_seed(0)
    P = torch.tensor([300.0], dtype=tiny_solver.g.dtype, requires_grad=True)
    v = torch.tensor([0.12], dtype=tiny_solver.g.dtype, requires_grad=True)
    T = tiny_solver.solve_field(P, v)
    # scalar objective: average temperature at 3 interior points
    pts = [(tiny_solver.g.Nx//2, tiny_solver.g.Ny//2),
           (tiny_solver.g.Nx//3, tiny_solver.g.Ny//2),
           (tiny_solver.g.Nx//2, tiny_solver.g.Ny//3)]
    f = sum(T[i,j] for i,j in pts) / len(pts)
    gP, gv = torch.autograd.grad(f, (P, v), create_graph=False)
    # FD
    d = 1e-3
    fP = (tiny_solver.solve_field(P+d, v)[pts[0]] + tiny_solver.solve_field(P+d, v)[pts[1]] + tiny_solver.solve_field(P+d, v)[pts[2]])/3
    fM = (tiny_solver.solve_field(P-d, v)[pts[0]] + tiny_solver.solve_field(P-d, v)[pts[1]] + tiny_solver.solve_field(P-d, v)[pts[2]])/3
    fdP = (fP - fM) / (2*d)
    fP = (tiny_solver.solve_field(P, v+d)[pts[0]] + tiny_solver.solve_field(P, v+d)[pts[1]] + tiny_solver.solve_field(P, v+d)[pts[2]])/3
    fM = (tiny_solver.solve_field(P, v-d)[pts[0]] + tiny_solver.solve_field(P, v-d)[pts[1]] + tiny_solver.solve_field(P, v-d)[pts[2]])/3
    fdv = (fP - fM) / (2*d)
    assert rel_err(gP.detach(), fdP.detach()) < 0.03
    assert rel_err(gv.detach(), fdv.detach()) < 0.03
