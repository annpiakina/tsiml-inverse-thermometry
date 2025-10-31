# solver.py
import math
from dataclasses import dataclass
import torch

Tensor = torch.Tensor

@dataclass
class Grid:
    Lx: float
    Ly: float
    Nx: int
    Ny: int
    device: str = "cpu"
    dtype: torch.dtype = torch.float64

    def build(self):
        x = torch.linspace(0, self.Lx, self.Nx, device=self.device, dtype=self.dtype)
        y = torch.linspace(0, self.Ly, self.Ny, device=self.device, dtype=self.dtype)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        dx = x[1] - x[0]
        dy = y[1] - y[0]
        return X, Y, dx, dy

@dataclass
class Physics:
    kappa: float
    T_inf: float
    sigma: float
    eta: float

class DiffHeat2D:
    """
    Differentiable steady advection-diffusion solver:
    -k ∇²T + v ∂_x T = q(P), Dirichlet T=T_inf on ∂Ω
    Uses 5-point Laplacian + 1st-order upwind for ∂_x.
    Least squares: (A^T A + eps I) T = A^T b
    """
    def __init__(self, grid: Grid, phys: Physics, eps: float = 1e-8, upwind_bias: float = 1.0):
        self.g = grid
        self.p = phys
        self.eps = eps
        self.upwind_bias = upwind_bias
        self.X, self.Y, self.dx, self.dy = self.g.build()
        self.N = self.g.Nx * self.g.Ny
        self._I = torch.eye(self.N, dtype=self.g.dtype, device=self.g.device)
        # Precompute boundary mask and indices
        i_edge = (torch.arange(self.g.Nx, device=self.g.device) == 0) | \
                 (torch.arange(self.g.Nx, device=self.g.device) == self.g.Nx - 1)
        j_edge = (torch.arange(self.g.Ny, device=self.g.device) == 0) | \
                 (torch.arange(self.g.Ny, device=self.g.device) == self.g.Ny - 1)
        I, J = torch.meshgrid(torch.arange(self.g.Nx, device=self.g.device),
                              torch.arange(self.g.Ny, device=self.g.device), indexing='ij')
        self.boundary = (i_edge[I] | j_edge[J]).reshape(-1)

    def _flat(self, M: Tensor) -> Tensor:
        return M.reshape(-1, 1)

    def _assemble_reduced(self, v: torch.Tensor):
        """
        Build reduced linear system for interior nodes only.
        Dirichlet boundary nodes are fixed to T_inf and eliminated.
        Returns:
        Aii : (Ni x Ni) interior system matrix
        bi  : (Ni x 1)   interior RHS
        map_int : 1D LongTensor of global indices for interior nodes
        """
        k = self.p.kappa
        dx, dy = self.dx, self.dy
        Nx, Ny = self.g.Nx, self.g.Ny
        N = Nx * Ny

        # interior mask and index map
        interior_mask = (~self.boundary)
        map_int = torch.nonzero(interior_mask, as_tuple=False).squeeze(1)
        Ni = map_int.numel()

        Aii = torch.zeros((Ni, Ni), dtype=self.g.dtype, device=self.g.device)
        bi  = torch.zeros((Ni, 1), dtype=self.g.dtype, device=self.g.device)

        # helpers
        def idx(i, j): return i * Ny + j
        ax = k / dx**2
        ay = k / dy**2

        vx = v.squeeze()
        if vx >= 0:
            cx = vx / dx
            upwind_sign = +1  # uses T(i,j) - T(i-1,j)
        else:
            cx = -vx / dx
            upwind_sign = -1  # uses T(i+1,j) - T(i,j)

        # precompute RHS from source (absolute temperature equation)
        # (we’ll overwrite boundary entries later anyway)
        # q(P) will be added in solve_field via self._rhs
        # Here we only build the operator structure.

        # Build rows for each interior node
        # For each interior node r, assemble stencil; if neighbor is boundary,
        # move its contribution to RHS as coeff * T_inf; if interior, put into Aii.
        for local_row, r in enumerate(map_int.tolist()):
            i = r // Ny
            j = r %  Ny

            # Start with diffusion core
            diag = 2*ax + 2*ay
            row_cols = []
            row_vals = []

            # left/right neighbors (diffusion)
            if i > 0:
                c = -ax
                nb = idx(i-1, j)
                if interior_mask[nb]:
                    row_cols.append(nb); row_vals.append(c)
                else:
                    bi[local_row] -= c * self.p.T_inf
            if i < Nx-1:
                c = -ax
                nb = idx(i+1, j)
                if interior_mask[nb]:
                    row_cols.append(nb); row_vals.append(c)
                else:
                    bi[local_row] -= c * self.p.T_inf

            # down/up neighbors (diffusion)
            if j > 0:
                c = -ay
                nb = idx(i, j-1)
                if interior_mask[nb]:
                    row_cols.append(nb); row_vals.append(c)
                else:
                    bi[local_row] -= c * self.p.T_inf
            if j < Ny-1:
                c = -ay
                nb = idx(i, j+1)
                if interior_mask[nb]:
                    row_cols.append(nb); row_vals.append(c)
                else:
                    bi[local_row] -= c * self.p.T_inf

            # advection (first-order upwind)
            if upwind_sign > 0:
                # term: + cx*T(i,j) - cx*T(i-1,j)
                diag = diag + cx
                if i > 0:
                    c = -cx
                    nb = idx(i-1, j)
                    if interior_mask[nb]:
                        row_cols.append(nb); row_vals.append(c)
                    else:
                        bi[local_row] -= c * self.p.T_inf
            else:
                # vx < 0: term: + cx*T(i+1,j) - cx*T(i,j)
                diag = diag + cx
                if i < Nx-1:
                    c = -cx
                    nb = idx(i+1, j)
                    if interior_mask[nb]:
                        row_cols.append(nb); row_vals.append(c)
                    else:
                        bi[local_row] -= c * self.p.T_inf

            # write diagonal
            # map global col indices to local using map_int positions
            Aii[local_row, local_row] = diag
            if row_cols:
                # convert global cols -> local cols
                # Build a dictionary from global->local once for speed if needed; here simple and clear:
                for gc, val in zip(row_cols, row_vals):
                    local_col = (map_int == gc).nonzero(as_tuple=False).squeeze(1)
                    # local_col is length-1 tensor
                    Aii[local_row, local_col] += val

        return Aii, bi, map_int

    def _rhs(self, P: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        Return flat source vector q(P) only (no boundary values mixed in).
        Dirichlet boundary is handled in _assemble_reduced via elimination.
        """
        P = P.squeeze()
        x0, y0 = 0.0, self.g.Ly * 0.5  # source centered at inflow mid-height
        r2 = (self.X - x0) ** 2 + (self.Y - y0) ** 2
        sigma2 = self.p.sigma ** 2
        # normalized 2-D Gaussian so that ∫∫ q dx dy = eta * P
        norm = self.p.eta * P / (2.0 * math.pi * sigma2)
        q = norm * torch.exp(-0.5 * r2 / sigma2)
        return self._flat(q)  # (N x 1)



    def solve_field(self, P: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        Differentiable solve on INTERIOR unknowns with exact Dirichlet boundaries.
        Returns absolute temperature field T (Nx, Ny) with T|∂Ω = T_inf.
        """
        # Build reduced operator and RHS from boundary elimination
        Aii, bi, map_int = self._assemble_reduced(v)

        # Add source term only for interior rows
        q_full = self._rhs(P, v)           # (N x 1), pure q
        q_int  = q_full[map_int]           # (Ni x 1)
        bi     = bi + q_int

        # Solve normal equations on SPD system: (A^T A + eps I) ti = A^T bi
        Ni  = Aii.shape[0]
        eye = torch.eye(Ni, dtype=self.g.dtype, device=self.g.device)
  
        self.eps = float(self.eps)
        M   = Aii.T @ Aii + self.eps * eye
        rhs = Aii.T @ bi
        ti  = torch.linalg.solve(M, rhs)   # (Ni x 1), stable SPD solve

        # Reconstruct full field: interior from ti, boundary = T_inf
        T_flat = torch.full((self.N, 1), self.p.T_inf, dtype=self.g.dtype, device=self.g.device)
        T_flat[map_int] = ti
        T = T_flat.reshape(self.g.Nx, self.g.Ny)
        return T


    # PDE residual for RAR
    def pde_residual(self, T: Tensor, P: Tensor, v: Tensor) -> Tensor:
        """
        Compute r = -k(∂xx T + ∂yy T) + v ∂x^upwind T - q(P)
        using Dirichlet-consistent ghost cells (constant T_inf) instead of periodic wrap.
        Residual is set to 0 on the boundary (where PDE isn't enforced).
        """
        k   = self.p.kappa
        dx, dy = self.dx, self.dy
        vx  = v.squeeze()

        # Pad with Dirichlet T_inf as ghost cells: size => (Nx+2, Ny+2)
        Tpad = torch.nn.functional.pad(
            T, pad=(1, 1, 1, 1), mode='constant', value=float(self.p.T_inf)
        )

        # Central diffusion (interior slice)
        T_c  = Tpad[1:-1, 1:-1]
        T_xp = Tpad[2:  , 1:-1]  # i+1
        T_xm = Tpad[0:-2, 1:-1]  # i-1
        T_yp = Tpad[1:-1, 2:  ]  # j+1
        T_ym = Tpad[1:-1, 0:-2]  # j-1

        d2x = (T_xp - 2.0*T_c + T_xm) / dx**2
        d2y = (T_yp - 2.0*T_c + T_ym) / dy**2

        # Upwind first derivative in x
        if vx >= 0:
            dxu = (T_c - T_xm) / dx        # use left neighbor (upwind)
        else:
            dxu = (T_xp - T_c) / dx        # use right neighbor (upwind)

        # Source term on the same grid (no pad)
        P = P.squeeze()
        x0, y0 = 0.0, self.g.Ly * 0.5
        r2 = (self.X - x0) ** 2 + (self.Y - y0) ** 2
        sigma2 = self.p.sigma ** 2
        norm = self.p.eta * P / (2.0 * math.pi * sigma2)
        q = norm * torch.exp(-0.5 * r2 / sigma2)   # (Nx x Ny)

        r = -k * (d2x + d2y) + vx * dxu - q

        # Zero residual on boundary (PDE enforced only on interior)
        r[0,:]  = 0.0
        r[-1,:] = 0.0
        r[:,0]  = 0.0
        r[:,-1] = 0.0
        return r
