# `report.md` (outline)
```markdown
# Physics-Informed Inverse Thermometry for Laser AM

## 1. Problem & Physics
Steady 2-D advection–diffusion in a moving frame:
\[
- \kappa \nabla^2 T + v\,\partial_x T = q(P), \quad T|_{\partial\Omega}=T_\infty
\]
Gaussian source with width \(\sigma\) centered on the scan line.

## 2. Numerical Method
5-point Laplacian, 1st-order upwind ∂x. Dirichlet by row replacement. Least-squares solve:
\[
(A^\top A + \epsilon I)\,T = A^\top b
\]
Autograd through the solve.

## 3. Data
K∈{4,8,16} fixed probes; SNR∈{15,20,30} dB; split counts; seeds; standardization.

## 4. Baselines
25×25 grid search; MLP (2×128 ReLU) on standardized probes.

## 5. PI Inverse Strategy
Parameterization with bounds; probe-MSE + small parameter Tikhonov; v-continuation; 5× Adam restarts, L-BFGS polish; RAR every 50 steps (cap 4096); single Fisher probe step.

## 6. Validation
-Gradient checks vs finite differences (<3%).
-Linearity in P.
-Conditioning sanity.

## 7. Results
Tables: median relative error in P, v across (K,SNR); field RMSE and walltime. Figures:
1. Temperature field vs ground truth.
2. PDE residual heatmap and RAR points.
3. Error vs K, Error vs SNR.
4. PI vs MLP vs Grid bars.

## 8. Limitations & Notes
Steady 2-D approximation; dense A (memory at 128²); upwind first order; Dirichlet boundary; simple Fisher step.

## 9. Reproducibility
Config, seeds, manifests, unit tests, scripts.
