"""
Benchmark III: backward-facing step   (Task 7D).
Run:  python run_backstep.py      (about 2-3 minutes)

Domain (0, L) x (0, H) minus the step (0, Ls) x (0, Hs), with L = 6, H = 1,
Ls = 1, Hs = 0.5. Parabolic inflow above the step with Umax = 1, fluid at rest
initially, outlet at x = L with p = 0 and du/dx = dv/dx = 0 (predictor only).

Reynolds number: Re = Uref Lref / nu with Uref = Umax = 1 and Lref = Hs = 0.5
(the step height), so nu = 0.01, 0.005, 0.0025 give Re = 50, 100, 200.
"""
import os
import numpy as np
from solver import simulate
from plotting import (fluxes, reattachment_length, streamfunction,
                      plot_streamlines, plot_speed, plot_divergence)

H, Ls, Hs, Umax = 1.0, 1.0, 0.5, 1.0
tol = 1e-6
os.makedirs("../figures", exist_ok=True)


def backstep(N, nu, L=6.0):
    """N cells per unit length (Ls N and Hs N must be integers)."""
    return simulate('backstep', L, H, round(L * N), round(H * N), Umax, nu,
                    T=400, tol=tol, Ls=Ls, Hs=Hs, print_every=10**9)


def report(res, label):
    Q_in, Q_out, E_mass = fluxes(res)
    print(f"  {label:<22} t = {res['t']:6.1f}   L_r = {reattachment_length(res):.3f}   "
          f"Q_in = {Q_in:.6f}   Q_out = {Q_out:.6f}   E_mass = {E_mass:.1e}   "
          f"max|div| = {res['hist']['div_new'][-1]:.1e}")


# 1. Different Reynolds numbers, N = 32 (192 x 32 cells) ------------------------
print("Reynolds numbers, grid 192 x 32")
runs = {}
for Re in [50, 100, 200]:
    nu = Umax * Hs / Re
    res = backstep(32, nu)
    runs[Re] = res
    report(res, f"Re = {Re}")

    psi = streamfunction(res)
    bubble = psi.min() * np.array([0.1, 0.3, 0.6, 0.9])     # extra levels inside the bubble
    plot_streamlines(res, f"Backward-facing step, Re = {Re}: streamlines",
                     f"../figures/backstep_streamlines_Re{Re}.png", extra_levels=bubble)
    plot_speed(res, f"Backward-facing step, Re = {Re}: speed",
               f"../figures/backstep_speed_Re{Re}.png", arrows=10)
plot_divergence(runs[100], "Backward-facing step, Re = 100: divergence",
                "../figures/backstep_divergence.png")

# 2. Grid influence on the reattachment length, Re = 100 -----------------------
print("\nGrid influence, Re = 100")
grid_runs = {16: backstep(16, 0.005), 32: runs[100], 64: backstep(64, 0.005)}
for N, res in grid_runs.items():
    report(res, f"{6 * N} x {N}")
Lr = [reattachment_length(grid_runs[N]) for N in (16, 32, 64)]
print(f"  change 16->32: {Lr[1] - Lr[0]:.3f},  32->64: {Lr[2] - Lr[1]:.3f}")

# 3. Outlet location, Re = 100, N = 32 -------------------------------------------
print("\nOutlet location, Re = 100, 32 cells per unit length")
long = backstep(32, 0.005, L=10.0)
for L in [3.0, 4.0, 6.0, 10.0]:
    res = runs[100] if L == 6.0 else long if L == 10.0 else backstep(32, 0.005, L)
    i = round(2.5 * 32)                                      # compare the profiles at x = 2.5
    diff = abs(res["u"][i] - long["u"][i]).max()
    report(res, f"L = {L:g}")
    print(f"  {'':<22} max |u - u(L=10)| at x = 2.5: {diff:.1e}   "
          f"min u at outlet: {res['u'][-1].min():.1e}  (< 0 means backflow into the domain)")
