"""
Benchmark I: lid-driven cavity, U = 1, Re = 250 (nu = 0.004)   (Task 7B).
Run:  python run_cavity.py      (a few minutes)

For each grid: run to steady state, save a streamline figure, a speed + arrows
figure and the divergence history, and print the vortex centres. Then compare
the centreline profiles u(0.5, y) and v(x, 0.5) between grids, and between two
time-step sizes.

Steady state: we stop when E_steady = L/(dt U^2) max|u^{n+1} - u^n| < 1e-5.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from solver import simulate
from plotting import streamfunction, plot_streamlines, plot_speed, plot_divergence

U, nu = 1.0, 0.004
grids = [32, 64, 128]
os.makedirs("../figures", exist_ok=True)


def cavity(N, C=0.5):
    return simulate('cavity', 1.0, 1.0, N, N, U, nu, T=200, C=C, tol=1e-5, print_every=5000)


def centrelines(res):
    """u(0.5, y) and v(x, 0.5), with the wall values added at both ends."""
    u, v, h = res["u"], res["v"], res["h1"]
    N = u.shape[1]
    s = np.concatenate([[0], (np.arange(N) + 0.5) * h, [1]])
    u_line = np.concatenate([[0], u[N // 2, :], [U]])     # x = 0.5 is a u-face
    v_line = np.concatenate([[0], v[:, N // 2], [0]])     # y = 0.5 is a v-face
    return s, u_line, v_line


def vortex(psi, h, region):
    """Centre (x, y) and psi value of the extremum of psi in a region of the cavity."""
    X, Y = np.meshgrid(np.arange(psi.shape[0]) * h, np.arange(psi.shape[1]) * h, indexing="ij")
    if region == "main":
        k = np.argmin(psi)                                   # clockwise -> psi < 0
    else:
        inside = (Y < 0.5) & ((X < 0.5) if region == "bottom left" else (X > 0.5))
        k = np.argmax(np.where(inside, psi, -np.inf))        # counter-clockwise -> psi > 0
    return X.flat[k], Y.flat[k], psi.flat[k]


results = {}
for N in grids:
    print(f"\nGrid {N} x {N}")
    res = cavity(N)
    results[N] = res
    print(f"  max|div u| = {res['hist']['div_new'][-1]:.2e},"
          f"  max Poisson residual = {res['hist']['residual'].max():.2e}")
    psi = streamfunction(res)
    for region in ["main", "bottom left", "bottom right"]:
        x, y, val = vortex(psi, res["h1"], region)
        if region == "main" or val > 0:
            print(f"  {region:<12} vortex centre ({x:.3f}, {y:.3f}),  psi = {val:.2e}")

    small = [1e-6, 1e-5, 1e-4, 5e-4]                         # to show the corner vortices
    plot_streamlines(res, f"Lid-driven cavity, Re = 250, {N}x{N}: streamlines",
                     f"../figures/cavity_streamlines_{N}.png", extra_levels=small)
    plot_speed(res, f"Lid-driven cavity, Re = 250, {N}x{N}: speed",
               f"../figures/cavity_speed_{N}.png")
    plot_divergence(res, f"Lid-driven cavity, {N}x{N}: divergence",
                    f"../figures/cavity_divergence_{N}.png")

# Centreline profiles on all grids -------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
for N in grids:
    s, u_line, v_line = centrelines(results[N])
    ax1.plot(u_line, s, label=f"{N}x{N}")
    ax2.plot(s, v_line, label=f"{N}x{N}")
ax1.set_xlabel("u(0.5, y)"); ax1.set_ylabel("y"); ax1.legend(); ax1.grid(alpha=0.3)
ax2.set_xlabel("x"); ax2.set_ylabel("v(x, 0.5)"); ax2.legend(); ax2.grid(alpha=0.3)
fig.suptitle("Lid-driven cavity, Re = 250: centreline velocities")
fig.savefig("../figures/cavity_centrelines.png", dpi=150, bbox_inches="tight")


def difference(a, b):
    """Max difference between the centreline profiles of two runs (on 201 points)."""
    s = np.linspace(0, 1, 201)
    sa, ua, va = centrelines(a)
    sb, ub, vb = centrelines(b)
    return max(abs(np.interp(s, sa, ua) - np.interp(s, sb, ub)).max(),
               abs(np.interp(s, sa, va) - np.interp(s, sb, vb)).max())


print("\nGrid influence: max centreline difference")
d1 = difference(results[32], results[64])
d2 = difference(results[64], results[128])
print(f"  32 vs 64:  {d1:.2e}")
print(f"  64 vs 128: {d2:.2e}   ratio {d1 / d2:.1f}  (about 4 for second order)")

# Time step influence: same 64 x 64 grid, half the time step ------------------
print("\nGrid 64 x 64 with half the time step (C = 0.25)")
half = cavity(64, C=0.25)
print(f"  max centreline difference to C = 0.5: {difference(results[64], half):.2e}")
