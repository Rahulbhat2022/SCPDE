"""
Benchmark II: channel flow, L = 4, H = 1, Umax = 1, nu = 0.01, rho = 1   (Task 7C).
Run:  python run_channel.py      (about one minute)

Initial velocity: fluid at rest, only the inlet profile is prescribed. The
projection turns this into a divergence-free flow in the first step, and the
flow then develops into the Poiseuille profile.

Exact steady solution (7C.1):
    u = 4 Umax y/H (1 - y/H),  v = 0,
    dp/dx = -8 rho nu Umax / H^2,   p = pout + 8 rho nu Umax / H^2 (L - x),
    Q_in = Q_out = 2/3 Umax H.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import boundary
from solver import simulate
from mac_operators import MAC_grid
from plotting import fluxes, plot_streamlines, plot_speed, plot_divergence

L, H, Umax, nu, rho = 4.0, 1.0, 1.0, 0.01, 1.0
tol = 1e-8                     # strict, so the steady-state error is far below the grid error
os.makedirs("../figures", exist_ok=True)

u_exact = lambda y: 4 * Umax * (y / H) * (1 - y / H)
p_exact = lambda x: 8 * rho * nu * Umax / H**2 * (L - x)     # pout = 0
print(f"Exact: dp/dx = {-8 * rho * nu * Umax / H**2:.4f},  Q_in = Q_out = {2 / 3 * Umax * H:.4f}")


def channel(N, length=L):
    """N cells per unit length."""
    return simulate('channel', length, H, round(length * N), round(H * N), Umax, nu, rho,
                    T=200, tol=tol, print_every=10**9)


# 1. Grid study ----------------------------------------------------------------
grids = [8, 16, 32, 64]
results, err_max, err_L2 = {}, [], []
print("\nN/unit  grid      Q_in      Q_out     E_mass   max|div|   max err u  L2 err u   max err p")
for N in grids:
    res = channel(N)
    results[N] = res
    h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, round(L * N), round(H * N))
    e = res["u"] - u_exact(Yu)
    err_max.append(abs(e).max())
    err_L2.append(np.sqrt(h1 * h2 * (e**2).sum()))           # discrete L2 norm
    Q_in, Q_out, E_mass = fluxes(res)
    print(f"{N:5d}  {4 * N:4d}x{N:<4d} {Q_in:.6f}  {Q_out:.6f}  {E_mass:.1e}  "
          f"{res['hist']['div_new'][-1]:.1e}   {err_max[-1]:.2e}   {err_L2[-1]:.2e}   "
          f"{abs(res['p'] - p_exact(Xp)).max():.2e}")
print("order (max): ", " ".join(f"{np.log2(a / b):.2f}" for a, b in zip(err_max, err_max[1:])))
print("order (L2):  ", " ".join(f"{np.log2(a / b):.2f}" for a, b in zip(err_L2, err_L2[1:])))
print("(Q_in is the midpoint sum of the inlet profile: 2/3 + h^2/3, not exactly 2/3)")

# 2. Figures -------------------------------------------------------------------
res = results[32]
plot_streamlines(res, "Channel, 128x32: streamlines", "../figures/channel_streamlines.png")
plot_speed(res, "Channel, 128x32: speed", "../figures/channel_speed.png", arrows=10)
plot_divergence(res, "Channel, 128x32: divergence", "../figures/channel_divergence.png")

# computed vs exact profile at some cross-sections (coarsest grid, so a difference is visible)
fig, ax = plt.subplots(figsize=(6, 5))
y = np.linspace(0, H, 101)
ax.plot(u_exact(y), y, "k-", label="Poiseuille (exact)")
for x, mark in [(0.5, "o"), (2.0, "s"), (4.0, "^")]:
    res = results[8]
    i = round(x * 8)
    yu = (np.arange(8) + 0.5) / 8
    ax.plot(res["u"][i], yu, mark, mfc="none", label=f"32x8, x = {x}")
ax.set_xlabel("u"); ax.set_ylabel("y"); ax.legend(); ax.grid(alpha=0.3)
ax.set_title("Channel: streamwise velocity at cross-sections")
fig.savefig("../figures/channel_profiles.png", dpi=150, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6, 4.5))
h = 1 / np.array(grids)
ax.loglog(h, err_max, "o-", label="max error")
ax.loglog(h, err_L2, "s-", label="L2 error")
ax.loglog(h, err_max[0] * (h / h[0])**2, "k--", label="slope 2")
ax.set_xlabel("h"); ax.set_ylabel("error in u"); ax.legend(); ax.grid(alpha=0.3, which="both")
ax.set_title("Channel: error vs exact Poiseuille profile")
fig.savefig("../figures/channel_error.png", dpi=150, bbox_inches="tight")

# 3. Outlet boundary condition (7C.3) --------------------------------------------
# With the parabolic inflow the flow is already fully developed, so the outlet
# condition du/dx = 0 is exact and the channel length should not matter.
N = 16
print("\nOutlet study, parabolic inflow, N = 16: max |u - u(L=4)| at the same x")
for length in [1.0, 2.0]:
    res = channel(N, length)
    i = round(length * N)
    print(f"  L = {length}:  at x = L/2: {abs(res['u'][i // 2] - results[N]['u'][i // 2]).max():.1e}"
          f"   at the outlet x = L: {abs(res['u'][-1] - results[N]['u'][i]).max():.1e}")

# With a uniform (plug) inflow the flow is still developing. A short channel puts
# the outlet where du/dx is not zero; compare with a long channel (L = 8).
boundary.CHANNEL_INLET = 'plug'
ref = channel(N, 8.0)
print("\nOutlet study, plug inflow, N = 16: max |u - u(L=8)| at the same x")
fig, ax = plt.subplots(figsize=(8, 4.5))
xs = np.arange(ref["u"].shape[0]) / N
ax.plot(xs, ref["u"][:, N // 2], "k-", lw=2, label="L = 8 (reference)")
for length in [0.5, 1.0, 2.0, 4.0]:
    res = channel(N, length)
    i = round(length * N)
    print(f"  L = {length}:  at x = L/2: {abs(res['u'][i // 2] - ref['u'][i // 2]).max():.1e}"
          f"   at the outlet x = L: {abs(res['u'][-1] - ref['u'][i]).max():.1e}")
    ax.plot(np.arange(i + 1) / N, res["u"][:, N // 2], "--", label=f"L = {length}")
boundary.CHANNEL_INLET = 'parabolic'
ax.set_xlabel("x"); ax.set_ylabel("u(x, H/2)"); ax.set_xlim(0, 5); ax.legend(); ax.grid(alpha=0.3)
ax.set_title("Plug inflow: centreline velocity for different channel lengths")
fig.savefig("../figures/channel_outlet.png", dpi=150, bbox_inches="tight")
