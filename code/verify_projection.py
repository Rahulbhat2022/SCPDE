"""
Verification of one projection step on a small grid (Task 7A.4).   Run:  python verify_projection.py

Report Section 4.1: with r = b - L phi the residual of the Poisson equation,
the divergence left after the projection is exactly
        div(u^{n+1}) = (dt / rho) * r          (eq. 4.5)
So a less accurate Poisson solve leaves more divergence, in direct proportion.

Setup: lid-driven cavity, 16 x 16 cells, Re = 250. We first take 50 steps so the
flow is not trivial, then study one more step in detail.
"""
import numpy as np
from scipy.sparse.linalg import splu, cg
from poisson import Poisson_matrix
from solver import time_step, prediction_step, projection_step

N, L, H, U, nu, rho = 16, 1.0, 1.0, 1.0, 0.004, 1.0
h1 = h2 = 1 / N
A = Poisson_matrix(N, N, h1, h2, 'cavity')
lu = splu(A)


def laplacian_neumann(phi):
    """5-point Laplacian with d(phi)/dn = 0 on all walls (ghost = inside), no pinned cell."""
    P = np.pad(phi, 1, mode="edge")
    return (P[2:, 1:-1] + P[:-2, 1:-1] + P[1:-1, 2:] + P[1:-1, :-2] - 4 * phi) / h1**2


def cg_solver(rtol):
    """Solve the same system with CG, stopped at relative residual rtol (-A is SPD)."""
    return lambda rhs: cg(-A, -rhs, rtol=rtol, atol=0.0)[0]


# 50 ordinary steps from rest
u, v, p = np.zeros((N + 1, N)), np.zeros((N, N + 1)), np.zeros((N, N))
for n in range(50):
    dt = time_step(u, v, h1, h2, nu)
    us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, 'cavity')
    u, v, p, *_ = projection_step(us, vs, p, h1, h2, H, U, rho, dt, lu.solve, 'cavity')

# one more step, solved in different ways
dt = time_step(u, v, h1, h2, nu)
us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, 'cavity')

print(f"Cavity {N}x{N}, Re = 250, dt = {dt:.3e}\n")
print("solver       max|div u*|   max|div u^(n+1)|   max|r|      (dt/rho) max|r|")
for name, solve in [("LU", lu.solve)] + [(f"CG {r:.0e}", cg_solver(r)) for r in
                                         [1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]]:
    un, vn, pn, div_star, div_new, rhs, phi = projection_step(
        us, vs, p, h1, h2, H, U, rho, dt, solve, 'cavity')
    b = rho / dt * div_star                              # physical rhs, no pinned row
    r = b - laplacian_neumann(phi)
    print(f"{name:<10} {abs(div_star).max():12.3e} {abs(div_new).max():14.3e}"
          f"   {abs(r).max():10.3e}   {dt / rho * abs(r).max():10.3e}")
