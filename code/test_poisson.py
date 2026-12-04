"""
Test of the Poisson matrix (Task 7A.2).   Run:  python test_poisson.py

Solve A phi = lap(phi_exact) with a known phi and check that the error drops ~4x
when h is halved (second order). Each phi has d(phi)/dn = 0 on the Neumann
faces and phi = 0 on the outlet.
    cavity  : 1 x 1,                       all Neumann    phi = cos(pi x) cos(pi y)
    channel : 2 x 1, outlet x = 2                         phi = cos(pi x / 4) cos(pi y)
    backstep: 1.5 x 1, step 1 x 0.5, outlet x = 1.5       phi = cos(pi x) cos(2 pi y)
"""
import numpy as np
from scipy.sparse.linalg import splu
from mac_operators import MAC_grid
from boundary import fluid_cells
from poisson import Poisson_matrix

pi = np.pi
cases = {
    "cavity":   (1.0, lambda x, y: np.cos(pi * x) * np.cos(pi * y), -2 * pi**2),
    "channel":  (2.0, lambda x, y: np.cos(pi * x / 4) * np.cos(pi * y), -(pi**2 / 16 + pi**2)),
    "backstep": (1.5, lambda x, y: np.cos(pi * x) * np.cos(2 * pi * y), -5 * pi**2),
}


def error(problem, N):
    L, phi, lap = cases[problem]
    N1, N2 = round(L * N), N
    h1, h2, Xp, Yp, *_ = MAC_grid(L, 1, N1, N2)
    Is, Js = (N, N // 2) if problem == "backstep" else (0, 0)
    fluid = fluid_cells(N1, N2, Is, Js)

    rhs = lap * phi(Xp, Yp)[fluid]
    if problem == "cavity":
        rhs[0] = 0.0                         # phi = 0 in the first cell
    x = splu(Poisson_matrix(N1, N2, h1, h2, problem, Is, Js)).solve(rhs)

    err = x - phi(Xp, Yp)[fluid]
    if problem == "cavity":
        err = err - err.mean()               # only defined up to a constant
    return abs(err).max()


print("Max error      N=16       N=32       N=64     order")
for problem in cases:
    e16, e32, e64 = error(problem, 16), error(problem, 32), error(problem, 64)
    print(f"{problem:<9} {e16:10.2e} {e32:10.2e} {e64:10.2e} {np.log2(e32 / e64):8.2f}")
