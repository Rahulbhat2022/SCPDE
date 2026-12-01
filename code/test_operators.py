"""
Tests for the MAC operators (Task 7A.1).   Run:  python test_operators.py

1. Shapes:       every operator returns the right array size.
2. Convergence:  error vs. exact derivatives drops 4x when h is halved (2nd order).
                 If an operator used the wrong grid location the error would
                 not go to zero like h^2, so this also checks the locations.
3. Mass balance: sum of divergence * h^2 = net flux through the boundary (Task 5).
"""
import numpy as np
from mac_operators import divergence, gradient, laplacian, convection


def make_grid(Nx, Ny, h):
    """Coordinates of the p, u and v points (u and v include ghost points)."""
    xc = (np.arange(Nx) + 0.5) * h          # cell-centre x
    yc = (np.arange(Ny) + 0.5) * h          # cell-centre y
    xf = np.arange(Nx + 1) * h              # face x
    yf = np.arange(Ny + 1) * h              # face y
    xg = (np.arange(Nx + 2) - 0.5) * h      # cell-centre x incl. ghosts
    yg = (np.arange(Ny + 2) - 0.5) * h      # cell-centre y incl. ghosts
    P = np.meshgrid(xc, yc, indexing="ij")
    U = np.meshgrid(xf, yg, indexing="ij")
    V = np.meshgrid(xg, yf, indexing="ij")
    return P, U, V


# Test fields and their exact derivatives
pi = np.pi
fu  = lambda x, y: np.sin(pi * x) * np.cos(pi * y)
fv  = lambda x, y: np.cos(pi * x) * np.sin(2 * pi * y)
fp  = lambda x, y: np.cos(pi * x) * np.cos(pi * y)
ux  = lambda x, y: pi * np.cos(pi * x) * np.cos(pi * y)
uy  = lambda x, y: -pi * np.sin(pi * x) * np.sin(pi * y)
vx  = lambda x, y: -pi * np.sin(pi * x) * np.sin(2 * pi * y)
vy  = lambda x, y: 2 * pi * np.cos(pi * x) * np.cos(2 * pi * y)
px  = lambda x, y: -pi * np.sin(pi * x) * np.cos(pi * y)
py  = lambda x, y: -pi * np.cos(pi * x) * np.sin(pi * y)
lap_u = lambda x, y: -2 * pi**2 * fu(x, y)
lap_v = lambda x, y: -5 * pi**2 * fv(x, y)


def errors(N):
    """Max error of each operator on a 2 x 1 domain with N cells per unit length."""
    h = 1 / N
    (xp, yp), (xu, yu), (xv, yv) = make_grid(2 * N, N, h)
    u, v, p = fu(xu, yu), fv(xv, yv), fp(xp, yp)

    # interior face coordinates (where the operators return values)
    xu, yu = xu[1:-1, 1:-1], yu[1:-1, 1:-1]
    xv, yv = xv[1:-1, 1:-1], yv[1:-1, 1:-1]

    dpdx, dpdy = gradient(p, h)
    cu, cv = convection(u, v, h)
    return {
        "divergence": abs(divergence(u, v, h) - (ux(xp, yp) + vy(xp, yp))).max(),
        "gradient":   max(abs(dpdx - px(xu, yu)).max(), abs(dpdy - py(xv, yv)).max()),
        "laplacian":  max(abs(laplacian(u, h) - lap_u(xu, yu)).max(),
                          abs(laplacian(v, h) - lap_v(xv, yv)).max()),
        "convection": max(abs(cu - (fu(xu, yu) * ux(xu, yu) + fv(xu, yu) * uy(xu, yu))).max(),
                          abs(cv - (fu(xv, yv) * vx(xv, yv) + fv(xv, yv) * vy(xv, yv))).max()),
    }


# 1. Shapes ------------------------------------------------------------------
Nx, Ny, h = 5, 3, 0.2
u, v, p = np.zeros((Nx + 1, Ny + 2)), np.zeros((Nx + 2, Ny + 1)), np.zeros((Nx, Ny))
dpdx, dpdy = gradient(p, h)
cu, cv = convection(u, v, h)
assert divergence(u, v, h).shape == (Nx, Ny)
assert dpdx.shape == laplacian(u, h).shape == cu.shape == (Nx - 1, Ny)
assert dpdy.shape == laplacian(v, h).shape == cv.shape == (Nx, Ny - 1)
print("1. Shapes OK on a 5 x 3 grid")

# 2. Convergence -------------------------------------------------------------
print("\n2. Max error        N=16       N=32       N=64      order")
e16, e32, e64 = errors(16), errors(32), errors(64)
for name in e16:
    order = np.log2(e32[name] / e64[name])
    print(f"   {name:<11} {e16[name]:10.2e} {e32[name]:10.2e} {e64[name]:10.2e} {order:8.2f}")
    assert order > 1.9

# 3. Mass balance ------------------------------------------------------------
u, v = np.random.rand(Nx + 1, Ny + 2), np.random.rand(Nx + 2, Ny + 1)
inside = divergence(u, v, h).sum() * h**2
boundary = h * (u[-1, 1:-1].sum() - u[0, 1:-1].sum() + v[1:-1, -1].sum() - v[1:-1, 0].sum())
assert abs(inside - boundary) < 1e-12
print(f"\n3. Mass balance OK: |sum(div) h^2 - boundary flux| = {abs(inside - boundary):.1e}")
