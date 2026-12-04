"""
Tests for the MAC operators (Task 7A.1).   Run:  python test_operators.py

1. Shapes:       every operator returns the right array size.
2. Convergence:  error vs. exact derivatives drops 4x when h is halved (2nd order).
                 If an operator used the wrong grid location the error would
                 not go to zero like h^2, so this also checks the locations.
3. Mass balance: sum of divergence * h1 h2 = net flux through the boundary (Task 5).
"""
import numpy as np
from mac_operators import MAC_grid, pressure_gradient, laplacian, convection, divergence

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


def fields(N):
    """Exact u, v, p (and u, v with ghost layers) on a 2 x 1 domain, N cells per unit length."""
    h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(2, 1, 2 * N, N)
    u, v, p = fu(Xu, Yu), fv(Xv, Yv), fp(Xp, Yp)
    # ghost layers: u half a cell below/above the domain, v half a cell left/right
    yg = np.concatenate([[-h2 / 2], Yu[0], [1 + h2 / 2]])
    xg = np.concatenate([[-h1 / 2], Xv[:, 0], [2 + h1 / 2]])
    ug = fu(*np.meshgrid(Xu[:, 0], yg, indexing="ij"))
    vg = fv(*np.meshgrid(xg, Yv[0], indexing="ij"))
    return h1, h2, Xp, Yp, Xu[1:-1, :], Yu[1:-1, :], Xv[:, 1:-1], Yv[:, 1:-1], u, v, p, ug, vg


def errors(N):
    """Max error of each operator (compared at the interior points where it is defined)."""
    h1, h2, Xp, Yp, Xu, Yu, Xv, Yv, u, v, p, ug, vg = fields(N)
    dpdx, dpdy = pressure_gradient(p, h1, h2)
    Lu, Lv = laplacian(u, v, ug, vg, h1, h2)
    Cu, Cv = convection(u, v, ug, vg, h1, h2)
    return {
        "divergence": abs(divergence(u, v, h1, h2) - (ux(Xp, Yp) + vy(Xp, Yp))).max(),
        "gradient":   max(abs(dpdx - px(Xu, Yu)).max(), abs(dpdy - py(Xv, Yv)).max()),
        "laplacian":  max(abs(Lu - lap_u(Xu, Yu)).max(), abs(Lv - lap_v(Xv, Yv)).max()),
        "convection": max(abs(Cu - (fu(Xu, Yu) * ux(Xu, Yu) + fv(Xu, Yu) * uy(Xu, Yu))).max(),
                          abs(Cv - (fu(Xv, Yv) * vx(Xv, Yv) + fv(Xv, Yv) * vy(Xv, Yv))).max()),
    }


# 1. Shapes ------------------------------------------------------------------
N1, N2, h1, h2 = 5, 3, 0.2, 0.3
u, v, p = np.zeros((N1 + 1, N2)), np.zeros((N1, N2 + 1)), np.zeros((N1, N2))
ug, vg = np.zeros((N1 + 1, N2 + 2)), np.zeros((N1 + 2, N2 + 1))
dpdx, dpdy = pressure_gradient(p, h1, h2)
Lu, Lv = laplacian(u, v, ug, vg, h1, h2)
Cu, Cv = convection(u, v, ug, vg, h1, h2)
assert divergence(u, v, h1, h2).shape == (N1, N2)
assert dpdx.shape == Lu.shape == Cu.shape == (N1 - 1, N2)
assert dpdy.shape == Lv.shape == Cv.shape == (N1, N2 - 1)
print("1. Shapes OK on a 5 x 3 grid")

# 2. Convergence -------------------------------------------------------------
print("\n2. Max error        N=16       N=32       N=64      order")
e16, e32, e64 = errors(16), errors(32), errors(64)
for name in e16:
    order = np.log2(e32[name] / e64[name])
    print(f"   {name:<11} {e16[name]:10.2e} {e32[name]:10.2e} {e64[name]:10.2e} {order:8.2f}")

# 3. Mass balance ------------------------------------------------------------
u, v = np.random.rand(N1 + 1, N2), np.random.rand(N1, N2 + 1)
inside = divergence(u, v, h1, h2).sum() * h1 * h2
boundary = h2 * (u[-1].sum() - u[0].sum()) + h1 * (v[:, -1].sum() - v[:, 0].sum())
print(f"\n3. Mass balance: |sum(div) h1 h2 - boundary flux| = {abs(inside - boundary):.1e}")
