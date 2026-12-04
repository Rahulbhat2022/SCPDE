"""
MAC grid and finite difference operators (Task 7A.1, guidance Sections 1-2).

Array shapes for an N1 x N2 grid (no ghost layers stored):
    p, phi : (N1,   N2)      cell centres
    u      : (N1+1, N2)      vertical faces     x = i h1,        y = (j + 1/2) h2
    v      : (N1,   N2+1)    horizontal faces   x = (i + 1/2) h1, y = j h2
Ghost layers are added only when needed (ghost_values in boundary.py):
    ug     : (N1+1, N2+2)    u with one ghost row below and above
    vg     : (N1+2, N2+1)    v with one ghost column left and right
"""
import numpy as np


def MAC_grid(L, H, N1, N2):
    # Mesh sizes
    h1 = L / N1
    h2 = H / N2

    # Cell-face coordinates
    xf = np.linspace(0, L, N1 + 1)
    yf = np.linspace(0, H, N2 + 1)

    # Cell-center coordinates
    xc = (xf[:-1] + xf[1:]) / 2
    yc = (yf[:-1] + yf[1:]) / 2

    # Pressure grid (cell centers)
    Xp, Yp = np.meshgrid(xc, yc, indexing='ij')

    # Horizontal velocity grid (vertical faces)
    Xu, Yu = np.meshgrid(xf, yc, indexing='ij')

    # Vertical velocity grid (horizontal faces)
    Xv, Yv = np.meshgrid(xc, yf, indexing='ij')

    return h1, h2, Xp, Yp, Xu, Yu, Xv, Yv


def pressure_gradient(p, h1, h2):
    """dp/dx at interior u-faces (N1-1, N2), dp/dy at interior v-faces (N1, N2-1)."""
    px = (p[1:, :] - p[:-1, :]) / h1
    py = (p[:, 1:] - p[:, :-1]) / h2
    return px, py


def laplacian(u, v, ug, vg, h1, h2):
    """5-point Laplacian of u at interior u-faces and of v at interior v-faces."""
    # Horizontal velocity
    uxx = (u[2:, :] - 2*u[1:-1, :] + u[:-2, :]) / h1**2
    uyy = (ug[1:-1, 2:] - 2*ug[1:-1, 1:-1] + ug[1:-1, :-2]) / h2**2

    # Vertical velocity
    vxx = (vg[2:, 1:-1] - 2*vg[1:-1, 1:-1] + vg[:-2, 1:-1]) / h1**2
    vyy = (v[:, 2:] - 2*v[:, 1:-1] + v[:, :-2]) / h2**2

    return uxx + uyy, vxx + vyy


def convection(u, v, ug, vg, h1, h2):
    """u u_x + v u_y at interior u-faces and u v_x + v v_y at interior v-faces."""
    # Derivatives of u at interior u-locations
    ux = (u[2:, :] - u[:-2, :]) / (2*h1)
    uy = (ug[1:-1, 2:] - ug[1:-1, :-2]) / (2*h2)

    # Interpolate v to u-locations
    v_at_uloc = 0.25 * (v[:-1, :-1] + v[:-1, 1:] + v[1:, :-1] + v[1:, 1:])

    Cu = u[1:-1, :] * ux + v_at_uloc * uy

    # Derivatives of v at interior v-locations
    vx = (vg[2:, 1:-1] - vg[:-2, 1:-1]) / (2*h1)
    vy = (v[:, 2:] - v[:, :-2]) / (2*h2)

    # Interpolate u to v-locations
    u_at_vloc = 0.25 * (u[:-1, :-1] + u[1:, :-1] + u[:-1, 1:] + u[1:, 1:])

    Cv = u_at_vloc * vx + v[:, 1:-1] * vy

    return Cu, Cv


def divergence(u, v, h1, h2):
    """Net flux out of each cell / cell area, at cell centres (N1, N2)."""
    ux = (u[1:, :] - u[:-1, :]) / h1
    vy = (v[:, 1:] - v[:, :-1]) / h2
    return ux + vy
