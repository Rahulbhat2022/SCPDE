"""
MAC grid operators (Task 7A.1).

Grid: Nx x Ny square cells of size h.

    p : shape (Nx,   Ny)     cell centres
    u : shape (Nx+1, Ny+2)   vertical faces   (+ ghost row below and above)
    v : shape (Nx+2, Ny+1)   horizontal faces (+ ghost column left and right)

Cell (i, j) has faces:
    left u[i, j+1]   right u[i+1, j+1]   bottom v[i+1, j]   top v[i+1, j+1]

Every velocity operator returns values at the interior faces only:
    u-equation: shape (Nx-1, Ny)  = u[1:-1, 1:-1]
    v-equation: shape (Nx, Ny-1)  = v[1:-1, 1:-1]
"""


def divergence(u, v, h):
    """Net flux out of each cell / cell area.  Shape (Nx, Ny)."""
    return (u[1:, 1:-1] - u[:-1, 1:-1]) / h + (v[1:-1, 1:] - v[1:-1, :-1]) / h


def gradient(p, h):
    """Pressure gradient at interior faces.  Returns (dp/dx, dp/dy)."""
    dpdx = (p[1:, :] - p[:-1, :]) / h
    dpdy = (p[:, 1:] - p[:, :-1]) / h
    return dpdx, dpdy


def laplacian(w, h):
    """5-point Laplacian at interior points of u or v (ghosts must be filled)."""
    return (w[2:, 1:-1] + w[:-2, 1:-1] + w[1:-1, 2:] + w[1:-1, :-2]
            - 4 * w[1:-1, 1:-1]) / h**2


def convection(u, v, h):
    """Returns (u*u_x + v*u_y at u-faces,  u*v_x + v*v_y at v-faces)."""
    # v averaged to u-faces, and u averaged to v-faces (4 neighbours each)
    v_avg = (v[1:-2, :-1] + v[1:-2, 1:] + v[2:-1, :-1] + v[2:-1, 1:]) / 4
    u_avg = (u[:-1, 1:-2] + u[1:, 1:-2] + u[:-1, 2:-1] + u[1:, 2:-1]) / 4

    conv_u = (u[1:-1, 1:-1] * (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * h)
              + v_avg       * (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * h))
    conv_v = (u_avg         * (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * h)
              + v[1:-1, 1:-1] * (v[1:-1, 2:] - v[1:-1, :-2]) / (2 * h))
    return conv_u, conv_v
