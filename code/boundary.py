"""
Velocity boundary conditions and ghost values (guidance Sections 3.1 and 7).

problem is 'cavity', 'channel' or 'backstep'.
For the backward-facing step, the solid cells are i < Is, j < Js (0-based),
with Is = Ls/h1 and Js = Hs/h2.
"""
import numpy as np

# Channel inlet profile: 'parabolic' (the benchmark) or 'plug' (uniform u = 2/3 Umax,
# the same flux; used only in Task 7C.3 to get a flow that is still developing).
CHANNEL_INLET = 'parabolic'


def fluid_cells(N1, N2, Is=0, Js=0):
    """True for fluid pressure cells, False for the solid step cells."""
    fluid = np.ones((N1, N2), dtype=bool)
    fluid[:Is, :Js] = False
    return fluid


def velocity_BC(u, v, H, U, problem, predictor=False, Is=0, Js=0):
    """Set the prescribed (normal) velocities. Changes u and v in place."""
    N2 = u.shape[1]

    # Normal velocity at bottom and top walls
    v[:, 0] = 0.0
    v[:, -1] = 0.0

    if problem == 'cavity':

        # Stationary left and right walls
        u[0, :] = 0.0
        u[-1, :] = 0.0

    elif problem == 'channel':

        # Parabolic inlet velocity
        y = (np.arange(N2) + 0.5) * H / N2
        u[0, :] = 4 * U * (y / H) * (1 - y / H)
        if CHANNEL_INLET == 'plug':
            u[0, :] = 2 / 3 * U

        # Approximate outlet condition, imposed only during prediction
        if predictor:
            u[-1, :] = u[-2, :]

    elif problem == 'backstep':

        # Parabolic inlet velocity above the step, Hs < y < H
        h2 = H / N2
        Hs = Js * h2
        Hin = H - Hs
        s = ((np.arange(Js, N2) + 0.5) * h2 - Hs) / Hin
        u[0, Js:] = 4 * U * s * (1 - s)

        # Approximate outlet condition, imposed only during prediction
        if predictor:
            u[-1, :] = u[-2, :]

        # Step: zero normal velocity on the step walls, and no flow inside the solid
        u[:Is + 1, :Js] = 0.0        # last column i = Is is the vertical step wall
        v[:Is, :Js + 1] = 0.0        # last row j = Js is the horizontal step wall


def ghost_values(u, v, U, problem, Is=0, Js=0):
    """Return u and v with ghost layers, ug (N1+1, N2+2) and vg (N1+2, N2+1)."""
    N1 = v.shape[0]
    N2 = u.shape[1]

    # Add ghost layers in the y-direction for u
    ug = np.zeros((N1 + 1, N2 + 2))
    ug[:, 1:-1] = u

    # Add ghost layers in the x-direction for v
    vg = np.zeros((N1 + 2, N2 + 1))
    vg[1:-1, :] = v

    # Bottom wall: u = 0
    ug[:, 0] = -u[:, 0]

    # Left wall or inlet: v = 0
    vg[0, :] = -v[0, :]

    if problem == 'cavity':

        # Moving top wall: u = U
        ug[:, -1] = 2 * U - u[:, -1]

        # Stationary right wall: v = 0
        vg[-1, :] = -v[-1, :]

    elif problem in ('channel', 'backstep'):

        # Stationary top wall: u = 0
        ug[:, -1] = -u[:, -1]

        # Outlet: dv/dx = 0
        vg[-1, :] = v[-1, :]

    if problem == 'backstep':

        # Horizontal step wall y = Hs: u = 0.  The u-values in the solid row just
        # below the wall (ug row Js = u row Js-1) act as ghost values.
        ug[1:Is, Js] = -ug[1:Is, Js + 1]

        # Vertical step wall x = Ls: v = 0.  The v-values in the solid column just
        # left of the wall (vg column Is = v column Is-1) act as ghost values.
        vg[Is, 1:Js] = -vg[Is + 1, 1:Js]

    return ug, vg
