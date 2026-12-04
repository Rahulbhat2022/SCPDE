"""
Projection method (Task 7A.3, guidance Sections 3, 5, 6 and 9). No body force (f = 0).
"""
import numpy as np
from scipy.sparse.linalg import splu
from mac_operators import pressure_gradient, laplacian, convection, divergence
from boundary import velocity_BC, ghost_values, fluid_cells
from poisson import Poisson_matrix


def time_step(u, v, h1, h2, nu, C=0.5):

    umax = np.max(np.abs(u))
    vmax = np.max(np.abs(v))

    # Convective restriction
    speed = umax/h1 + vmax/h2
    dt_conv = 1/speed if speed > 0 else np.inf

    # Diffusive restriction
    dt_diff = 1 / (2*nu*(1/h1**2 + 1/h2**2))

    # Additional convection-diffusion restriction
    speed2 = umax**2 + vmax**2
    dt_cd = 2*nu/speed2 if speed2 > 0 else np.inf

    return C * min(dt_conv, dt_diff, dt_cd)


def prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem, Is=0, Js=0):

    # Step 1: evaluate spatial differential operators
    ug, vg = ghost_values(u, v, U, problem, Is, Js)
    Cu, Cv = convection(u, v, ug, vg, h1, h2)
    Lu, Lv = laplacian(u, v, ug, vg, h1, h2)
    px, py = pressure_gradient(p, h1, h2)

    # Step 2: prediction at the interior velocity locations
    us = u.copy()
    vs = v.copy()
    us[1:-1, :] = u[1:-1, :] + dt * (-Cu - px/rho + nu*Lu)
    vs[:, 1:-1] = v[:, 1:-1] + dt * (-Cv - py/rho + nu*Lv)

    # Impose boundary conditions on predicted velocities
    # (this also resets the velocity locations inside the step to zero)
    velocity_BC(us, vs, H, U, problem, predictor=True, Is=Is, Js=Js)

    return us, vs


def projection_step(us, vs, p, h1, h2, H, U, rho, dt, solve_poisson, problem, Is=0, Js=0):

    N1, N2 = p.shape
    fluid = fluid_cells(N1, N2, Is, Js)

    # Divergence before projection
    div_star = divergence(us, vs, h1, h2)

    # Solve the Poisson equation (one unknown per fluid cell)
    rhs = (rho/dt) * div_star[fluid]
    if problem == 'cavity':
        rhs[0] = 0.0                     # pressure reference phi = 0 in the first cell
    phi = np.zeros((N1, N2))
    phi[fluid] = solve_poisson(rhs)

    # Velocity correction
    phix, phiy = pressure_gradient(phi, h1, h2)
    un = us.copy()
    vn = vs.copy()
    un[1:-1, :] = us[1:-1, :] - (dt/rho)*phix
    vn[:, 1:-1] = vs[:, 1:-1] - (dt/rho)*phiy

    # Correct the outlet normal velocity (phi = 0 on the outlet face)
    if problem != 'cavity':
        un[-1, :] = us[-1, :] + (2*dt/(rho*h1)) * phi[-1, :]

    # Preserve prescribed normal velocities (walls, inlet, step)
    velocity_BC(un, vn, H, U, problem, predictor=False, Is=Is, Js=Js)

    # Pressure update
    pn = p + phi

    # Divergence after projection
    div_new = divergence(un, vn, h1, h2)

    return un, vn, pn, div_star, div_new, rhs, phi


def simulate(problem, L, H, N1, N2, U, nu, rho=1.0, T=100.0, C=0.5, tol=1e-5,
             Ls=0.0, Hs=0.0, print_every=1000):
    """
    Run from rest until time T, or until steady state (E_steady < tol).
    Steady-state indicator (guidance Section 8), with Lref = H and Uref = U:
        E_steady = Lref / (dt Uref^2) * max(|u^{n+1} - u^n|, |v^{n+1} - v^n|)
    Returns a dict with the final fields and the history of the diagnostics.
    """
    h1, h2 = L / N1, H / N2
    Is, Js = round(Ls / h1), round(Hs / h2)
    fluid = fluid_cells(N1, N2, Is, Js)

    # Initialization
    u = np.zeros((N1 + 1, N2))
    v = np.zeros((N1, N2 + 1))
    p = np.zeros((N1, N2))
    velocity_BC(u, v, H, U, problem, predictor=False, Is=Is, Js=Js)
    A = Poisson_matrix(N1, N2, h1, h2, problem, Is, Js)
    lu = splu(A)                         # factorise once, reuse every step

    hist = dict(t=[], dt=[], div_star=[], div_new=[], residual=[], E_mass=[], E_steady=[])
    t, n = 0.0, 0
    while t < T:
        # Step 1-4: time step, prediction, pressure correction, velocity correction
        dt = min(time_step(u, v, h1, h2, nu, C), T - t)
        us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem, Is, Js)
        un, vn, p, div_star, div_new, rhs, phi = projection_step(
            us, vs, p, h1, h2, H, U, rho, dt, lu.solve, problem, Is, Js)

        # Step 5: verification
        Q_in, Q_out = h2 * un[0, :].sum(), h2 * un[-1, :].sum()
        E_steady = H / (dt * U**2) * max(abs(un - u).max(), abs(vn - v).max())
        hist["t"].append(t + dt)
        hist["dt"].append(dt)
        hist["div_star"].append(abs(div_star[fluid]).max())
        hist["div_new"].append(abs(div_new[fluid]).max())
        hist["residual"].append(abs(A @ phi[fluid] - rhs).max())
        hist["E_mass"].append(abs(Q_out - Q_in) / abs(Q_in) if Q_in != 0 else 0.0)
        hist["E_steady"].append(E_steady)

        # Step 6: advance in time
        u, v = un, vn
        t, n = t + dt, n + 1
        if n % print_every == 0:
            print(f"  step {n:6d}  t = {t:7.3f}  dt = {dt:.2e}  E_steady = {E_steady:.2e}"
                  f"  max|div| = {hist['div_new'][-1]:.1e}")
        if E_steady < tol:
            print(f"  steady state after {n} steps, t = {t:.3f}")
            break

    hist = {k: np.array(val) for k, val in hist.items()}
    return dict(u=u, v=v, p=p, t=t, h1=h1, h2=h2, L=L, H=H, Ls=Ls, Hs=Hs,
                Is=Is, Js=Js, fluid=fluid, A=A, hist=hist)
