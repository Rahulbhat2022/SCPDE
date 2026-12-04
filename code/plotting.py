"""
Post-processing (guidance Section 8): cell-centre velocities, plots, fluxes,
reattachment length.  Every function takes the result dict from simulate().
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")                     # save to files, no window
import matplotlib.pyplot as plt


def centre_velocity(res):
    """u and v averaged from the faces to the cell centres, NaN in solid cells."""
    u, v, fluid = res["u"], res["v"], res["fluid"]
    uc = (u[:-1, :] + u[1:, :]) / 2
    vc = (v[:, :-1] + v[:, 1:]) / 2
    uc[~fluid] = np.nan
    vc[~fluid] = np.nan
    return uc, vc


def streamfunction(res):
    """
    Stream function psi at the cell corners (x = i h1, y = j h2), with u = d(psi)/dy:
    psi = 0 on the bottom wall, integrate u upwards. Shape (N1+1, N2+1).
    """
    u, h2 = res["u"], res["h2"]
    psi = np.zeros((u.shape[0], u.shape[1] + 1))
    psi[:, 1:] = h2 * np.cumsum(u, axis=1)
    return psi


def fluxes(res):
    """Inlet and outlet volume flux and relative mass error E_mass."""
    u, h2 = res["u"], res["h2"]
    Q_in, Q_out = h2 * u[0, :].sum(), h2 * u[-1, :].sum()
    return Q_in, Q_out, abs(Q_out - Q_in) / abs(Q_in)


def reattachment_length(res):
    """
    Near-wall u (first row, y = h2/2) behind the step: find u_a < 0 followed by
    u_b > 0 and interpolate linearly.  Returns L_r = x_r - Ls (NaN if none).
    """
    u, h1, Is, Ls = res["u"], res["h1"], res["Is"], res["Ls"]
    uw = u[:, 0]
    for i in range(Is + 1, len(uw) - 1):
        if uw[i] < 0 and uw[i + 1] > 0:
            xa = i * h1
            xr = xa - uw[i] / (uw[i + 1] - uw[i]) * h1
            return xr - Ls
    return np.nan


# ---------------------------------------------------------------------------
def figure_size(res):
    if res["L"] == res["H"]:
        return (6.5, 6)                   # square cavity
    return (16, 16 * res["H"] / res["L"] + 1.5)


def draw_step(ax, res):
    if res["Is"] > 0:
        ax.add_patch(plt.Rectangle((0, 0), res["Ls"], res["Hs"], color="grey"))


def plot_streamlines(res, title, filename, extra_levels=()):
    """Streamlines = contour lines of the stream function."""
    psi = streamfunction(res)
    x = np.arange(psi.shape[0]) * res["h1"]
    y = np.arange(psi.shape[1]) * res["h2"]
    levels = np.sort(np.concatenate([np.linspace(psi.min(), psi.max(), 25)[1:-1], extra_levels]))
    fig, ax = plt.subplots(figsize=figure_size(res))
    ax.contour(x, y, psi.T, levels=levels, colors="k", linewidths=0.7, linestyles="solid")
    draw_step(ax, res)
    ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title(title)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_speed(res, title, filename, arrows=20):
    """Colour map of |u| with velocity arrows on top."""
    uc, vc = centre_velocity(res)
    N1, N2 = uc.shape
    h1, h2 = res["h1"], res["h2"]
    x, y = (np.arange(N1) + 0.5) * h1, (np.arange(N2) + 0.5) * h2
    k = max(1, N2 // arrows)              # draw every k-th arrow
    fig, ax = plt.subplots(figsize=figure_size(res))
    im = ax.pcolormesh(np.arange(N1 + 1) * h1, np.arange(N2 + 1) * h2,
                       np.sqrt(uc**2 + vc**2).T, cmap="viridis")
    ax.quiver(x[::k], y[::k], uc[::k, ::k].T, vc[::k, ::k].T, color="w")
    fig.colorbar(im, ax=ax, label="|u|")
    draw_step(ax, res)
    ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title(title)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_divergence(res, title, filename):
    """max|div u*| and max|div u^{n+1}| for every time step, in the same plot."""
    hist = res["hist"]
    n = np.arange(1, len(hist["t"]) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(n, hist["div_star"], label=r"max $|\nabla_h \cdot u^*|$ (before projection)")
    ax.semilogy(n, hist["div_new"], label=r"max $|\nabla_h \cdot u^{n+1}|$ (after projection)")
    ax.set_xlabel("time step n"); ax.set_ylabel("max |divergence|")
    ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
