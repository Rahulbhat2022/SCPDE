# Task 7 – implementation plan

Status (2026-12-03): code rewritten to follow `project_guidace.pdf` (instructor's guidance:
same function names, array layout without stored ghosts, `problem` = 'cavity' | 'channel' | 'backstep').
**7A, 7B, 7C and 7D code + runs done** (outputs in figures/*_output.txt).
Left: write-up of 7B-7D (and Task 8).

Environment: `python3 -m venv .venv && .venv/bin/pip install numpy scipy matplotlib`
(already created locally; `.venv/` is git-ignored).

---

## 1. Design decisions (as implemented, following the guidance)

| Decision | Choice |
|---|---|
| Array layout | `p (N1,N2)`, `u (N1+1,N2)`, `v (N1,N2+1)`; ghost layers built per step by `ghost_values()` → `ug (N1+1,N2+2)`, `vg (N1+2,N2+1)` |
| Geometry | Step = solid cells `i < Is, j < Js` (`fluid_cells()`); solid cells are left out of the Poisson system |
| Poisson | `Poisson_matrix()` built once, `splu` once; Dirichlet ϕ = 0 at the outlet (outlet pressure kept at p_out) |
| Cavity null space | ϕ = 0 in the first cell (row and column 0 → identity, keeps A symmetric for CG), `rhs[0] = 0` |
| Δt | Guidance: `C min(dt_conv, dt_diff, dt_cd)`, C = 0.5 |
| Steady state | `E_steady = Lref/(dt Uref^2) max|u^{n+1}-u^n| < 1e-5`, with Lref = H, Uref = U |
| Diagnostics per step | max\|div u*\|, max\|div u^{n+1}\|, Poisson residual, E_mass, E_steady (in `res["hist"]`) |

---

## 2. File layout

```
code/
  mac_operators.py     MAC_grid, pressure_gradient, laplacian, convection, divergence
  boundary.py          fluid_cells, velocity_BC, ghost_values (cavity, channel, backstep)
  poisson.py           Poisson_matrix
  solver.py            time_step, prediction_step, projection_step, simulate
  plotting.py          centre_velocity, streamfunction, fluxes, reattachment_length, plots
  test_operators.py    7A.1 convergence test
  test_poisson.py      7A.2 convergence test (all three geometries)
  verify_projection.py 7A.4
  run_cavity.py        7B   (done; figures/cavity_*, output figures/cavity_output.txt)
  run_channel.py       7C   (done; figures/channel_*)
  run_backstep.py      7D   (done; figures/backstep_*)
figures/               saved PNGs
```

---

## 3. Step-by-step

### 7A.2 Poisson matrix (`poisson.py`)
- Unknown per fluid cell: `idx = -1` for solid, `0..n-1` for fluid.
- For each fluid cell, each of 4 neighbours:
  - neighbour is fluid → off-diagonal `+1/h²`, diagonal `-1/h²`
  - wall / inlet / solid face (Neumann, ghost = inside) → **contributes nothing**
  - outlet face (Dirichlet `ϕ_B`, ghost = 2ϕ_B − ϕ_in) → diagonal `-2/h²`, RHS `-2ϕ_B/h²`
- Pick `ϕ_B = pout − p^n_B`. If the pressure ghost at the outlet is kept so the face value is
  always `pout`, then `ϕ_B = 0` (state this in the report – ties to report §3.3.2).
- Test: manufactured `ϕ = cos(πx)cos(πy)` (Neumann box) and a Dirichlet-east case → error
  ~h². Also check `A @ ones ≈ 0` for the all-Neumann matrix (nullspace).

### 7A.3 One time step (`solver.step`)
1. `fill_ghosts(u, v, t^n)` – tangential ghosts `u_g = 2g − u_in`, outlet zero-gradient copies.
2. Predictor at interior faces: `u* = u + dt(−conv + ν lap − ∂p/∂x + f)` (same for v).
3. `set_predictor_bc(u*, v*, t^{n+1})` – normal faces = prescribed values (walls 0, inlet profile);
   outlet normal face `u*[-1] = u*[-2]` (extrapolation, **predictor only**); solid faces 0.
4. `rhs = (ρ/dt)·div(u*)` on fluid cells → solve for ϕ.
5. Correct interior faces with `gradient(ϕ)`, **and the outlet face** with `(ϕ_ghost − ϕ_in)/h`.
   Wall/inlet normal faces are *not* corrected (∂ϕ/∂n = 0 there).
6. `p += ϕ`.
7. Return diagnostics: `max|div u*|`, `max|div u^{n+1}|`, `‖Aϕ − b‖∞`.

Key identity to exploit: on the MAC grid with consistent BCs, `div(grad ϕ) = Aϕ` exactly, so
`div u^{n+1} = div u* − (dt/ρ)Aϕ = −(dt/ρ)·residual`.
→ leftover divergence is **exactly** proportional to the Poisson residual. This is the
explanation 7A.4 asks for.

### 7A.4 Verification (`verify_projection.py`)
- Small cavity grid (e.g. 16×16), random or a few physical steps.
- Table: `max|div u*|`, `max|div u^{n+1}|`, Poisson residual for the direct solver (expect ~1e-13).
- Sweep CG `rtol = 1e-2 … 1e-12`; plot max divergence vs residual on log–log → slope 1, offset dt/ρ.

### 7B Lid-driven cavity (`Cavity`)
- Ghosts: top `u[:, -1] = 2U − u[:, -2]`; bottom `u[:,0] = −u[:,1]`; `v[0,:] = −v[1,:]`, `v[-1,:] = −v[-2,:]`.
  Normal faces `u[0,:] = u[-1,:] = 0`, `v[:,0] = v[:,-1] = 0`.
- **Corners (7B.1):** on MAC the lid velocity enters only via ghosts of *interior* u faces
  (i = 1..Nx−1); the corner u faces are side-wall normal faces (= 0). The discontinuity is
  therefore never sampled at a single point – no special treatment needed. Say this explicitly.
- Run Re = 250 (ν = 0.004) on e.g. 64² and 128² (maybe 32² too) until steady.
- Plots: streamlines (interpolate u, v to cell centres → `plt.streamplot`), speed colour map + quiver.
- Centrelines: with Nx, Ny even, x = 0.5 is a u face and y = 0.5 is a v face → read directly, no interpolation.
- Cost note: at 128², `dt ≤ h²/(4ν) ≈ 3.8e-3`, steady by t ≈ 30–40 → ~10⁴ steps. Fine with LU.

### 7C Channel (`Channel`, L=4, H=1, Umax=1, ν=0.01)
- Inlet `u[0, 1:-1] = 4Umax·y(1−y)`, `v` ghost at inlet `v[0,:] = −v[1,:]` (v = 0 at x = 0).
- Walls as cavity bottom. Outlet: `v[-1,:] = v[-2,:]`, `u` outlet face free (see step 3/5).
- ϕ: Neumann everywhere except Dirichlet at the east face.
- IC: fluid at rest (or plug flow) + inlet profile, so convergence to Poiseuille is a real test.
- Exact answer (7C.1): `dp/dx = −8ρνUmax/H² = −0.08`, `Q_in = (2/3)UmaxH`, `Q_out = Q_in`.
- Compare `u(x_k, y)` to the parabola at a few x; L2/max error on two grids (expect ~h²).
- Fluxes: `Q = h·Σ u[face, 1:-1]` at x = 0 and x = L.
- 7C.3: e.g. shorten L or move the outlet, look at the profile distortion near x = L.

### 7D Backward-facing step (`BackStep`, L=6, H=1, Ls=1, Hs=0.5)
- Mask out `i < Ls/h, j < Hs/h`. Poisson builder already skips solid cells.
- Faces between fluid and solid → normal velocity 0 (step top: `v` faces at y = Hs, x < Ls;
  step face: `u` faces at x = Ls, y < Hs).
- Tangential ghosts: the u nodes *inside* the step directly below the step-top row act as
  ghosts: `u_g = −u_above`; likewise v nodes left of the step face: `v_g = −v_right`.
  Everything deeper inside the solid is ignored (zero it after each step for clean plots).
- Inlet only on `Hs < y < H`, profile (9.1).
- Re: state `Uref` and `Lref` clearly (suggest Uref = Umax, Lref = Hs, so ν = 0.01 → Re = 50,
  ν = 0.005 → Re = 100). Run at least two Re.
- Reattachment: sign change of `u` in the first fluid row above the bottom wall (y = h/2) for
  x > Ls, linearly interpolated. Limitations: first row is h/2 off the wall, grid-dependent,
  and only valid at steady state.
- Outlet-length study: L = 6 vs e.g. L = 8 or 10; compare reattachment length and the profile at fixed x.

---

## 4. Order of work / split

1. `poisson.py` + `test_poisson.py`   ✓ done
2. `solver.py` + `Cavity` + `verify_projection.py` (7A.3–7A.4)   ✓ done
3. Cavity runs + `plotting.py` (7B)   ✓ done (figures/cavity_*, output in figures/cavity_output.txt)
4. Channel (7C) – only new things: inlet, outlet Dirichlet ϕ, outlet extrapolation ← next
5. Back step (7D) – only new things: mask + step ghosts
6. Collect numbers/figures into the report.

Each step reuses the previous one, so cavity bugs get fixed before the harder geometries.

## 5. Open questions
- Plain `pin one cell` vs zero-mean bordered system for the cavity nullspace? (Either is fine;
  pick one and justify it in the report.)
- Grid sizes vs. runtime budget – decide after timing one 64² cavity run.
- Do we want a check against Ghia et al. (Re = 100/400) as an extra cavity sanity test? Not required.
