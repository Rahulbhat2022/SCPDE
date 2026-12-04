# Task 7 – complete guide to the code and the results

This guide goes through Task 7 of the project (`SCPDE_project.pdf`) subtask by subtask:

- **what** the subtask asks,
- **why** we do it the way we do (with links to our Tasks 1–6 report, `Bervet_Projekt-2.pdf`, and the instructor's `project_guidace.pdf`),
- **which decisions** we took,
- **which code** does it, function by function, with line numbers,
- **what came out** (numbers and figures to use in the report).

All code is in `code/`, all figures and printed outputs in `figures/`.
Line numbers refer to the files as they are now. If you edit a file they may shift a little.

---

## 0. Quick start

```bash
cd code
../.venv/bin/python test_operators.py      # 7A.1  (1 s)
../.venv/bin/python test_poisson.py        # 7A.2  (1 s)
../.venv/bin/python verify_projection.py   # 7A.4  (1 s)
../.venv/bin/python run_cavity.py          # 7B    (~2 min)
../.venv/bin/python run_channel.py         # 7C    (~20 s)
../.venv/bin/python run_backstep.py        # 7D    (~2 min)
```


### File map

| File | Contents | Guidance section |
|---|---|---|
| `mac_operators.py` | `MAC_grid`, `pressure_gradient`, `laplacian`, `convection`, `divergence` | §1–2 |
| `boundary.py` | `fluid_cells`, `velocity_BC`, `ghost_values` (all three benchmarks) | §3.1, §7 |
| `poisson.py` | `Poisson_matrix` | §4 |
| `solver.py` | `time_step`, `prediction_step`, `projection_step`, `simulate` | §3, §5, §6, §9 |
| `plotting.py` | `centre_velocity`, `streamfunction`, `fluxes`, `reattachment_length`, plot functions | §8 |
| `test_operators.py` | convergence test of the operators | 7A.1 |
| `test_poisson.py` | convergence test of the Poisson matrix | 7A.2 |
| `verify_projection.py` | divergence before/after projection vs Poisson residual | 7A.4 |
| `run_cavity.py`, `run_channel.py`, `run_backstep.py` | the three benchmarks | 7B, 7C, 7D |

### How one time step flows through the code

```
simulate()                                   solver.py:89
 ├─ time_step()            Δt                solver.py:11
 ├─ prediction_step()      u*, v*            solver.py:30
 │    ├─ ghost_values()    ug, vg            boundary.py:66
 │    ├─ convection(), laplacian(), pressure_gradient()   mac_operators.py
 │    └─ velocity_BC(predictor=True)         boundary.py:22
 ├─ projection_step()      u^{n+1}, p^{n+1}  solver.py:51
 │    ├─ divergence(u*)    → rhs
 │    ├─ solve_poisson     (LU of Poisson_matrix, poisson.py:21)
 │    ├─ pressure_gradient(phi) → correction (+ outlet face)
 │    └─ velocity_BC(predictor=False)
 └─ diagnostics: max|div u*|, max|div u^{n+1}|, residual, E_mass, E_steady
```

---

## 1. Conventions used everywhere

### 1.1 Array layout (guidance §1, report §3.4)

For an `N1 × N2` grid with `h1 = L/N1`, `h2 = H/N2`:

| Array | Shape | Position of entry `[i, j]` (0-based) |
|---|---|---|
| `p`, `phi` | `(N1, N2)` | cell centre `((i+½) h1, (j+½) h2)` |
| `u` | `(N1+1, N2)` | vertical face `(i h1, (j+½) h2)` |
| `v` | `(N1, N2+1)` | horizontal face `((i+½) h1, j h2)` |
| `ug` | `(N1+1, N2+2)` | `u` plus one ghost row below (`ug[:,0]`) and above (`ug[:,-1]`) |
| `vg` | `(N1+2, N2+1)` | `v` plus one ghost column left (`vg[0]`) and right (`vg[-1]`) |

So `u[0, :]` is the left boundary (x = 0), `u[-1, :]` the right boundary (x = L),
`v[:, 0]` the bottom wall and `v[:, -1]` the top wall.
`u[1:-1, :]` and `v[:, 1:-1]` are the **interior** velocity unknowns where the momentum
equation is solved.

**Why no ghosts are stored:** this is the guidance layout. Ghost values depend on the
boundary condition and are rebuilt from the current velocity every time they are needed
(`ghost_values`), so they can never be out of date.

### 1.2 The `problem` string

`'cavity'`, `'channel'` or `'backstep'`. The boundary functions and the Poisson matrix use
it to choose the boundary conditions. This is how the guidance code is written.

### 1.3 Solid cells (backward-facing step only)

`fluid_cells(N1, N2, Is, Js)` (`boundary.py:15`) returns a boolean array that is `False`
for the step cells `i < Is, j < Js`, where `Is = Ls/h1` and `Js = Hs/h2`.
For the cavity and the channel `Is = Js = 0`, so every cell is fluid.

### 1.4 Other fixed choices

| Choice | Value | Reason |
|---|---|---|
| Density | ρ = 1 | Not given in the task; only ν/ρ-type ratios matter. Kept as a parameter. |
| Body force | f = 0 | All three benchmarks have no body force. |
| Square cells | h1 = h2 | All domains fit (cavity 1×1, channel 4×1, step 6×1 with Ls = 1, Hs = 0.5). The code still uses h1 and h2 separately. |
| Initial condition | fluid at rest, p = 0 | As in the task for the cavity; for channel and step it makes convergence to steady state a real test. |

### 1.5 How Task 7 builds on Tasks 1–6

Task 7 implements and tests the method we derived on paper in Tasks 1–6
(report `Bervet_Projekt-2.pdf`). Every analytical result has a place in the code:

| Earlier task (report section) | What we showed | Where it is in the Task 7 code | Where it is tested |
|---|---|---|---|
| **Task 1** – naive explicit update (§3.1) | A fully explicit Forward Euler update gives no equation for p^{n+1} and does not keep ∇·u = 0, so the pressure has to be coupled to the velocity. | The reason the code is split into a predictor and a projection instead of one explicit update (`prediction_step` + `projection_step`). | 7A.4: max\|∇·u*\| ≈ 3e-3 shows how far the explicit predictor alone is from incompressible. |
| **Task 2** – projection derivation (§3.2, eqs. 3.6–3.12) | u* from (4.3); u^{n+1} = u* − (Δt/ρ)∇ϕ; ∇²ϕ = (ρ/Δt)∇·u*; p^{n+1} = pⁿ + ϕ. | `prediction_step` (eq. 4.3) → `projection_step`: RHS `(rho/dt)*div_star` (eq. 4.5), correction (eq. 4.4), `pn = p + phi` (eq. 4.2). | 7A.4, every run (div after projection ≈ 1e-15). |
| **Task 3.1–3.3** – BCs for ϕ (§3.3, Table 1) | Wall, moving lid, inlet: ∂ϕ/∂n = 0. Outlet: ϕ = p_out − pⁿ. | `Poisson_matrix`: Neumann faces add nothing, outlet faces add −2/h² (ϕ = 0 because the outlet pressure stays p_out). | `test_poisson.py` (all three geometries, order 2). |
| **Task 3.4** – uniqueness (§3.3.3) | All-Neumann: ϕ only up to a constant; compatibility ∫∇·u* = 0; fix one value or the mean. | Cavity: pinned cell `A[0,0] = 1`, `rhs[0] = 0` (`poisson.py` 44–47, `solver.py` 61–62). | Cavity runs: residual ≤ 4e-11, div ≈ 1e-14. |
| **Task 4.1** – pressure gradient (§3.4.1) | (p_{i+1} − p_i)/h at the faces. | `pressure_gradient` (used for ∇p and ∇ϕ). | `test_operators.py` |
| **Task 4.2** – diffusion (§3.4.2) | 5-point Laplacian of u and v at their own faces. | `laplacian` | `test_operators.py` |
| **Task 4.3** – convection (§3.4.3) | Central differences + 4-point averages ū, v̄. | `convection` (`v_at_uloc`, `u_at_vloc`). | `test_operators.py` |
| **Task 4.4** – divergence (§3.4.4) | Net flux through the four faces / cell area. | `divergence` | `test_operators.py` (incl. mass balance) |
| **Task 4.5** – prediction + BCs (§3.4.5, eq. 3.37) | Forward Euler predictor; normal velocity set directly, tangential by ghost = 2g − inside; outlet extrapolation only in the predictor. | `prediction_step`, `velocity_BC`, `ghost_values`. | All benchmarks. |
| **Task 4.6** – discrete Poisson (§3.4.6, eqs. 3.38–3.42) | 5-point equation for ϕ, ghost formulas (3.39)–(3.40), the ϕ + C argument. | `Poisson_matrix` (the guidance face table is exactly (3.39)–(3.40) substituted into (3.38)). | `test_poisson.py` |
| **Task 4.7** – correction (§3.4.7, eqs. 3.43–3.45) | u, v corrected with ∇ϕ, p += ϕ; boundary faces treated like the Poisson operator. | `projection_step` lines 67–81 (outlet face line 75 uses the same ghost ϕ = −inside as the matrix). | 7A.4 |
| **Task 4.8** – algorithm (§3.4.8) | Steps 1–8 of the time loop. | `simulate` (same order: Δt, predictor, Poisson, correction, checks). | All runs |
| **Task 5.1** – discrete incompressibility (§4.1, eqs. 4.1–4.5) | D_h G_h = L_h, so div u^{n+1} = (Δt/ρ)·r. | Shown numerically in `verify_projection.py`; the matrix and the correction use the same boundary treatment so that D_h G_h = L_h really holds. | 7A.4 table: last two columns equal. |
| **Task 5.2** – mass conservation (§4.2, eqs. 4.6–4.12) | Σ div · h² = boundary flux; mass constant if inflow = outflow. | `fluxes`, `E_mass` in `simulate`. | `test_operators.py` part 3; Q_in = Q_out in 7C and 7D (E_mass = 0). |
| **Task 6.1** – no CFL from the Poisson equation (§4.3) | The pressure is elliptic (no time evolution), so it adds no time-step limit. | `time_step` has only convective/diffusive terms, nothing from the Poisson equation. | – |
| **Task 6.2** – numerical Δt (§4.4) | Eq. (8.3): Δt = C·min(0.01, 0.02, 0.01) = 0.01 C for \|u\| = 2, \|v\| = 1, ν = 0.01, h = 0.02. | `time_step` uses the **guidance** rule, which is stricter: for the same numbers it gives min(1/150, 0.01, 0.004) = 0.004, so the new convection–diffusion limit 2ν/(\|u\|² + \|v\|²) is the most restrictive. Worth one sentence in the report: eq. (8.3) alone is not always enough for Forward Euler + central differences. | All runs were stable. |

So the order is: **Tasks 1–2** justify the method, **Task 3** gives the ϕ boundary conditions,
**Task 4** gives every formula in the code, **Task 5** gives the checks we use to verify the code
(7A.4, mass fluxes), and **Task 6** gives the time step. The benchmarks 7B–7D then use all of
it together.

---

## 2. Task 7A.1 – the discrete operators

### What is asked
Separate functions for the divergence, pressure gradient, velocity Laplacians and convection,
tested on a small grid: correct array sizes, values at the correct grid locations.

### Why it looks like this
The formulas are the ones we derived in Task 4 (report §3.4.1–3.4.4, eqs. 3.21–3.33). They are
second-order central differences, evaluated exactly where each quantity is stored on the MAC grid.

### Code (`mac_operators.py`)

| Function | Lines | Formula | What the slicing does |
|---|---|---|---|
| `MAC_grid(L, H, N1, N2)` | 15–37 | – | Returns `h1, h2` and the coordinates of the p-, u- and v-points (`meshgrid` with `indexing='ij'`, so the first index is x). Used by tests and post-processing. |
| `pressure_gradient(p, h1, h2)` | 40–44 | (p_{i+1,j} − p_{i,j})/h1, (p_{i,j+1} − p_{i,j})/h2 (report 3.21–3.22) | Difference of neighbouring cell centres → values at the interior u-faces `(N1-1, N2)` and interior v-faces `(N1, N2-1)`. Also used for the correction `∇ϕ`. |
| `laplacian(u, v, ug, vg, h1, h2)` | 47–57 | 5-point Laplacian (report 3.24–3.25) | `uxx` uses `u` (x-neighbours are real faces), `uyy` uses `ug` (the top/bottom neighbours can be ghosts). Same for v with `vg` in x. |
| `convection(u, v, ug, vg, h1, h2)` | 60–80 | u u_x + v̄ u_y and ū v_x + v v_y (report 3.27–3.32) | Central differences over 2h. `v_at_uloc` is the 4-point average of v around a u-face (report 3.29), `u_at_vloc` the same for u at a v-face (3.31). |
| `divergence(u, v, h1, h2)` | 83–87 | (u_{i+½} − u_{i−½})/h1 + (v_{j+½} − v_{j−½})/h2 (report 3.33) | Net flux out of each cell divided by its area → `(N1, N2)`. |

### Test (`test_operators.py`)
- `fields(N)` (line 28) samples smooth functions on the u-, v- and p-points of a 2×1 domain,
  including the ghost rows/columns (half a cell outside).
- `errors(N)` (line 40) compares every operator with the exact derivative **at the points where
  the operator claims to give values**. If a location were wrong the error would not go to zero.
- Three checks: shapes on a 5×3 grid, convergence for N = 16, 32, 64, and the discrete divergence
  theorem (sum of divergence × cell area = boundary flux, our Task 5.2).

### Result

```
Max error        N=16       N=32       N=64      order
divergence    4.43e-02   1.13e-02   2.83e-03     1.99
gradient      5.02e-03   1.26e-03   3.15e-04     2.00
laplacian     5.34e-01   1.34e-01   3.37e-02     2.00
convection    7.97e-02   2.01e-02   5.04e-03     2.00
Mass balance: |sum(div) h1 h2 - boundary flux| ≈ 1e-16
```
All operators are second order, so sizes and locations are correct.

---

## 3. Task 7A.2 – the pressure-correction Poisson equation

### What is asked
A sparse matrix with one unknown per fluid pressure cell, with the correct boundary conditions
for ϕ. Explain why ϕ is only defined up to a constant when all boundaries are velocity
boundaries, and how we handle it.

### Why it looks like this
- ϕ satisfies ∇²ϕ = (ρ/Δt) ∇·u* (report eq. 3.12 / 3.38).
- Boundary conditions for ϕ (report §3.3, Table 1):
  - wall, moving lid, inlet: the predicted normal velocity already equals the prescribed one,
    so ∂ϕ/∂n = 0 (homogeneous Neumann);
  - outlet with prescribed pressure: ϕ = p_out − pⁿ (Dirichlet).
- Ghost values (report eqs. 3.39–3.40, guidance §4): Neumann → ghost = inside; Dirichlet
  ϕ = g → ghost = 2g − inside. Substituting the ghost into the 5-point formula gives the
  guidance table:

| Face type | Diagonal | Off-diagonal | RHS |
|---|---|---|---|
| fluid neighbour | −1/h² | +1/h² | 0 |
| Neumann (wall, inlet, step face) | 0 | 0 | 0 |
| Dirichlet outlet ϕ = g | −2/h² | 0 | −2g/h² |

### Decisions
1. **ϕ = 0 at the outlet (g = 0).** The outlet pressure value is p_out = 0. Since ϕ = 0 on the
   outlet face at every step, the outlet face pressure stays exactly p_out for all time, so
   g = p_out − pⁿ_out is always 0 (guidance §4: "gϕ = 0 if the outlet pressure is maintained
   at the reference value"). This removes the RHS term.
2. **Solid cells are left out** of the system (only fluid cells get an unknown number). A face
   between a fluid and a solid cell is a Neumann face, so it simply contributes nothing.
3. **Cavity null space: pin ϕ = 0 in the first cell.**
   With only Neumann boundaries every row of A sums to zero, so A·**1** = 0: if ϕ is a solution,
   ϕ + C is too (report eqs. 3.41–3.42). The constant does not change the velocity because
   ∇(ϕ + C) = ∇ϕ. We replace row 0 by "ϕ₀ = 0" and set `rhs[0] = 0` (guidance §4).
   We also zero **column** 0 (not in the guidance). This is allowed because ϕ₀ = 0 anyway, and it
   keeps A symmetric, which we need for the CG solver in 7A.4.
4. **Factorise once.** The matrix depends only on the grid, so `simulate` computes its LU
   factorisation (`scipy.sparse.linalg.splu`) once and reuses it every step (guidance §4, last line).

### Code (`poisson.py`, `Poisson_matrix`, lines 21–49)

| Lines | What happens |
|---|---|
| 22–25 | Fluid mask; `num[i, j]` = unknown number of each fluid cell (−1 for solid); empty `lil_matrix`. |
| 30–34 | Loop over all fluid cells. |
| 35 | The four neighbours (west, east, south, north) with their coefficient 1/h1² or 1/h2². |
| 36–38 | Neighbour is a fluid cell → off-diagonal +c, diagonal −c. |
| 39–40 | Neighbour is past the east boundary and there is an outlet → diagonal −2c (ghost = −inside). |
| 41 | Anything else (wall, inlet, step) is Neumann → nothing added. |
| 44–47 | Cavity only: pin the first cell. |
| 49 | Return in CSC format (what `splu` wants). |

The right-hand side is built in `projection_step` (`solver.py:60–62`):
`rhs = (rho/dt) * div_star[fluid]`, and `rhs[0] = 0` for the cavity.

### Test (`test_poisson.py`)
`error(problem, N)` (line 25) builds the matrix for one geometry, solves with the exact Laplacian
of a known ϕ as right-hand side, and compares. Each test function satisfies ∂ϕ/∂n = 0 on every
Neumann face of its geometry (including the step faces) and ϕ = 0 on the outlet.

```
Max error      N=16       N=32       N=64     order
cavity      3.19e-03   8.02e-04   2.01e-04     2.00
channel     3.03e-03   7.58e-04   1.90e-04     2.00
backstep    1.07e-02   2.72e-03   6.82e-04     2.00
```

---

## 4. Task 7A.3 – one complete time step

### What is asked
(a) intermediate velocity u*, (b) Poisson solve, (c) velocity correction, (d) pressure update,
with consistent boundary conditions and a stable Δt.

### Why it looks like this
This is the Chorin–Temam projection method of report §3.2 / §3.4.8, written exactly as the
guidance algorithm §9.

### 4.1 Velocity boundary conditions (`boundary.py`)

**Rule (report eq. 3.37, guidance §3.1):** the velocity *normal* to a boundary lies on the
boundary and is set directly. The *tangential* velocity lies half a cell inside, so we use a
ghost value half a cell outside such that the average is the wall value:
`ghost = 2·g − inside` (for a stationary wall `ghost = −inside`).

`velocity_BC(u, v, H, U, problem, predictor, Is, Js)` (lines 22–63) sets the **normal** values,
in place:

| Lines | Boundary | Code |
|---|---|---|
| 27–28 | bottom and top walls, all problems | `v[:, 0] = v[:, -1] = 0` |
| 33–34 | cavity side walls | `u[0, :] = u[-1, :] = 0` |
| 39–42 | channel inlet | parabola `4U y/H (1 − y/H)` at the cell-centre heights (or plug flow for the 7C.3 experiment, see §7) |
| 45–46, 58–59 | outlet, **predictor only** | `u[-1, :] = u[-2, :]` (zero gradient) |
| 51–55 | step inlet | parabola only for `Hs < y < H` (eq. 9.1 of the task) |
| 62–63 | step | zero normal velocity on both step walls and everywhere inside the solid |

`ghost_values(u, v, U, problem, Is, Js)` (lines 66–111) returns `ug`, `vg` with the **tangential**
ghost values:

| Lines | Boundary | Ghost |
|---|---|---|
| 80 | bottom wall | `ug[:,0] = −u[:,0]` |
| 83 | left wall / inlet (v = 0) | `vg[0] = −v[0]` |
| 88, 91 | cavity lid (u = U), right wall | `2U − u[:,-1]`, `−v[-1]` |
| 96, 99 | channel/step top wall, outlet (∂v/∂x = 0) | `−u[:,-1]`, `vg[-1] = v[-1]` |
| 105, 109 | step top and step face | see §8 |

### 4.2 Time step (`solver.py`, `time_step`, lines 11–27)
Guidance §6:
Δt = C · min( (|u|max/h1 + |v|max/h2)⁻¹ , 1/(2ν(h1⁻² + h2⁻²)) , 2ν/(|u|²max + |v|²max) ), C = 0.5.

- first term: convective CFL (report §4.3, eq. 8.1);
- second: explicit diffusion, = h²/(4ν) for square cells (report eq. 4.14);
- third: extra convection–diffusion limit from the guidance (Forward Euler + central differences
  is unstable for pure convection, this keeps the cell Péclet number in check).
- A term whose denominator is zero (fluid at rest) is skipped (`np.inf`).
- Δt is recomputed every step because the velocity changes (task §8).

**Decision:** C = 0.5 (middle of the 0.2–0.8 range suggested in the task).

### 4.3 Prediction (`prediction_step`, lines 30–48)
Report eqs. 3.35–3.36, guidance §3:

| Lines | What happens |
|---|---|
| 33 | Ghost values of the old velocity uⁿ. |
| 34–36 | Convection, diffusion and pressure gradient of the old fields. |
| 41–42 | Forward Euler at the interior faces only: `u* = u + Δt(−C − ∇p/ρ + νΔu)`. |
| 46 | `velocity_BC(predictor=True)`: prescribed normal velocities at tⁿ⁺¹, zero-gradient outlet, and zero velocity inside the step (so no momentum equation is effectively solved inside the solid). |

### 4.4 Projection (`projection_step`, lines 51–86)
Report eqs. 3.38, 3.43–3.45, guidance §4–5:

| Lines | What happens |
|---|---|
| 57 | `div_star` = ∇_h·u* (before projection). |
| 60–64 | RHS on the fluid cells, pin for the cavity, solve, put ϕ back on the grid (0 in solid cells). `solve_poisson` is a function argument: `lu.solve` normally, a CG solver in 7A.4. |
| 67–71 | Correct the interior faces: `u = u* − (Δt/ρ) ∂ϕ/∂x`. |
| 74–75 | **Outlet face correction.** With ghost ϕ = −ϕ_inside, ∂ϕ/∂x = −2ϕ/h1, so `u = u* + 2Δt/(ρ h1) ϕ`. Without this the outlet flux could not adjust and the flow would not be divergence free (guidance §5). |
| 78 | `velocity_BC(predictor=False)`: puts back the prescribed normal velocities. This matters for the step: the gradient of ϕ across a fluid/solid face is not zero (ϕ = 0 in the solid), so those faces are reset to 0. It does **not** touch the corrected outlet velocity. |
| 81 | `p^{n+1} = pⁿ + ϕ`. |
| 84 | `div_new` = ∇_h·u^{n+1} (after projection). |

### 4.5 Time loop (`simulate`, lines 89–141)
Guidance §9:

| Lines | What happens |
|---|---|
| 97–107 | Grid sizes, step indices `Is, Js`, zero initial fields, initial BCs, Poisson matrix and its LU factorisation (once). |
| 111–116 | Steps 1–4: Δt (shortened at the end to hit T exactly), prediction, projection. |
| 119–127 | Step 5, verification (guidance §8), stored in `hist` for every step: max\|∇·u*\|, max\|∇·u^{n+1}\|, Poisson residual \|Aϕ − rhs\|, mass error E_mass = \|Q_out − Q_in\|/\|Q_in\|, steady-state indicator. |
| 130–137 | Step 6, advance; print progress; stop at steady state. |
| 139–141 | Return everything in a dict (`res`) for post-processing. |

**Steady-state criterion (decision):** guidance §8,
E_steady = L_ref/(Δt U_ref²) · max(‖u^{n+1} − uⁿ‖∞, ‖v^{n+1} − vⁿ‖∞), with L_ref = H and
U_ref = U (lid speed or U_max). It is a dimensionless rate of change. Tolerances used: 1e-5 for the
cavity, 1e-8 for the channel (see §7), 1e-6 for the step.

---

## 5. Task 7A.4 – verification of the projection

### What is asked
On a small grid: max divergence before and after projection and the Poisson residual. How does the
accuracy of the Poisson solve affect the remaining divergence?

### Why (report §4.1)
On the MAC grid, divergence of the gradient is exactly the 5-point Laplacian (D_h G_h = L_h,
report eq. 4.1), when the boundary faces are treated the same way in both. Then

  ∇_h·u^{n+1} = ∇_h·u* − (Δt/ρ) L_h ϕ = (Δt/ρ)(b − L_h ϕ) = (Δt/ρ) r      (report eq. 4.5)

so the divergence left after projection is **exactly** Δt/ρ times the Poisson residual r.
An exact solve gives a divergence-free field; a sloppy solve leaves proportionally more divergence.

### Code (`verify_projection.py`)
- 16×16 cavity, Re = 250. 50 normal steps from rest so the flow is non-trivial (lines 34–40),
  then one more prediction (lines 43–44).
- The projection is done with the LU solver and with CG stopped at different tolerances
  (`cg_solver`, line 29; CG needs a symmetric positive definite matrix, which is why we keep
  A symmetric and solve with −A).
- `laplacian_neumann` (line 23) computes L_h ϕ with the **original** Neumann stencil, not the matrix
  with the pinned row. Report §4.1 says the residual must be measured on the physical equations.

### Result

```
solver       max|div u*|   max|div u^(n+1)|   max|r|      (dt/rho) max|r|
LU            3.225e-03      1.499e-15    2.906e-14    2.212e-16
CG 1e-01      3.225e-03      1.391e-04    1.827e-02    1.391e-04
CG 1e-02      3.225e-03      5.915e-05    7.771e-03    5.915e-05
CG 1e-04      3.225e-03      6.442e-08    8.464e-06    6.442e-08
CG 1e-06      3.225e-03      6.294e-10    8.270e-08    6.294e-10
CG 1e-08      3.225e-03      5.278e-12    6.934e-10    5.278e-12
CG 1e-10      3.225e-03      5.227e-14    6.866e-12    5.226e-14
CG 1e-12      3.225e-03      1.332e-15    7.963e-14    6.061e-16
```
The last two columns are equal to 3–4 digits, until round-off (~1e-15) is reached. With LU the
divergence drops from 3e-3 to 1.5e-15. In every full run the stored history gives
max\|∇·u^{n+1}\| ≈ 1e-15 – 1e-14 at every step (`figures/*_divergence*.png`, guidance §8 asks
for this plot).

---

## 6. Task 7B – lid-driven cavity

### 7B.1 Boundary conditions and the corners
- Normal velocities: all zero (`velocity_BC`, lines 27–28 and 33–34).
- Tangential ghosts (`ghost_values`): bottom `−u`, lid `2U − u`, side walls `−v`
  (lines 80, 83, 88, 91). Guidance §7 gives exactly these.
- ϕ: Neumann everywhere, pinned first cell.
- **Upper corners (what to write):** on the MAC grid the lid velocity is never imposed at a corner
  point. The u-values at x = 0 and x = 1 are side-wall **normal** velocities and stay 0. The lid
  enters only through the ghost values above the **interior** u-faces (i = 1 … N1−1). So the
  discontinuity between the moving lid and the stationary walls is never sampled at a single grid
  point and needs no special treatment (guidance §7: "keep the sidewall normal velocities zero and
  apply the moving-lid condition at interior tangential velocity locations"). The jump is still
  felt by the flow as a large gradient in the corner cells; it is smoothed over one cell.

### 7B.2 Runs (`run_cavity.py`)
U = 1, ν = 0.004 (Re = 250), grids 32², 64², 128² (decision: three grids so we can estimate the
order of convergence; the task requires at least two).

| Function / lines | What it does |
|---|---|
| `cavity(N, C)` (23) | `simulate('cavity', …)` to steady state, tol = 1e-5. |
| `vortex(psi, h, region)` (37) | Finds vortex centres as extrema of the stream function: minimum (clockwise main vortex, ψ < 0), maximum in the bottom-left / bottom-right quarter (counter-clockwise corner vortices, ψ > 0). |
| loop 49–67 | Run each grid, print divergence/residual and vortex centres, save streamlines, speed + arrows, divergence history. `small` levels (line 61) are added so the very weak corner vortices show in the contour plot. |

Post-processing helpers (`plotting.py`):
- `centre_velocity` (11): averages u and v to the cell centres (guidance §8).
- `streamfunction` (21): ψ with u = ∂ψ/∂y, integrated upwards from ψ = 0 on the bottom wall.
- `plot_streamlines` (66): streamlines = contour lines of ψ. **Decision:** we use ψ contours
  instead of `plt.streamplot` (which the guidance suggests as an option) because streamplot does
  not show the weak corner vortices; contour lines of ψ are exactly the streamlines.
- `plot_speed` (81): colour map of |u| at the cell centres with arrows (every k-th point).
- `plot_divergence` (100): max\|∇·u*\| and max\|∇·u^{n+1}\| against the step number.

Figures: `cavity_streamlines_{32,64,128}.png`, `cavity_speed_{N}.png`, `cavity_divergence_{N}.png`.

| Grid | Main vortex | Bottom-left vortex | Bottom-right vortex | max\|div\| | steady at t |
|---|---|---|---|---|---|
| 32² | (0.594, 0.656), ψ = −0.103 | (0.062, 0.031), ψ = 8.4e-6 | (0.906, 0.125), ψ = 2.8e-4 | 2.9e-15 | 35.4 |
| 64² | (0.578, 0.641), ψ = −0.109 | (0.047, 0.031), ψ = 5.5e-6 | (0.906, 0.125), ψ = 2.6e-4 | 6.6e-15 | 34.0 |
| 128² | (0.586, 0.641), ψ = −0.110 | (0.039, 0.039), ψ = 4.8e-6 | (0.898, 0.117), ψ = 2.6e-4 | 1.4e-14 | 33.7 |

**What to write:** one large clockwise primary vortex, its centre above and to the right of the
cavity centre (pushed towards the lid and downstream by the lid motion); two weak counter-clockwise
secondary vortices in the bottom corners, the bottom-right one ~50× stronger than the bottom-left;
no top-left vortex at this Re.

### 7B.3 Steady state, centrelines, grid and time step
- **Steady state:** E_steady < 1e-5 (see §4.5). All grids reach it at t ≈ 34.
- **Centrelines** (`centrelines`, line 27): with N even, x = 0.5 is a u-face and y = 0.5 is a
  v-face, so u(0.5, y) and v(x, 0.5) are read directly from the arrays (no interpolation); the wall
  values are added at the ends. Figure: `cavity_centrelines.png`.
- **Grid influence** (`difference`, line 81): max difference of the centreline profiles
  32 vs 64: 3.4e-2, 64 vs 128: 8.2e-3, ratio 4.1 → second-order convergence. The 32² grid
  underestimates the velocity peaks; 64² and 128² nearly overlap.
- **Time-step influence:** 64² with C = 0.25 instead of 0.5 → centreline difference 2.4e-8.
  Explanation: at steady state ϕ = 0 and u* = uⁿ = u^{n+1}, so the steady discrete equations
  do not contain Δt. Δt only affects the transient and the stability. This holds because the
  predictor uses the old pressure pⁿ (incremental pressure correction).
- **Divergence:** max\|div\| 3e-15 – 1.4e-14 on all grids (round-off).

---

## 7. Task 7C – channel flow

### 7C.1 Exact solution (pen and paper, what to write)
For fully developed flow ∂u/∂x = 0, so continuity gives ∂v/∂y = 0 and with v = 0 at the walls
v ≡ 0. The y-momentum equation then gives ∂p/∂y = 0, so p = p(x). The x-momentum equation
reduces to ν u'' = (1/ρ) dp/dx. The left side depends only on y and the right side only on x,
so both are a constant G. Integrating twice with u(0) = u(H) = 0:

  u(y) = −(1/(2ρν)) (dp/dx) y (H − y).

Matching the inlet u = 4U_max y/H (1 − y/H):  **dp/dx = −8ρνU_max/H² = −0.08**,
p(x) = p_out + 8ρνU_max (L − x)/H². **Q_in = ∫ u dy = (2/3) U_max H = 0.6667**, and with
impermeable walls Q_out = Q_in (report §4.2, eq. 4.12).

### 7C (9) Boundary conditions
Guidance §7 / report §3.3:
- inlet: parabolic u (`velocity_BC` line 40), v = 0 by ghost `vg[0] = −v[0]`;
- walls: v = 0, tangential ghosts `−u`;
- outlet: ∂u/∂x = 0 **in the predictor only** (line 46), ∂v/∂x = 0 by ghost `vg[-1] = v[-1]`,
  ϕ = 0 (Dirichlet) in the Poisson matrix, the outlet face is corrected in the projection
  (`solver.py` line 75) and never overwritten afterwards.
- ϕ: Neumann at inlet and walls (the predicted normal velocity already satisfies the BC there).
- **Initial condition (decision):** fluid at rest, inlet profile prescribed. The first projection
  makes it divergence free (the whole channel starts to move at once); it then develops into the
  Poiseuille profile in about t ≈ 7–9.

Figures: `channel_streamlines.png`, `channel_speed.png` (L = 4, H = 1, U_max = 1, ν = 0.01,
128×32 cells). **Difference to the cavity (what to write):** the channel is an open, through-flow
problem: straight parallel streamlines, no closed vortices, the velocity profile is set by the
inflow and the walls, and the pressure drops linearly along x to push the fluid through. The
cavity is closed: no net flux, the fluid is driven by shear from the lid and recirculates.

### 7C.2 Comparison with Poiseuille, grid study (`run_channel.py`, lines 37–54)
**Decision:** steady tolerance 1e-8 (line 23). With 1e-5 the remaining transient error could be of
the same size as the discretisation error on the fine grids, which would spoil the order
estimate. Grids 8, 16, 32, 64 cells per unit length.

The error is taken at all u-points against u_exact(y) (max norm and discrete L2 norm
√(h1h2 Σ e²)).

```
N/unit  grid      Q_in      Q_out     E_mass   max|div|   max err u  L2 err u   max err p
    8    32x8    0.671875  0.671875  0.0e+00  8.7e-16   9.88e-03   1.14e-02   1.35e-02
   16    64x16   0.667969  0.667969  0.0e+00  1.8e-15   3.17e-03   3.06e-03   4.36e-03
   32   128x32   0.666992  0.666992  0.0e+00  3.4e-15   8.84e-04   7.79e-04   1.48e-03
   64   256x64   0.666748  0.666748  0.0e+00  7.1e-15   2.33e-04   1.96e-04   5.53e-04
order (max):  1.64 1.84 1.93       order (L2):  1.89 1.97 1.99
```
- Second-order convergence of u and p. Figures `channel_profiles.png` (computed points on the
  exact parabola at x = 0.5, 2, 4 on the coarsest grid) and `channel_error.png` (log–log, slope 2).
- **Why Q_in ≠ 2/3 exactly:** Q_in = h2 Σ u at the cell-centre heights is the midpoint rule
  applied to the parabola, which equals 2/3 + h²/3. Q_out equals Q_in to all digits, E_mass = 0:
  mass is conserved to round-off. This is the discrete divergence theorem (report §4.2): the
  projection makes every cell divergence free, so the total outflow equals the inflow.
- Where does the error come from? It is almost the same at every x (not concentrated at the
  outlet). It comes from the second-order wall ghost formula ghost = −inside, which is not exact for
  a parabola.

### 7C.3 Influence of the outlet boundary condition (lines 84–112)
**Experiment design (decision):**
1. With the parabolic inflow the flow is already fully developed, so ∂u/∂x = 0 is exactly right and
   shortening the channel (L = 1, 2 vs 4) changes the solution by ≤ 1.4e-4. This shows the outlet
   condition is harmless **when the flow is developed**, but it does not show its limitation.
2. To show the limitation we use a uniform (plug) inflow with the same flux (u = 2/3 U_max). We
   added the switch `CHANNEL_INLET` in `boundary.py` (line 12, used at line 41). The flow then
   develops along the channel, so at a short outlet ∂u/∂x ≠ 0 in reality. We compare L = 0.5, 1, 2, 4
   with a long channel L = 8.

```
plug inflow: max |u - u(L=8)| at the same x
  L = 0.5:  at x = L/2: 1.1e-02   at the outlet x = L: 7.0e-02
  L = 1.0:  at x = L/2: 1.2e-03   at the outlet x = L: 2.5e-02
  L = 2.0:  at x = L/2: 1.4e-05   at the outlet x = L: 6.8e-03
  L = 4.0:  at x = L/2: 2.9e-09   at the outlet x = L: 7.3e-04
```
Figure `channel_outlet.png`: the centreline velocity of each short channel follows the long one
and then flattens just before its outlet.

**What to write:** a real open boundary has no physical condition; the flow would just continue.
Prescribing p = p_out and ∂u/∂x = ∂v/∂x = 0 assumes the flow is fully developed and the pressure is
uniform across the outlet. That is only true far downstream. If the outlet is placed where the flow
still changes, the condition forces the profile to stop developing, and the error spreads a short
distance upstream (decaying quickly, ~1e-2 → 1e-9 at mid-channel). So the outlet must be placed far
enough downstream. Also: the zero-gradient condition is used only in the predictor; the corrected
outlet velocity comes from the projection (it must stay free, otherwise mass would not balance).

---

## 8. Task 7D – backward-facing step

### 7D.1 Geometry and boundary conditions
L = 6, H = 1, Ls = 1, Hs = 0.5. With N cells per unit length (N even) Ls/h and Hs/h are integers,
so the step boundaries lie on grid faces (`Is = Ls/h1`, `Js = Hs/h2`, `simulate` line 98).

**Solid cells and the Poisson equation:** `fluid_cells` marks i < Is, j < Js as solid.
`Poisson_matrix` gives unknowns only to fluid cells; a fluid–solid face is Neumann
(the formal ghost ϕ in the solid equals the fluid neighbour, so it drops out).

**Normal velocity on the step** (`velocity_BC` lines 62–63): `u[:Is+1, :Js] = 0` includes the
vertical step wall (u at x = Ls, y < Hs) and every u-point inside the solid;
`v[:Is, :Js+1] = 0` includes the horizontal step wall (v at y = Hs, x < Ls) and v inside the solid.
Because this is called after the prediction and after the correction, no momentum equation is
effectively solved inside the solid (guidance §7).

**Tangential no-slip on the step** (`ghost_values` lines 105 and 109):
- step top y = Hs: the u-row just below the wall lies inside the solid (`ug` row `Js` = `u` row
  `Js−1`), half a cell below the wall. It is used as the ghost: `ug[1:Is, Js] = −ug[1:Is, Js+1]`
  for the faces strictly above the step top;
- step face x = Ls: the v-column just left of the wall (`vg` column `Is` = `v` column `Is−1`) is
  the ghost: `vg[Is, 1:Js] = −vg[Is+1, 1:Js]`.
- **Corner (what to write):** the stencil of the u-face at x = Ls just above the step corner uses
  `u[Is, Js−1]`, which is on the vertical step wall, so its value is the true wall value 0 (not a
  ghost). Likewise the v-face just right of the corner uses `v[Is−1, Js]` on the step top = 0.
  So near the corner the stencils automatically use correct wall values and no extra treatment is
  needed (guidance: "construct ghost values locally for each stencil, if needed").

**Inlet:** parabola (task eq. 9.1) only for Hs < y < H (lines 51–55); below Hs the inlet is the
step's left side (inside the solid, u = 0).

**Open outlet vs impermeable walls (what to write):** on a wall the normal velocity is fixed and
∂ϕ/∂n = 0, so the projection never changes it. At the outlet the pressure is fixed (ϕ = 0, Dirichlet),
and the normal velocity is *free*: it is corrected by the projection (`solver.py` line 75) so that
the outflow balances the inflow. The zero-gradient condition is only a guess for the predictor.

### 7D.2 Runs (`run_backstep.py`)
**Reynolds number (decision):** Re = U_ref L_ref/ν with U_ref = U_max = 1 and L_ref = Hs = 0.5
(the step height, the usual length scale for this problem). ν = 0.01, 0.005, 0.0025 →
Re = 50, 100, 200. Grid 192×32 (32 cells per unit length), tol = 1e-6.

| Function / lines | What it does |
|---|---|
| `backstep(N, nu, L)` (23) | `simulate('backstep', …)` with Ls = 1, Hs = 0.5. |
| `report(res, label)` (29) | Prints L_r, Q_in, Q_out, E_mass, max\|div\|. |
| loop 39–51 | Three Reynolds numbers, streamline and speed figures. `bubble` levels (line 46, fractions of min ψ) are added so the recirculation bubble shows up in the contour plot. |
| `reattachment_length` (`plotting.py:39`) | Near-wall u (first u-row, y = h2/2) for x > Ls: finds u_a < 0 followed by u_b > 0 and interpolates x_r = x_a − u_a (x_b − x_a)/(u_b − u_a) (guidance §8); L_r = x_r − Ls. |

Figures: `backstep_streamlines_Re{50,100,200}.png`, `backstep_speed_Re{…}.png`,
`backstep_divergence.png`.

```
Re = 50    steady t = 27.4   L_r = 1.044
Re = 100   steady t = 55.9   L_r = 1.798
Re = 200   steady t = 147.5  L_r = 3.090
```
**What to write:** the flow separates at the step corner; a clockwise recirculation bubble fills the
corner behind the step; the main stream spreads out to the full height and becomes a Poiseuille-like
profile downstream. The bubble length grows roughly linearly with Re (L_r/Hs ≈ 2.1, 3.6, 6.2), and
the time to steady state grows too (weaker viscous damping). At these Re no second recirculation
appears on the upper wall (the near-wall u on the top wall stays positive).

### 7D.3 Mass, divergence, outlet location, reattachment
- **Mass and divergence:** Q_in = Q_out to all digits (E_mass = 0) and max\|div\| ≈ 4e-15 in all
  runs. Q_in = 0.333984 instead of 1/3 for the same midpoint-rule reason as in the channel.
- **Grid influence on L_r (Re = 100):** 96×16: 1.769, 192×32: 1.798, 384×64: 1.810. Changes
  0.028 then 0.012 (ratio ≈ 2.4, i.e. slower than second order; converging to about 1.82).
- **Outlet location (Re = 100, 32 cells per unit length):**

```
  L = 3   L_r = nan    max|u - u(L=10)| at x=2.5: 6.1e-02   min u at outlet: -6.3e-03 (backflow)
  L = 4   L_r = 1.798                              2.7e-05                     2.1e-02
  L = 6   L_r = 1.798                              2.6e-06                     3.0e-02
  L = 10  L_r = 1.798                              0                           3.1e-02
```
  With L ≥ 4 the outlet location does not matter (same L_r to 3 decimals). With L = 3 the bubble
  (which would end at x ≈ 2.8) reaches the outlet: fluid flows **into** the domain through the lower
  part of the outlet, no reattachment point exists inside the domain, and the solution upstream is
  changed by 6e-2. This is a clear example of the limitation of the zero-gradient/fixed-pressure
  outlet: it is only valid if the flow leaving the domain is smooth and unidirectional.
- **Limitations of the reattachment estimate (what to write):**
  1. it uses u at y = h2/2, not on the wall itself; the sign change of the wall shear stress is
     approximated by the sign change of the first interior value;
  2. linear interpolation between two faces, so the position is only resolved to within a fraction of h1;
  3. it depends on the grid (above) – partly because of the sharp step corner, where the solution is
     not smooth, which lowers the convergence order;
  4. it is only meaningful at steady state;
  5. it depends on the outlet being far enough downstream (L = 3 case).

---

## 9. Decision log

| # | Decision | Where | Why |
|---|---|---|---|
| 1 | Follow the guidance code (names, layout, `problem` string) | all files | It is the instructor's reference; easy to compare and to defend. |
| 2 | ρ = 1, f = 0, square cells | `simulate` | Not given / not needed in the benchmarks. |
| 3 | ϕ = 0 at the outlet | `Poisson_matrix` line 40, `projection_step` line 75 | Outlet pressure kept at p_out = 0, so ϕ_B = p_out − pⁿ_B = 0 (report §3.3.2). |
| 4 | Pin ϕ in the first cell, also zero column 0 | `poisson.py` 44–47 | Remove the constant null space; symmetric matrix for CG. |
| 5 | LU factorisation once | `simulate` line 107 | Matrix does not change; a solve is then very cheap. |
| 6 | Solid cells removed from the Poisson system | `Poisson_matrix` | Required in 7D; keeps the matrix small. |
| 7 | Δt from the guidance, C = 0.5 | `time_step` | Three restrictions; middle of the suggested range. |
| 8 | E_steady with L_ref = H, U_ref = U | `simulate` line 120 | Guidance §8; tolerances 1e-5 / 1e-8 / 1e-6. |
| 9 | Fluid at rest initially | `simulate` 102–105 | Task (cavity); real test of convergence to steady state (channel, step). |
| 10 | Streamlines as contours of ψ | `plot_streamlines` | Shows weak corner vortices and the step bubble. |
| 11 | Three grids per benchmark | run scripts | Order of convergence can be estimated. |
| 12 | Plug-inflow experiment for 7C.3 | `CHANNEL_INLET` | Developing flow is needed to see the outlet effect. |
| 13 | Re based on U_max and step height Hs | `run_backstep.py` | Usual choice for this benchmark; stated clearly as the task asks. |

### Small differences from the guidance snippets
- `Poisson_matrix` numbers only fluid cells (guidance snippet numbers all cells, `k = i + N1 j`),
  because 7D requires excluding solid cells. For cavity and channel the result is the same matrix
  up to ordering.
- Column 0 is zeroed as well as row 0 for the cavity (keeps symmetry).
- `velocity_BC`, `ghost_values`, `prediction_step`, `projection_step` have extra arguments
  `Is, Js` for the step; `projection_step` also returns `rhs` and `phi` for the diagnostics.
- `predictoin_step` (typo in the guidance) is called `prediction_step`.

---

## 10. Checklist for the report

| Subtask | Text to write | Numbers / figures |
|---|---|---|
| 7A.1 | Operators and their locations (refer to report §3.4) | convergence table (§2 above) |
| 7A.2 | BC table for ϕ, null space and pinning | Poisson convergence table (§3) |
| 7A.3 | Algorithm (guidance §9), Δt choice | – |
| 7A.4 | div(u^{n+1}) = (Δt/ρ) r, why | table in §5, divergence history figures |
| 7B.1 | Corner argument (§6) | – |
| 7B.2 | Vortex description | streamline and speed figures, vortex table |
| 7B.3 | Steady criterion, grid & Δt influence | `cavity_centrelines.png`, ratio 4.1, 2.4e-8 |
| 7C.1 | Poiseuille derivation, dp/dx, Q | – |
| 7C (9) | BCs, initial condition, channel vs cavity | channel streamline and speed figures |
| 7C.2 | Error vs exact, two+ grids, fluxes | grid table, `channel_profiles.png`, `channel_error.png` |
| 7C.3 | Why the outlet condition is approximate | plug-inflow table, `channel_outlet.png` |
| 7D.1 | Solid cells, step-wall BCs, corner, outlet vs walls | – |
| 7D.2 | Re definition, bubble description, Re dependence | step figures, L_r table |
| 7D.3 | Fluxes, divergence, outlet location, reattachment + limitations | grid table, outlet table |
