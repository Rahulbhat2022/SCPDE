# Task 7 – a simple guide

This file explains Task 7 in plain words: what each subtask wants, the idea behind it,
which code does it, and what came out. Each subtask also says which earlier task
(Tasks 1–6, our report `Bervet_Projekt-2.pdf`) it builds on.

---

## 1. The big picture

### What we solve
The incompressible Navier–Stokes equations: the velocity **u** = (u, v) moves forward in time,
and the pressure p must make sure the flow stays divergence-free (∇·u = 0, no fluid is created
or lost).

### Why we need the projection method (Tasks 1–2)
In Task 1 we saw that a plain explicit update moves the velocity forward but has no equation
for the new pressure, and the new velocity is not divergence-free. So every time step is split
into three parts (Task 2):

1. **Predict:** move the velocity forward with the *old* pressure → u\*. It is *almost* right,
   but ∇·u\* ≠ 0.
2. **Solve for a pressure correction ϕ:** ∇²ϕ = (ρ/Δt) ∇·u\*.
3. **Correct:** u = u\* − (Δt/ρ)∇ϕ, and p = p + ϕ. Now ∇·u = 0.

Think of step 3 as "pushing" the velocity just enough to remove the divergence.

### The MAC grid (Task 4)
Each quantity is stored where it is needed most:

```
        v (top face)
     ┌──────────────┐
     │              │
  u  │      p       │  u
(left│   (centre)   │(right
face)│              │ face)
     └──────────────┘
        v (bottom face)
```

- `p` and `phi`: cell centres, shape `(N1, N2)`
- `u`: left/right faces, shape `(N1+1, N2)`. `u[0]` is the left boundary, `u[-1]` the right one.
- `v`: bottom/top faces, shape `(N1, N2+1)`. `v[:,0]` is the bottom wall, `v[:,-1]` the top wall.

Because u sits on the faces, the divergence of a cell is just "flow out through the 4 faces",
which makes mass conservation exact.

### Ghost values (Task 4.5)
- A velocity that is **normal** to a wall lies *on* the wall, so we just set it (e.g. 0).
- A velocity that is **tangential** to a wall lies *half a cell inside*. So we invent a ghost value
  half a cell *outside* so that the average of the two equals the wall value:
  `ghost = 2·(wall value) − inside` (for a still wall: `ghost = −inside`).

---

## 2. The code in a nutshell

| File | What it does |
|---|---|
| `mac_operators.py` | The derivative formulas from Task 4: gradient, Laplacian, convection, divergence |
| `boundary.py` | The boundary conditions: `velocity_BC` (wall/inlet values) and `ghost_values` |
| `poisson.py` | Builds the matrix for the ϕ equation (`Poisson_matrix`) |
| `solver.py` | One time step (`prediction_step`, `projection_step`), the time step size (`time_step`) and the time loop (`simulate`) |
| `plotting.py` | Plots, fluxes, stream function, reattachment length |
| `test_*.py`, `verify_projection.py` | Checks for 7A |
| `run_cavity.py`, `run_channel.py`, `run_backstep.py` | The three benchmarks (7B, 7C, 7D) |

The code follows the instructor's `project_guidace.pdf` (same function names). One argument,
`problem = 'cavity' | 'channel' | 'backstep'`, selects the boundary conditions.

**One time step in `simulate`:**

```
dt     = time_step(...)                      # how big a step is safe
u*, v* = prediction_step(...)                # 1. predict  (uses ghost_values, velocity_BC)
u, v, p = projection_step(...)               # 2. solve for phi  3. correct
check  : divergence, Poisson residual, mass error, "are we steady yet?"
```

Run everything from the `code/` folder with `../.venv/bin/python <file>.py`.

---

## 3. Subtask by subtask

### 7A.1 – The derivative formulas

- **Goal:** Write separate functions for the gradient, Laplacian, convection and divergence, and
  check that they give values at the right places on the grid.
- **From earlier:** these are exactly the formulas from Task 4.1–4.4 (report §3.4).
- **Code (`mac_operators.py`):**
  - `pressure_gradient`: difference of two neighbouring cell centres, divided by h. The result sits
    on the face between them.
  - `laplacian`: the usual 5-point formula. It needs ghost values at the walls (`ug`, `vg`).
  - `convection`: u·∇u with central differences. v is not stored at a u-face, so it is averaged
    from its 4 neighbours (and the same for u at a v-face).
  - `divergence`: (flow out − flow in) / h in both directions.
- **Test (`test_operators.py`):** put in smooth functions with known derivatives. If the error
  drops by 4× when h is halved (order 2), both the formula and the location are right.
- **Result:** all four operators have order 2.00. The sum of the divergence equals the boundary
  flux to 1e-16, which is the mass balance from Task 5.2.

### 7A.2 – The pressure-correction equation

- **Goal:** A sparse matrix with one unknown per fluid cell and correct boundary conditions for
  ϕ. Explain why ϕ is only defined up to a constant in the cavity.
- **From earlier:** Task 3 gave the boundary conditions:
  - walls and inlet: ∂ϕ/∂n = 0;
  - outlet: ϕ = p_out − pⁿ.

  Task 4.6 gave the ghost formulas.
- **Idea:** for each cell, look at its 4 neighbours:
  - neighbour is fluid → normal 5-point stencil;
  - neighbour is a wall, the inlet or the step → ghost = inside, so the term disappears;
  - neighbour is past the outlet → ghost = −inside (ϕ = 0 on the outlet), so −2/h² extra on the diagonal.
- **Code:** `Poisson_matrix` in `poisson.py` is a double loop over the cells doing exactly this.
- **Why ϕ = 0 at the outlet:** we keep the outlet pressure at p_out = 0 all the time, so
  ϕ = p_out − pⁿ = 0.
- **The constant (cavity):** every boundary has ∂ϕ/∂n = 0, so ϕ and ϕ + C both solve the equation
  (Task 3.4). The constant doesn't matter, because only ∇ϕ is used. We fix ϕ = 0 in the first cell.
- **Speed:** the matrix never changes, so it is factorised once (LU) and reused every step.
- **Result (`test_poisson.py`):** order 2.00 for the cavity, the channel and the step.

### 7A.3 – One full time step

- **Goal:** Predict, solve for ϕ, correct, update p, using consistent boundary conditions and a safe Δt.
- **From earlier:** Task 2 (the method), Task 4.5–4.8 (the discrete version and the algorithm),
  and Task 6 (Δt).
- **Code (`solver.py`):**
  - `prediction_step`:
    - build the ghosts;
    - compute convection, diffusion and ∇p;
    - take one Forward Euler step on the interior faces;
    - apply `velocity_BC`. At the outlet, u is copied from its neighbour (∂u/∂x = 0), in the predictor only.
  - `projection_step`:
    - right-hand side = (ρ/Δt)·div(u\*);
    - solve for ϕ;
    - subtract (Δt/ρ)∇ϕ;
    - also correct the outlet face, so that the outflow can adjust;
    - put the wall values back;
    - set p = p + ϕ.
  - `time_step`: Δt = 0.5 · min(convection limit, diffusion limit, convection–diffusion limit),
    as in the guidance.
  - `simulate`: start from rest and repeat. Stop when the velocity hardly changes
    (E_steady < tolerance).
- **Note on Task 6:** the guidance's Δt rule has an extra limit that eq. (8.3) did not have. For the
  Task 6.2 numbers it gives Δt = 0.004·C instead of 0.01·C. Pressure adds no limit (Task 6.1).

### 7A.4 – Does the projection really work?

- **Goal:** Compare the divergence before and after the projection with the Poisson residual, and
  explain how the two are related.
- **From earlier:** Task 5.1. On the MAC grid "divergence of a gradient" is exactly the Poisson
  matrix, so

  **divergence after projection = (Δt/ρ) × Poisson residual.**

  A perfect solve gives zero divergence; a sloppy solve leaves exactly that much.
- **Code (`verify_projection.py`):** a small 16×16 cavity. Solve ϕ with LU, then with CG at different
  accuracies.
- **Result:**

  | Solver | div before | div after | (Δt/ρ)·residual |
  |---|---|---|---|
  | LU | 3.2e-3 | 1.5e-15 | ~1e-16 |
  | CG, rtol 1e-2 | 3.2e-3 | 5.9e-5 | 5.9e-5 |
  | CG, rtol 1e-6 | 3.2e-3 | 6.3e-10 | 6.3e-10 |
  | CG, rtol 1e-10 | 3.2e-3 | 5.2e-14 | 5.2e-14 |

  The last two columns agree, as predicted.

### 7B – Lid-driven cavity (Re = 250)

- **Setup:** unit square with the top wall moving at U = 1 and ν = 0.004. Grids 32², 64² and 128².
- **Boundary conditions:**
  - all normal velocities are 0;
  - ghosts: −u at the bottom, 2U − u at the lid, −v at the sides;
  - ϕ: ∂ϕ/∂n = 0 everywhere.
- **Corners (7B.1):** the lid speed is only used for the faces *between* the side walls. The corner
  faces belong to the side walls and stay 0. The jump between the lid and the walls is therefore
  never put on one grid point, so no special treatment is needed.
- **Code:** `run_cavity.py`. Streamlines are drawn as contour lines of the stream function, which
  shows the tiny corner vortices that `streamplot` misses.
- **Results:**
  - **Vortices:** one big clockwise vortex at about (0.59, 0.64), plus two small counter-rotating
    vortices in the bottom corners. The bottom-right one is about 50× stronger than the bottom-left one.
  - **Steady state:** reached at t ≈ 34 on all grids.
  - **Grid:** the centreline difference is 3.4e-2 between 32² and 64², and 8.2e-3 between 64² and 128².
    The ratio is 4.1, i.e. second order.
  - **Time step:** halving Δt changes the steady result by only 2e-8. At steady state ϕ = 0, so Δt
    drops out of the equations.
  - **Divergence:** ≤ 1.4e-14.
- **Figures:** `cavity_streamlines_*.png`, `cavity_speed_*.png`, `cavity_centrelines.png`,
  `cavity_divergence_*.png`

### 7C – Channel flow (L = 4, H = 1, Umax = 1, ν = 0.01)

- **Exact answer (7C.1, pen and paper):**
  - **Steps:** fully developed flow means u = u(y) and v = 0. Then p depends on x only, and
    ν u'' = dp/dx / ρ. Integrating twice gives a parabola.
  - **Answer:** dp/dx = −8ρνUmax/H² = −0.08, and Q_in = Q_out = 2/3.
- **Boundary conditions:**
  - inlet: parabola;
  - walls: no-slip;
  - outlet: ∂u/∂x = ∂v/∂x = 0 in the predictor only, and ϕ = 0. The outlet velocity is corrected by
    the projection.
- **Start:** fluid at rest. It turns into the parabola by t ≈ 8.
- **Code:** `run_channel.py`.
- **Results (7C.2):**

  | Grid | Q_in = Q_out | Max error in u | Divergence |
  |---|---|---|---|
  | 32×8 | 0.67188 | 9.9e-3 | 9e-16 |
  | 64×16 | 0.66797 | 3.2e-3 | 2e-15 |
  | 128×32 | 0.66699 | 8.8e-4 | 3e-15 |
  | 256×64 | 0.66675 | 2.3e-4 | 7e-15 |

  - The error is second order (L2 order 1.99).
  - Q_in is not exactly 2/3 because the flux is a midpoint sum (2/3 + h²/3). Q_out always equals
    Q_in exactly, so mass is conserved.
- **Outlet condition (7C.3):**
  - With the parabolic inflow the flow is already developed, so the outlet condition is correct and
    shortening the channel changes almost nothing.
  - To see its limitation we used a *uniform* inflow (switch `CHANNEL_INLET = 'plug'`), so the flow
    is still developing. A short channel then cuts the development off at the outlet: the error is
    7e-2 at the outlet for L = 0.5, against 7e-4 for L = 4. It decays quickly upstream.
  - **What it means:** the condition assumes the flow has stopped changing. That is only true far
    enough downstream.
- **Channel vs cavity:**
  - The channel is open: straight streamlines and a pressure that falls along x.
  - The cavity is closed: the lid drives a circulating vortex, and there is no net flow.
- **Figures:** `channel_streamlines.png`, `channel_speed.png`, `channel_profiles.png`,
  `channel_error.png`, `channel_outlet.png`

### 7D – Backward-facing step (L = 6, H = 1, step 1 × 0.5)

- **Geometry:** the step cells are marked solid (`fluid_cells`). They get no unknown in the Poisson
  matrix, and a face between fluid and solid acts like a wall (∂ϕ/∂n = 0).
- **Boundary conditions on the step:**
  - normal velocity on both step walls, and everything inside the step, is set to 0;
  - tangential: the row of u just under the step top, and the column of v just left of the step face,
    lie inside the solid. We use them as ghosts (= −the fluid value next to them).
  - At the corner the stencil happens to use a value that lies *on* the wall, which is exactly 0. So
    the corner needs nothing extra.
- **Inlet:** a parabola above the step only. **Outlet:** as in the channel.
- **Outlet vs wall:** at a wall the normal velocity is fixed. At the outlet the pressure is fixed and
  the velocity is free to adjust in the projection.
- **Reynolds number:** Re = Umax·Hs/ν, i.e. based on the step height. ν = 0.01, 0.005, 0.0025 give
  Re = 50, 100, 200.
- **Code:** `run_backstep.py`. `reattachment_length` finds where the near-wall u changes from negative
  to positive behind the step.
- **Results:**

  | Re | Reattachment length L_r | Steady at t |
  |---|---|---|
  | 50 | 1.04 | 27 |
  | 100 | 1.80 | 56 |
  | 200 | 3.09 | 148 |

  - **Bubble:** behind the step there is a recirculation bubble. It gets longer roughly in proportion
    to Re.
  - **Mass and divergence:** Q_in = Q_out exactly, and the divergence is ≈ 4e-15.
  - **Grid (Re = 100):** L_r = 1.769, 1.798, 1.810. It converges, but more slowly than second order
    because of the sharp corner.
  - **Outlet position:** L = 4, 6, 10 give the same L_r. With L = 3 the bubble reaches the outlet:
    fluid flows *back in* through the outlet and no reattachment point exists. This shows the outlet
    condition failing.
- **Limits of the L_r estimate:**
  - it uses u half a cell above the wall, not on the wall;
  - it uses linear interpolation;
  - it depends on the grid;
  - it only makes sense at steady state;
  - it needs a long enough domain.
- **Figures:** `backstep_streamlines_Re*.png`, `backstep_speed_Re*.png`, `backstep_divergence.png`

---

## 4. Choices we made (and why)

| Choice | Why |
|---|---|
| Follow the guidance code | It is the instructor's reference, so the code is easy to compare and defend |
| ρ = 1, no body force | Not needed for the benchmarks |
| ϕ = 0 at the outlet | The outlet pressure stays at p_out, so the correction there is 0 |
| Fix ϕ = 0 in one cell (cavity) | Removes the free constant. Column 0 is zeroed too, so the matrix stays symmetric for CG |
| LU factorisation once | The matrix never changes, which makes every step cheap |
| Δt from the guidance, C = 0.5 | Safe and in the suggested range |
| Start from rest | Convergence to steady state is a real test |
| Streamlines as contours of ψ | Shows weak vortices and the step bubble |
| Three grids per benchmark | Lets us measure the order of convergence |
| Uniform inflow test in 7C.3 | The outlet effect only shows when the flow is still developing |
| Re based on the step height | The usual choice for this benchmark |

The printed numbers are saved in `figures/cavity_output.txt`, `figures/channel_output.txt`
and `figures/backstep_output.txt`.
