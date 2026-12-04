"""
Pressure-correction Poisson matrix (Task 7A.2, guidance Section 4).

One unknown per FLUID pressure cell (solid step cells are left out). For each
fluid cell we look at its four faces (guidance table):

    face type                  diagonal     off-diagonal    rhs
    fluid neighbour            -1/hd^2      1/hd^2          0
    Neumann (wall/inlet/step)   0            0              0
    Dirichlet outlet phi = 0   -2/hd^2       0              0

Cavity (all Neumann): A * ones = 0, so phi is only defined up to a constant.
We fix phi = 0 in the first cell: row 0 (and column 0, to keep A symmetric)
is replaced by the identity, and rhs[0] = 0 in the projection step.
"""
import numpy as np
from scipy.sparse import lil_matrix
from boundary import fluid_cells


def Poisson_matrix(N1, N2, h1, h2, problem, Is=0, Js=0):
    fluid = fluid_cells(N1, N2, Is, Js)
    num = -np.ones((N1, N2), dtype=int)       # unknown number of each fluid cell
    num[fluid] = np.arange(fluid.sum())
    A = lil_matrix((fluid.sum(), fluid.sum()))

    ax = 1 / h1**2
    ay = 1 / h2**2

    for i in range(N1):
        for j in range(N2):
            if not fluid[i, j]:
                continue
            k = num[i, j]
            for a, b, c in [(i - 1, j, ax), (i + 1, j, ax), (i, j - 1, ay), (i, j + 1, ay)]:
                if 0 <= a < N1 and 0 <= b < N2 and fluid[a, b]:
                    A[k, num[a, b]] = c                       # fluid neighbour
                    A[k, k] -= c
                elif a == N1 and problem != 'cavity':
                    A[k, k] -= 2 * c                          # outlet: phi = 0
                # otherwise homogeneous Neumann: nothing to add

    # Remove the constant null space for the cavity
    if problem == 'cavity':
        A[0, :] = 0.0
        A[:, 0] = 0.0
        A[0, 0] = 1.0

    return A.tocsc()
