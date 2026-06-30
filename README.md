# Matrix Calculus

Numerical linear algebra programs for the *Matrix Calculus* (Rachunek Macierzowy)
course at AGH University of Science and Technology. Each program implements a
classic algorithm from scratch with NumPy and verifies it against a reference
(`numpy.linalg`) implementation.

## Programs

- **`program2/` — Linear systems: Gaussian elimination & LU decomposition**
  Gaussian elimination without pivoting and with partial pivoting, plus LU
  decomposition (with and without pivoting). Solutions are validated by the
  residuals `||x − x_ref||` and `||PA − LU||`.

- **`program3/` — Matrix norms & condition numbers**
  Induced matrix norms (1, ∞, 2, and a sampled p-norm) and the corresponding
  condition numbers of a matrix.

- **`program4/` — Singular Value Decomposition (SVD)**
  SVD built from the symmetric eigendecompositions of `A·Aᵀ` and `Aᵀ·A`,
  reconstructing the `U`, `Σ`, `Vᵀ` factors.

## Stack

- **Python ≥ 3.14**, managed with [`uv`](https://docs.astral.sh/uv/)
- **NumPy**

## Setup

```bash
uv sync
```

## Running

```bash
uv run python program2/RM2_Sadowski_Baran.py
uv run python program3/RM3_Sadowski_Baran.py
uv run python program4/RM4_Sadowski_Baran.py
```

## Authors

Joint coursework by **Sadowski** and **Baran**.
