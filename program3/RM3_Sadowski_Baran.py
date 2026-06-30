"""
Program 3 - Rachunek Macierzowy
Normy macierzowe i współczynniki uwarunkowania
"""

import numpy as np
from numpy.linalg import inv, eigvalsh


# ============================ DANE ============================

M = np.array([[4, 9, 2], [3, 5, 7], [8, 1, 6]], dtype=float)
M_inv = inv(M)
p = 3


# ============================ NORMY ===========================


def norma_1(A):
    # ||A||_1 = max po kolumnach z sum wartości bezwzględnych
    return float(np.max(np.sum(np.abs(A), axis=0)))


def norma_inf(A):
    # ||A||_inf = max po wierszach z sum wartości bezwzględnych
    return float(np.max(np.sum(np.abs(A), axis=1)))


def norma_2(A):
    # ||A||_2 = sqrt(lambda_max(A^T A))
    return float(np.sqrt(np.max(eigvalsh(A.T @ A))))


def norma_p(A, p_val, n_samples=200_000, seed=42):
    # ||A||_p estymowane metodą Monte Carlo
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, A.shape[1]))
    num = np.sum(np.abs(X @ A.T) ** p_val, axis=1) ** (1 / p_val)
    den = np.sum(np.abs(X) ** p_val, axis=1) ** (1 / p_val)
    return float(np.max(num / den))


# ============================ WYNIKI ==========================

print("Macierz M:")
print(M)
print(f"\nM^(-1):")
print(np.round(M_inv, 6))

# Norma 1
n1 = norma_1(M)
c1 = n1 * norma_1(M_inv)
print(f"\n||M||_1     = {n1:.12f}")
print(f"cond_1(M)   = {c1:.12f}")

# Norma 2
n2 = norma_2(M)
c2 = n2 * norma_2(M_inv)
print(f"\n||M||_2     = {n2:.12f}")
print(f"cond_2(M)   = {c2:.12f}")

# Norma p
np_val = norma_p(M, p)
cp_val = np_val * norma_p(M_inv, p)
print(f"\n||M||_{p}     ≈ {np_val:.12f}")
print(f"cond_{p}(M)   ≈ {cp_val:.12f}")

# Norma inf
ni = norma_inf(M)
ci = ni * norma_inf(M_inv)
print(f"\n||M||_inf   = {ni:.12f}")
print(f"cond_inf(M) = {ci:.12f}")
