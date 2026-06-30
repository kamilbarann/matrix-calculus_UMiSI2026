import numpy as np
from numpy.linalg import eigh
from scipy.linalg import null_space

np.set_printoptions(precision=4, suppress=True, linewidth=120)

tol = 1e-10


# Funkcje pomocnicze
def pretty_print(M, name):
    rows, cols = M.shape
    print(f"\n{name}  ({rows}×{cols}):")
    print(M)


def eigendecompose_sym(M):
    eigvals, eigvecs = eigh(M)
    order = np.argsort(eigvals)[::-1]
    return eigvals[order], eigvecs[:, order]


def build_sigma(singvals, n, m):
    Sigma = np.zeros((n, m))

    for i in range(min(n, m, len(singvals))):
        Sigma[i, i] = singvals[i]

    return Sigma


def signs_aligned_diff(M1, M2):
    diff = 0.0

    for i in range(M1.shape[1]):
        d_plus = np.linalg.norm(M1[:, i] - M2[:, i])
        d_minus = np.linalg.norm(M1[:, i] + M2[:, i])
        diff += min(d_plus, d_minus) ** 2

    return np.sqrt(diff)


# Macierz A
A = np.array([[1, 2, 0], [2, 0, 2]], dtype=float)

n, m = A.shape

pretty_print(A, "A")


# SVD z AA^T
print("\nSVD z AA^T")

# Macierz AA^T
AAt = A @ A.T
pretty_print(AAt, "A·A^T")

# Wartości własne i macierz U
eigvals_AAt, U = eigendecompose_sym(AAt)

print("\nWartości własne AA^T:")
print(eigvals_AAt)

# Wartości osobliwe
sigmas = np.sqrt(np.maximum(eigvals_AAt, 0))

print("\nWartości osobliwe z AA^T:")
print(sigmas)

pretty_print(U, "U")

# Macierz Sigma
Sigma = build_sigma(sigmas, n, m)
pretty_print(Sigma, "Sigma")

# Rząd macierzy
r = int(np.sum(sigmas > tol))
print(f"\nRząd macierzy: {r}")

# Macierz V
V = np.zeros((m, m))

for i in range(r):
    V[:, i] = (A.T @ U[:, i]) / sigmas[i]

if r < m:
    V[:, r:] = null_space(V[:, :r].T)

pretty_print(V, "V")
pretty_print(V.T, "V^T")

# Rekonstrukcja A
A_rec_I = U @ Sigma @ V.T
err_I = np.linalg.norm(A - A_rec_I)

print(f"\nBłąd rekonstrukcji ||A - U Sigma V^T|| = {err_I:.2e}")


# SVD z A^T A
print("\nSVD z A^T A")

# Macierz A^T A
AtA = A.T @ A
pretty_print(AtA, "A^T·A")

# Wartości własne i macierz V
eigvals_AtA, V2 = eigendecompose_sym(AtA)

print("\nWartości własne A^T A:")
print(eigvals_AtA)

# Wartości osobliwe
sigmas2 = np.sqrt(np.maximum(eigvals_AtA, 0))

print("\nWartości osobliwe z A^T A:")
print(sigmas2)

pretty_print(V2, "V")
pretty_print(V2.T, "V^T")

# Macierz Sigma
Sigma2 = build_sigma(sigmas2, n, m)
pretty_print(Sigma2, "Sigma")

# Rząd macierzy
r2 = int(np.sum(sigmas2 > tol))
print(f"\nRząd macierzy: {r2}")

# Macierz U
U2 = np.zeros((n, n))

for i in range(r2):
    U2[:, i] = (A @ V2[:, i]) / sigmas2[i]

if r2 < n:
    U2[:, r2:] = null_space(U2[:, :r2].T)

pretty_print(U2, "U")

# Rekonstrukcja A
A_rec_II = U2 @ Sigma2 @ V2.T
err_II = np.linalg.norm(A - A_rec_II)

print(f"\nBłąd rekonstrukcji ||A - U Sigma V^T|| = {err_II:.2e}")


# Porównanie
print("\nPorównanie")

# Porównanie wartości osobliwych
print("\nWartości osobliwe:")
print(f"z AA^T:  {sigmas}")
print(f"z A^T A: {sigmas2[: len(sigmas)]}")

# Porównanie macierzy U i V
err_U = signs_aligned_diff(U, U2)
err_V = signs_aligned_diff(V, V2)

print(f"\nRóżnica U po uwzględnieniu znaków: {err_U:.2e}")
print(f"Różnica V po uwzględnieniu znaków: {err_V:.2e}")

# Porównanie rekonstrukcji
print("\nBłędy rekonstrukcji:")
print(f"metoda z AA^T:  {err_I:.2e}")
print(f"metoda z A^T A: {err_II:.2e}")

# Sprawdzenie z numpy
U_np, sig_np, Vt_np = np.linalg.svd(A)

print("\nWartości osobliwe z numpy.linalg.svd:")
print(sig_np)


# Wymiary R(A) i N(A)
print("\nWymiary R(A) i N(A)")

# Rząd, obraz i jądro
rank_A = int(np.sum(sigmas2 > tol))
dim_range = rank_A
dim_null = m - rank_A

print(f"\nLiczba niezerowych wartości osobliwych: {rank_A}")
print(f"dim R(A) = rank(A) = {dim_range}")
print(f"dim N(A) = m - rank(A) = {m} - {rank_A} = {dim_null}")

# Baza N(A)
if dim_null > 0:
    print("\nBaza N(A):")
    print(V2[:, rank_A:])

    # Sprawdzenie bazy N(A)
    for i in range(rank_A, m):
        Av = A @ V2[:, i]
        print(f"A · v_{i + 1} = {Av},  norma = {np.linalg.norm(Av):.2e}")
