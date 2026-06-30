import numpy as np

N = 27
np.random.seed(42)

def generate_system(n, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.random((n, n))
    A += n * np.eye(n)
    b = rng.random(n)
    return A.copy(), b.copy()

def solve_reference(A, b):
    return np.linalg.solve(A, b)

def gauss_no_pivot(A, b):
    n = len(b)
    A = A.astype(float).copy()
    b = b.astype(float).copy()

    for k in range(n):
        pivot = A[k, k]
        A[k, :] /= pivot
        b[k]    /= pivot

        for i in range(n):
            if i != k:
                factor = A[i, k]
                A[i, :] -= factor * A[k, :]
                b[i]    -= factor * b[k]

    return b

def gauss_partial_pivot(A, b):
    n = len(b)
    A = A.astype(float).copy()
    b = b.astype(float).copy()

    for k in range(n):
        max_row = np.argmax(np.abs(A[k:, k])) + k
        A[[k, max_row]] = A[[max_row, k]]
        b[[k, max_row]] = b[[max_row, k]]

        for i in range(k + 1, n):
            factor = A[i, k] / A[k, k]
            A[i, k:] -= factor * A[k, k:]
            b[i]     -= factor * b[k]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i+1:] @ x[i+1:]) / A[i, i]
    return x

def lu_no_pivot(A):
    n = A.shape[0]
    L = np.eye(n)
    U = A.astype(float).copy()

    for k in range(n):
        for i in range(k + 1, n):
            factor = U[i, k] / U[k, k]
            L[i, k] = factor
            U[i, k:] -= factor * U[k, k:]

    return L, U

def lu_no_pivot_solve(A, b):
    L, U = lu_no_pivot(A)
    n = len(b)
    b = b.astype(float).copy()

    y = np.zeros(n)
    for i in range(n):
        y[i] = b[i] - L[i, :i] @ y[:i]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i+1:] @ x[i+1:]) / U[i, i]

    return x, L, U

def lu_partial_pivot(A):
    n = A.shape[0]
    L = np.eye(n)
    U = A.astype(float).copy()
    P = np.eye(n)

    for k in range(n):
        max_row = np.argmax(np.abs(U[k:, k])) + k
        U[[k, max_row]]    = U[[max_row, k]]
        P[[k, max_row]]    = P[[max_row, k]]
        if k > 0:
            L[[k, max_row], :k] = L[[max_row, k], :k]

        for i in range(k + 1, n):
            factor = U[i, k] / U[k, k]
            L[i, k]  = factor
            U[i, k:] -= factor * U[k, k:]

    return P, L, U

def lu_partial_pivot_solve(A, b):
    P, L, U = lu_partial_pivot(A)
    n = len(b)
    b = b.astype(float).copy()
    pb = P @ b

    y = np.zeros(n)
    for i in range(n):
        y[i] = pb[i] - L[i, :i] @ y[:i]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i+1:] @ x[i+1:]) / U[i, i]

    return x, P, L, U

def verify(name, x_got, x_ref):
    err = np.linalg.norm(x_got - x_ref)
    status = "OK" if err < 1e-8 else "BŁĄD"
    print(f"  {status}  ||x - x_ref|| = {err:.2e}   ({name})")

def verify_lu(name, A, P, L, U):
    err = np.linalg.norm(P @ A - L @ U)
    status = "OK" if err < 1e-8 else "✗ BŁĄD"
    print(f"  {status}  ||PA - LU||   = {err:.2e}   ({name})")

if __name__ == "__main__":
    print(f"  Rozmiar macierzy N = {N}  (miesiąc 10 + dzień 17)")

    A, b = generate_system(N)
    x_ref = solve_reference(A, b)

    print("1. Gauss bez pivotingu")
    x1 = gauss_no_pivot(A, b)
    verify("Gauss no-pivot", x1, x_ref)

    print("\n2. Gauss z pivotingiem częściowym")
    x2 = gauss_partial_pivot(A, b)
    verify("Gauss partial-pivot", x2, x_ref)

    print("\n3. LU bez pivotingu")
    x3, L3, U3 = lu_no_pivot_solve(A, b)
    verify("LU no-pivot (solve)", x3, x_ref)
    P_id = np.eye(N)
    verify_lu("LU no-pivot (A=LU)", A, P_id, L3, U3)

    print("\n4. LU z pivotingiem częściowym")
    x4, P4, L4, U4 = lu_partial_pivot_solve(A, b)
    verify("LU partial-pivot (solve)", x4, x_ref)
    verify_lu("LU partial-pivot (PA=LU)", A, P4, L4, U4)

    print("  \nPrzykładowe podmacierze 5×5 z faktoryzacji LU z pivotingiem:")
    print("  \nL[0:5, 0:5]:")
    print(np.array2string(L4[:5, :5], precision=4, suppress_small=True,
                          prefix="    "))
    print("  \nU[0:5, 0:5]:")
    print(np.array2string(U4[:5, :5], precision=4, suppress_small=True,
                          prefix="    "))
