"""Методи розв'язання СЛАР Ax=b. numpy використовується лише для арифметики масивів."""

from dataclasses import dataclass, field

import numpy as np

from variants import variants


@dataclass
class Result:
    x: np.ndarray
    iterations: int = 0
    converged: bool = True
    residuals: list = field(default_factory=list)  # ||Ax-b|| на кожній ітерації
    history: list = field(default_factory=list)  # кроки для анімації


class LinearSystem:
    def __init__(self, A, b, exact=None):
        self.A, self.b = np.array(A, float), np.array(b, float)
        n = len(self.b)
        if self.A.shape != (n, n):
            raise ValueError("Матриця має бути квадратною і відповідати b")
        if not (np.isfinite(self.A).all() and np.isfinite(self.b).all()):
            raise ValueError("Некоректні числа у системі")
        self.exact = None if exact is None else np.array(exact, float)

    @classmethod
    def from_variant(cls, group, number, n, d=1.0):
        g, xs = variants(n)[group][number - 1]
        A = np.array(
            [
                [g(i, j) if i != j else 0 for j in range(1, n + 1)]
                for i in range(1, n + 1)
            ],
            float,
        )
        A += np.diag(np.abs(A).sum(axis=1) + d)  # a_ii = сума |a_ij| + d
        x = np.array([xs(i, n) for i in range(1, n + 1)], float)
        return cls(A, A @ x, x)

    @classmethod
    def from_file(cls, path):
        """Файл: n рядків по n+1 чисел (розширена матриця)."""
        M = np.loadtxt(path, ndmin=2)
        return cls(M[:, :-1], M[:, -1])

    def is_dominant(self):
        diag = np.abs(np.diag(self.A))
        return bool(np.all(diag > np.abs(self.A).sum(axis=1) - diag))

    def residual(self, x):
        return float(np.linalg.norm(self.A @ x - self.b))


def gauss(s, pivot=True, record=False):
    """Метод Гаусса; pivot=True: вибір головного елемента по стовпцю."""
    M = np.column_stack([s.A, s.b])
    n, hist = len(s.b), []
    tiny = 1e-12 * max(np.abs(s.A).max(), 1e-300)
    for k in range(n):
        p = k + int(np.argmax(np.abs(M[k:, k]))) if pivot else k
        if record:
            hist.append((M.copy(), p, k))
        if abs(M[p, k]) <= tiny:
            raise ZeroDivisionError(
                "Матриця вироджена"
                if pivot
                else f"Нульовий головний елемент a[{k + 1},{k + 1}]"
            )
        M[[k, p]] = M[[p, k]]
        for i in range(k + 1, n):
            M[i, k:] -= M[i, k] / M[k, k] * M[k, k:]
        if record:
            hist.append((M.copy(), k, k))
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):  # зворотний хід
        x[i] = (M[i, -1] - M[i, i + 1 : n] @ x[i + 1 :]) / M[i, i]
    return Result(x, history=hist)


def _iterate(s, seidel, eps, max_iter, record):
    if eps <= 0 or max_iter < 1:
        raise ValueError("eps > 0 та max_iter >= 1")
    A, b, n = s.A, s.b, len(s.b)
    D = np.diag(A)
    if np.any(D == 0):
        raise ZeroDivisionError("Нуль на діагоналі: ітераційний метод незастосовний")
    x = np.zeros(n)
    res, hist = [s.residual(x)], [x.copy()]
    for k in range(1, max_iter + 1):
        old = x.copy()
        if seidel:
            for i in range(n):  # одразу використовуємо нові значення
                x[i] = (b[i] - A[i, :i] @ x[:i] - A[i, i + 1 :] @ x[i + 1 :]) / D[i]
        else:
            x = (b - (A @ old - D * old)) / D
        r = s.residual(x)
        res.append(r)
        if record:
            hist.append(x.copy())
        if not np.isfinite(r) or r > 1e100:  # розбіжність
            return Result(x, k, False, res, hist)
        if np.max(np.abs(x - old)) < eps:
            return Result(x, k, True, res, hist)
    return Result(x, max_iter, False, res, hist)


def jacobi(s, eps=1e-8, max_iter=20000, record=False):
    return _iterate(s, False, eps, max_iter, record)


def seidel(s, eps=1e-8, max_iter=20000, record=False):
    return _iterate(s, True, eps, max_iter, record)


METHODS = {"Гаусс": gauss, "Якобі": jacobi, "Зейдель": seidel}
