"""Усі варіанти завдання: (g(i,j), x*(i,n)), індекси з 1."""

from math import atan, cos, exp, log, sin, sqrt


def near(i, j, v1, v2=0):
    k = abs(i - j)
    return v1 if k == 1 else v2 if k == 2 else 0


one = lambda i, n: 1
two = lambda i, n: 2
idx = lambda i, n: i
inv = lambda i, n: 1 / i
alt = lambda i, n: (-1) ** i
alti = lambda i, n: (-1) ** i * i
frac = lambda i, n: i / n
sq = lambda i, n: i * i / n
rev = lambda i, n: n - i + 1
si = lambda i, n: sin(i)
co = lambda i, n: cos(i)
rt = lambda i, n: sqrt(i)
tri_m = lambda i, j: near(i, j, -1)
tri_p = lambda i, j: near(i, j, 1)
g_sum = lambda i, j: 1 / (i + j)
g_abs = lambda i, j: 1 / abs(i - j)
g_cos = lambda i, j: cos(i + j)
g_prod = lambda i, j: 1 / (i * j)
g_sinp = lambda i, j: sin(i * j)
g_cosp = lambda i, j: cos(i * j)
g_rat = lambda i, j: (i - j) / (i + j)
g_exp = lambda i, j: exp(-abs(i - j))
g_sq = lambda i, j: 1 / (1 + (i - j) ** 2)
g_root = lambda i, j: 1 / sqrt(i + j)
g_hil = lambda i, j: 1 / (i + j - 1)
g_ln = lambda i, j: log(i + j)
g_altf = lambda i, j: (-1) ** (i + j) / (i + j)
g_half = lambda i, j: 0.5 ** abs(i - j)
g_ns = lambda i, j: i / (i + j)


def variants(n):
    """Повертає словник {група: [(g, x*), ...]} для розміру n."""
    return {
        1: [
            (g_sum, one),
            (g_abs, idx),
            (g_cos, alt),
            (g_prod, inv),
            (g_sinp, frac),
            (g_rat, two),
            (g_exp, sq),
            (g_sq, alti),
            (tri_m, si),
            (g_root, rev),
            (g_hil, idx),
            (g_cosp, one),
            (g_ln, inv),
            (g_altf, co),
            (g_half, idx),
            (tri_p, alt),
            (g_ns, one),
        ],
        2: [
            (lambda i, j: sin(i + j), frac),
            (lambda i, j: 1 / (i * i + j * j), idx),
            (lambda i, j: exp(-((i - j) ** 2)), alt),
            (lambda i, j: (i + j) / (i * j), rt),
            (lambda i, j: 1 / (abs(i - j) + 1), sq),
            (lambda i, j: atan(i - j), one),
            (lambda i, j: -1 if abs(i - j) <= 2 else 0, si),
            (lambda i, j: cos(i) * sin(j), frac),
            (lambda i, j: 1 / (i + j) ** 2, idx),
            (lambda i, j: cos(i - j), alt),
            (lambda i, j: sin(i - j), one),
            (lambda i, j: 1 / (2 * i + j), rev),
            (lambda i, j: exp(-(i + j) / n), co),
            (lambda i, j: (-1) ** (i + j), frac),
            (lambda i, j: 0.8 ** abs(i - j), inv),
            (lambda i, j: 1 / (1 + abs(i - j) ** 3), two),
            (lambda i, j: 1 / (i + 2 * j), alti),
            (lambda i, j: log(1 + abs(i - j)), rt),
            (lambda i, j: (j - i) / n, si),
            (lambda i, j: sin(i) * cos(j), sq),
            (lambda i, j: 1 / (i + j + 1), one),
            (lambda i, j: near(i, j, 2, 1), alt),
            (lambda i, j: sqrt(i * j) / n, idx),
            (lambda i, j: 1 / (i * j + 1), co),
        ],
        3: [
            (g_sum, two),
            (g_abs, sq),
            (g_cos, alti),
            (g_prod, si),
            (g_sinp, rev),
            (g_rat, co),
            (g_exp, rt),
            (g_sq, one),
            (tri_m, idx),
            (g_root, alt),
            (g_hil, sq),
            (g_cosp, two),
            (g_ln, si),
            (g_altf, inv),
            (g_half, sq),
            (tri_p, alti),
            (g_ns, two),
        ],
        4: [
            (lambda i, j: sin(i + j), rev),
            (lambda i, j: 1 / (i * i + j * j), sq),
            (lambda i, j: exp(-((i - j) ** 2)), alti),
            (lambda i, j: (i + j) / (i * j), frac),
            (lambda i, j: 1 / (abs(i - j) + 1), rt),
            (lambda i, j: atan(i - j), two),
            (lambda i, j: -1 if abs(i - j) <= 2 else 0, idx),
            (lambda i, j: cos(i) * sin(j), rev),
            (lambda i, j: 1 / (i + j) ** 2, sq),
            (lambda i, j: cos(i - j), alti),
            (lambda i, j: sin(i - j), two),
            (lambda i, j: 1 / (2 * i + j), alt),
            (lambda i, j: exp(-(i + j) / n), inv),
            (lambda i, j: (-1) ** (i + j), rev),
            (lambda i, j: 0.8 ** abs(i - j), si),
            (lambda i, j: 1 / (1 + abs(i - j) ** 3), co),
            (lambda i, j: 1 / (i + 2 * j), one),
            (lambda i, j: log(1 + abs(i - j)), frac),
            (lambda i, j: (j - i) / n, idx),
            (lambda i, j: sin(i) * cos(j), rt),
            (lambda i, j: 1 / (i + j + 1), two),
            (lambda i, j: near(i, j, 2, 1), alti),
            (lambda i, j: sqrt(i * j) / n, sq),
            (lambda i, j: 1 / (i * j + 1), inv),
        ],
    }
