"""Запуск: python main.py --group 1 --variant 1 [--file a.txt | --manual] [--eps 1e-8]"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, RadioButtons

from solvers import METHODS, LinearSystem, gauss
from variants import variants

VERSION = "1.1"


def limits(*arrays, pad=0.1):
    """Власне обчислення меж осей (автомасштабування)."""
    v = np.concatenate([np.ravel(a) for a in arrays])
    v = v[np.isfinite(v)]
    lo, hi = v.min(), v.max()
    d = (
        (hi - lo) * pad if hi - lo > 1e-6 * max(1, abs(hi)) else 0.5
    )  # майже сталі значення
    return lo - d, hi + d


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("значення має бути цілим числом більшим за 0")
    return number


def positive_float(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(
            "значення має бути скінченним числом більшим за 0"
        )
    return number


class App:
    def __init__(self, args):
        self.a, self.n, self.method, self.anim = args, 5, "Гаусс", None
        self.custom_input = bool(args.file or args.manual_system is not None)
        self.fig, self.ax = plt.subplots(figsize=(11, 6))
        self.fig.subplots_adjust(left=0.22, bottom=0.1)
        self.rn = RadioButtons(
            self.fig.add_axes([0.02, 0.65, 0.13, 0.2]), ["5", "10", "20"]
        )
        self.rm = RadioButtons(self.fig.add_axes([0.02, 0.4, 0.13, 0.2]), list(METHODS))
        self.rn.on_clicked(lambda v: self.set(n=int(v)))
        self.rm.on_clicked(lambda v: self.set(method=v))
        if self.custom_input:
            self.rn.ax.set_visible(False)
            self.fig.text(0.02, 0.84, "Розмір задано\nвхідною системою", fontsize=8)
        self.buttons = []
        for y, name, fn in [
            (0.3, "Розв'язок", self.solution),
            (0.22, "Збіжність", self.convergence),
            (0.14, "Анімація", self.animate),
        ]:
            btn = Button(self.fig.add_axes([0.02, y, 0.13, 0.06]), name)
            btn.on_clicked(lambda _, f=fn: f())
            self.buttons.append(btn)
        self.view = self.solution
        self.view()

    def system(self):
        if self.a.file:
            return LinearSystem.from_file(self.a.file)
        if self.a.manual_system is not None:
            return self.a.manual_system
        return LinearSystem.from_variant(self.a.group, self.a.variant, self.n, self.a.d)

    def set(self, n=None, method=None):
        self.n, self.method = n or self.n, method or self.method
        self.view()

    def clear(self):
        if self.anim and self.anim.event_source:
            self.anim.event_source.stop()
        self.anim = None
        self.ax.clear()
        self.ax.set_aspect("auto")

    def run(self, name, s, record=False):
        if name == "Гаусс":
            return gauss(s, record=record)
        return METHODS[name](s, self.a.eps, self.a.max_iter, record)

    @staticmethod
    def reference(s):
        if s.exact is not None:
            return s.exact
        try:
            return np.linalg.solve(s.A, s.b)
        except np.linalg.LinAlgError:
            return None

    def solution(self):
        self.view = self.solution
        self.clear()
        try:
            s = self.system()
            r = self.run(self.method, s)
        except (OSError, ValueError, ZeroDivisionError) as e:
            return self.message(str(e))
        i = np.arange(1, len(s.b) + 1)
        ref = self.reference(s)
        if ref is not None:
            self.ax.plot(i, ref, "ko-", label="точний")
        self.ax.plot(i, r.x, "rx--", label=self.method)
        self.ax.set_xlim(*limits(i))
        self.ax.set_ylim(
            *limits(*(arrays for arrays in (ref, r.x) if arrays is not None))
        )
        note = "" if s.is_dominant() else " | УВАГА: немає діагональної переваги"
        if not r.converged:
            note += " | НЕ ЗБІГСЯ"
        if ref is None:
            note += " | еталонний розв'язок недоступний"
        self.ax.set_title(
            f"n={len(i)}, ітерацій {r.iterations}, нев'язка {s.residual(r.x):.1e}{note}"
        )
        self.ax.set_xlabel("i")
        self.ax.set_ylabel("x_i")
        self.ax.legend()
        self.fig.canvas.draw_idle()

    def convergence(self):
        self.view = self.convergence
        self.clear()
        try:
            s = self.system()
            data = {m: self.run(m, s).residuals for m in ("Якобі", "Зейдель")}
        except (OSError, ValueError, ZeroDivisionError) as e:
            return self.message(str(e))
        for name, res in data.items():
            self.ax.semilogy(np.maximum(res, 1e-17), label=name)
        v = np.maximum(np.concatenate(list(data.values())), 1e-17)
        v = v[np.isfinite(v)]
        self.ax.set_ylim(v.min() / 3, v.max() * 3)
        self.ax.set_xlim(0, max(map(len, data.values())))
        self.ax.set_xlabel("ітерація")
        self.ax.set_ylabel("||Ax-b||")
        self.ax.legend()
        note = "" if s.is_dominant() else " | УВАГА: немає діагональної переваги"
        self.ax.set_title(f"Збіжність, n={len(s.b)}{note}")
        self.fig.canvas.draw_idle()

    def animate(self):
        self.view = self.animate
        self.clear()
        try:
            s = self.system()
            r = self.run(self.method, s, record=True)
        except (OSError, ValueError, ZeroDivisionError) as e:
            return self.message(str(e))
        ref = self.reference(s)

        def frame(k):
            self.ax.clear()
            if self.method == "Гаусс":
                M, p, col = r.history[k]
                top = np.abs(M).max() or 1
                self.ax.imshow(M, cmap="coolwarm", vmin=-top, vmax=top, aspect="auto")
                self.ax.add_patch(
                    plt.Rectangle(
                        (col - 0.5, p - 0.5), 1, 1, fill=False, lw=3, ec="lime"
                    )
                )
                if len(M) <= 10:
                    for (i, j), v in np.ndenumerate(M):
                        self.ax.text(
                            j, i, f"{v:.2f}", ha="center", va="center", fontsize=7
                        )
                note = "" if s.is_dominant() else " | немає діагональної переваги"
                self.ax.set_title(
                    f"Крок {col + 1}: "
                    + (
                        "вибір головного елемента"
                        if k % 2 == 0
                        else "обнулення стовпця"
                    )
                    + note
                )
            else:
                x, i = r.history[k], np.arange(1, len(s.b) + 1)
                if ref is not None:
                    self.ax.plot(i, ref, "ko-", label="точний")
                self.ax.plot(i, x, "ro--", label=f"ітерація {k}")
                arrays = [x] if ref is None else [ref, x]
                self.ax.set_xlim(*limits(i))
                self.ax.set_ylim(*limits(*arrays))
                note = "" if s.is_dominant() else " | немає діагональної переваги"
                self.ax.set_title(self.method + note)
                self.ax.legend(loc="upper left")

        self.anim = FuncAnimation(
            self.fig, frame, frames=len(r.history), interval=700, repeat=False
        )
        self.fig.canvas.draw_idle()

    def message(self, text):
        self.ax.text(
            0.5, 0.5, text, ha="center", transform=self.ax.transAxes, wrap=True
        )
        self.fig.canvas.draw_idle()


def read_manual():
    try:
        n = int(input("n = "))
    except (ValueError, EOFError) as e:
        raise ValueError("n має бути додатним цілим числом") from e
    if n < 1:
        raise ValueError("n має бути більшим за 0")
    print("Введіть рядки: a_i1 ... a_in b_i")
    rows = []
    for i in range(n):
        try:
            fields = input(f"{i + 1}: ").split()
            if len(fields) != n + 1:
                raise ValueError(f"потрібно ввести рівно {n + 1} чисел")
            rows.append([float(value) for value in fields])
        except (ValueError, EOFError) as e:
            raise ValueError(f"Рядок {i + 1}: {e}") from e
    M = np.asarray(rows, dtype=float)
    return LinearSystem(M[:, :-1], M[:, -1])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    p.add_argument("--group", type=int, default=1, choices=[1, 2, 3, 4])
    p.add_argument("--variant", type=positive_int, default=1)
    p.add_argument("--d", type=positive_float, default=1.0)
    p.add_argument("--eps", type=positive_float, default=1e-8)
    p.add_argument("--max-iter", type=positive_int, default=20000)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--file")
    source.add_argument("--manual", action="store_true")
    args = p.parse_args()
    try:
        variant_count = len(variants(5)[args.group])
        if args.variant > variant_count:
            p.error(
                f"для групи {args.group} доступні варіанти від 1 до {variant_count}"
            )
        args.manual_system = read_manual() if args.manual else None
    except ValueError as e:
        p.error(str(e))
    app = App(args)
    plt.show()
