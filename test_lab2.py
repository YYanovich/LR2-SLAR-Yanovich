import os
import tempfile
import unittest
from argparse import Namespace
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np

from main import App, read_manual
from solvers import LinearSystem, gauss, jacobi, seidel
from variants import variants


class Tests(unittest.TestCase):
    def check(self, method):
        for n in (5, 10, 20):
            s = LinearSystem.from_variant(1, 1, n)
            np.testing.assert_allclose(method(s).x, s.exact, atol=1e-5)

    def test_gauss(self):
        self.check(gauss)

    def test_jacobi(self):
        self.check(jacobi)

    def test_seidel(self):
        self.check(seidel)

    def test_zero_pivot(self):
        s = LinearSystem([[0, 1], [1, 0]], [2, 3])
        with self.assertRaises(ZeroDivisionError):
            gauss(s, pivot=False)
        np.testing.assert_allclose(gauss(s).x, [3, 2])

    def test_singular(self):
        with self.assertRaises(ZeroDivisionError):
            gauss(LinearSystem([[1, 2], [2, 4]], [1, 2]))

    def test_divergence(self):
        s = LinearSystem([[1, 3], [3, 1]], [4, 4])
        self.assertFalse(s.is_dominant())
        self.assertFalse(jacobi(s).converged)
        self.assertFalse(seidel(s).converged)

    def test_all_variants_and_sizes(self):
        for d in (1.0, 0.1):
            for group, options in variants(5).items():
                for number in range(1, len(options) + 1):
                    for n in (5, 10, 20):
                        system = LinearSystem.from_variant(group, number, n, d=d)
                        for method in (gauss, jacobi, seidel):
                            with self.subTest(
                                d=d,
                                group=group,
                                variant=number,
                                n=n,
                                method=method.__name__,
                            ):
                                result = method(system)
                                self.assertTrue(result.converged)
                                np.testing.assert_allclose(
                                    result.x, system.exact, atol=1e-5
                                )

    def test_file_input(self):
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", delete=False
        ) as file:
            file.write("4 1 0 5\n1 5 2 8\n0 2 6 8\n")
            path = file.name
        try:
            system = LinearSystem.from_file(path)
            np.testing.assert_allclose(system.A, [[4, 1, 0], [1, 5, 2], [0, 2, 6]])
            np.testing.assert_allclose(system.b, [5, 8, 8])
        finally:
            os.unlink(path)

    def test_manual_input_and_validation(self):
        with patch("builtins.input", side_effect=["2", "2 1 3", "1 3 4"]):
            system = read_manual()
        np.testing.assert_allclose(system.A, [[2, 1], [1, 3]])
        np.testing.assert_allclose(system.b, [3, 4])
        with (
            patch("builtins.input", side_effect=["2", "2 1"]),
            self.assertRaisesRegex(ValueError, "рівно 3 чисел"),
        ):
            read_manual()

    def test_gui_views_and_animation_frames(self):
        args = Namespace(
            group=1,
            variant=1,
            d=1.0,
            eps=1e-8,
            max_iter=20000,
            file=None,
            manual_system=None,
        )
        app = App(args)
        try:
            app.rn.set_active(1)
            self.assertEqual(app.n, 10)
            app.rm.set_active(1)
            self.assertEqual(app.method, "Якобі")
            for button in app.buttons:
                button._observers.process("clicked", None)
            self.assertIsNotNone(app.anim)
            frame = next(app.anim.new_frame_seq())
            app.anim._func(frame)
        finally:
            if app.anim is not None:
                app.anim._draw_was_started = True
                app.anim.event_source.stop()
            plt.close(app.fig)

    def test_gui_custom_system_sources(self):
        cases = [
            ("example.txt", None),
            (None, LinearSystem([[4, 1, 0], [1, 5, 2], [0, 2, 6]], [5, 8, 8])),
        ]
        for path, manual_system in cases:
            with self.subTest(source="file" if path else "manual"):
                args = Namespace(
                    group=1,
                    variant=1,
                    d=1.0,
                    eps=1e-8,
                    max_iter=20000,
                    file=path,
                    manual_system=manual_system,
                )
                app = App(args)
                try:
                    self.assertTrue(app.custom_input)
                    self.assertFalse(app.rn.ax.get_visible())
                    app.solution()
                    app.convergence()
                    app.animate()
                    self.assertIsNotNone(app.anim)
                finally:
                    if app.anim is not None:
                        app.anim._draw_was_started = True
                        app.anim.event_source.stop()
                    plt.close(app.fig)

    def test_gui_handles_missing_file_and_singular_iterative_system(self):
        with tempfile.TemporaryDirectory() as directory:
            args = Namespace(
                group=1,
                variant=1,
                d=1.0,
                eps=1e-8,
                max_iter=20000,
                file=os.path.join(directory, "missing.txt"),
                manual_system=None,
            )
            app = App(args)
            try:
                self.assertTrue(app.ax.texts)
            finally:
                plt.close(app.fig)

        args = Namespace(
            group=1,
            variant=1,
            d=1.0,
            eps=1e-8,
            max_iter=20000,
            file=None,
            manual_system=LinearSystem([[1, 2], [2, 4]], [3, 6]),
        )
        app = App(args)
        try:
            app.method = "Якобі"
            app.solution()
            self.assertTrue(app.ax.lines)
            self.assertIn("еталонний розв'язок недоступний", app.ax.get_title())
        finally:
            plt.close(app.fig)


if __name__ == "__main__":
    unittest.main()
