import unittest

import numpy as np
from streamlit.testing.v1 import AppTest

from regression import FUNCTIONS, REGRESSORS, RegressionConfig, run_regression


class RegressionTests(unittest.TestCase):
    def test_equal_and_weighted(self):
        for fn in FUNCTIONS:
            cfg = RegressionConfig(function=fn, models=REGRESSORS, trees=12)
            for weights in [(1,)*6, (1, 4, 3, 2, 3, 1)]:
                with self.subTest(fn=fn, weights=weights):
                    data = run_regression(cfg, weights)
                    for field in ("curves", "predictions"):
                        values = data[field]
                        expected = np.average(values[1:], axis=0, weights=weights)
                        np.testing.assert_allclose(values[0], expected)
                    test = data["test"]
                    self.assertEqual(len(test), 20)
                    self.assertEqual(len(set(test) & set(data["train"])), 0)
                    y = data["y"][test]
                    err = y - data["predictions"][:, test]
                    expected = np.column_stack((
                        1 - (err**2).sum(axis=1) / ((y-y.mean())**2).sum(),
                        abs(err).mean(axis=1),
                        np.sqrt((err**2).mean(axis=1)),
                        np.median(abs(err), axis=1)))
                    np.testing.assert_allclose(data["metrics"], expected)

    def test_linear_and_reproducible(self):
        cfg = RegressionConfig(function="Linear", noise=0, outliers=0)
        a = run_regression(cfg, (1, 1, 1))
        b = run_regression(cfg, (2, 1, 1))
        self.assertAlmostEqual(a["metrics"][1, 0], 1.0)
        self.assertAlmostEqual(a["metrics"][1, 1], 0.0)
        np.testing.assert_array_equal(a["test"], b["test"])
        np.testing.assert_allclose(a["predictions"][1:], b["predictions"][1:])

    def test_bad_inputs(self):
        for weights in [(1, 0, 2), (1, 2), (1, -2, 3)]:
            with self.assertRaises(ValueError):
                run_regression(RegressionConfig(), weights)
        with self.assertRaises(ValueError):
            run_regression(RegressionConfig(models=("SVR",)), (1,))

    def test_switching_and_controls(self):
        app = AppTest.from_file("app.py", default_timeout=25).run()
        app.selectbox(key="task").select("Voting regressor").run()
        self.assertFalse(app.exception)
        app.multiselect(key="reg_models").set_value(list(REGRESSORS)).run()
        app.radio(key="reg_average").set_value("Weighted").run()
        app.slider(key="reg_weight_SVR").set_value(4).run()
        app.selectbox(key="reg_function").select("Quadratic").run()
        app.checkbox(key="reg_truth").check().run()
        app.radio(key="reg_plot").set_value("Test points only").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.reg_key[1][1], 4)
        self.assertEqual(app.session_state.reg_run["metrics"].shape, (7, 4))
        app.button[0].click().run()
        self.assertEqual(app.session_state.reg_key[0].seed, 43)
        app.button[1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.reg_key, (RegressionConfig(), (1, 1, 1)))
        app.multiselect(key="reg_models").set_value(["SVR"]).run()
        self.assertTrue(app.info)
        app.selectbox(key="task").select("Voting classifier").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="rule").value, "Hard voting")


if __name__ == "__main__":
    unittest.main()
