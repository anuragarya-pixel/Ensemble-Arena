from dataclasses import replace
import unittest

import numpy as np
from sklearn.ensemble import BaggingClassifier, BaggingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from streamlit.testing.v1 import AppTest

from bagging import BASES, REG_BASES, CLASS_DATA, REG_DATA, BagConfig, fit_bag


CLASS = BagConfig(True, "Gaussian blobs", "Decision tree", 500, .29, 25, 42, 50, 50, True, 2)
REG = BagConfig(False, "Double peak", "Decision tree", 200, .08, 25, 42, 50, 75, True)


class BaggingTests(unittest.TestCase):
    def test_independent_fit(self):
        for c in (CLASS, REG):
            run = fit_bag(c)
            tr, te, y = run["train"], run["test"], run["y"]
            x = run["x"].reshape(len(y), -1)
            if c.classification:
                base, bag = DecisionTreeClassifier, BaggingClassifier
            else:
                base, bag = DecisionTreeRegressor, BaggingRegressor
            model = bag(estimator=base(random_state=c.seed), n_estimators=c.estimators,
                        max_samples=c.max_samples, random_state=c.seed)
            model.fit(x[tr], y[tr])
            np.testing.assert_allclose(run["predictions"][1, te], model.predict(x[te]))
            self.assertFalse(np.isin(run["draws"], te).any())
            self.assertTrue(np.any(run["unique"] < c.max_samples))
            for pred, scores in zip(run["predictions"], run["metrics"]):
                if c.classification:
                    self.assertAlmostEqual(scores[0], np.mean(y[te] == pred[te]))
                else:
                    err = y[te] - pred[te]
                    self.assertAlmostEqual(scores[0], 1 - (err**2).sum()/np.sum((y[te]-y[te].mean())**2))
                    self.assertAlmostEqual(scores[1], np.mean(abs(err)))

    def test_all_datasets_and_estimators(self):
        for c, datasets, models in ((CLASS, CLASS_DATA, BASES), (REG, REG_DATA, REG_BASES)):
            for i, name in enumerate(datasets):
                cfg = replace(c, dataset=name, base=models[i % len(models)],
                              estimators=4, bootstrap=False, max_features=1)
                run = fit_bag(cfg)
                self.assertEqual(run["features"].shape, (4, 1))
                self.assertTrue(np.all(run["unique"] == cfg.max_samples))
                self.assertTrue(np.isfinite(run["metrics"]).all())
                if c.classification:
                    self.assertEqual(run["grids"].shape, (2, *run["shape"]))
                else:
                    self.assertEqual(run["curves"].shape, (2, len(run["grid"])))

    def test_features_and_limits(self):
        run = fit_bag(replace(CLASS, bootstrap_features=True, estimators=500))
        self.assertTrue(np.any(run["features"][:, 0] == run["features"][:, 1]))
        with self.assertRaises(ValueError):
            fit_bag(replace(REG, max_samples=151))
        with self.assertRaises(ValueError):
            fit_bag(replace(CLASS, base=BASES[2], max_samples=3))

    def test_ui(self):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        for name, key, tag in (("Bagging classifier", "classifier_bag", "bc"),
                               ("Bagging regressor", "regressor_bag", "br")):
            app.selectbox(key="task").select(name).run()
            self.assertFalse(app.exception)
            app.number_input(key="bag_member").set_value(49).run()
            app.number_input(key=tag+"_estimators").set_value(1).run()
            self.assertTrue(app.info)
            app.checkbox(key=tag+"_boot").uncheck().run()
            app.button(key=tag+"_run").click().run()
            self.assertFalse(app.exception)
            cfg, result = app.session_state[key]
            self.assertEqual(cfg.estimators, 1)
            self.assertEqual(result["unique"][0], cfg.max_samples)
            app.button(key=tag+"_reset").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state[key][0].estimators, 50)
        for task in ("Voting regressor", "Voting classifier"):
            app.selectbox(key="task").select(task).run()
            self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
