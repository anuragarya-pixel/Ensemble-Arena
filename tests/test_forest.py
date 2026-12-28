import unittest
from dataclasses import replace

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from streamlit.testing.v1 import AppTest

from forest import FOREST_DATASETS, ForestConfig, fit_forest, inspect_tree


class ForestTests(unittest.TestCase):
    def test_default_against_independent_model(self):
        run = fit_forest(ForestConfig())
        x, y, tr, te = (run[key] for key in ("x", "y", "train", "test"))
        self.assertEqual((len(tr), len(te)), (375, 125))
        self.assertFalse(set(tr) & set(te))
        ref = RandomForestClassifier(n_estimators=100, max_features=2, bootstrap=True,
                                     max_samples=170, random_state=42, n_jobs=1)
        ref.fit(x[tr], y[tr])
        np.testing.assert_array_equal(run["predictions"][te], ref.predict(x[te]))
        np.testing.assert_allclose(run["probabilities"][te], ref.predict_proba(x[te]))
        self.assertAlmostEqual(run["scores"][0], ref.score(x[te], y[te]))
        self.assertEqual(run["matrix"].sum(), len(te))
        self.assertEqual(run["model"].estimators_samples_[0].size, 170)
        self.assertAlmostEqual(run["importance"].sum(), 1.)

    def test_data_and_feature_modes(self):
        for i, name in enumerate(FOREST_DATASETS):
            with self.subTest(name=name):
                mode = (1, 2, "sqrt", "log2", None, 1)[i]
                run = fit_forest(ForestConfig(data=name, max_features=mode, trees=5,
                                              max_samples=45, depth=5, min_leaf=2))
                np.testing.assert_allclose(run["probabilities"].sum(axis=1), 1.)
                expected = 2 if mode in (None, 2) else 1
                self.assertEqual(run["model"].estimators_[0].max_features_, expected)
                self.assertEqual(run["matrix"].shape, (3, 3) if name == "Iris" else (2, 2))
                tree = inspect_tree(run, 4)
                self.assertLessEqual(tree["depth"], 5)
                self.assertLessEqual(tree["unique_rows"], 45)
                self.assertEqual(tree["grid"].shape, run["grid"].shape)

    def test_no_bootstrap_and_degenerate_trees(self):
        config = ForestConfig(bootstrap=False, trees=1)
        run = fit_forest(config)
        tree = inspect_tree(run, 0)
        self.assertIsNone(run["model"].max_samples)
        self.assertEqual(tree["unique_rows"], len(run["train"]))
        np.testing.assert_array_equal(tree["predictions"], run["predictions"])
        tiny = fit_forest(replace(config, bootstrap=True, max_samples=1))
        self.assertTrue(np.isfinite(tiny["scores"]).all())
        self.assertEqual(inspect_tree(tiny, 0)["leaves"], 1)
        with self.assertRaises(ValueError):
            fit_forest(ForestConfig(max_samples=376))

    def test_interaction(self):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertEqual(len(app.selectbox(key="task").options), 12)
        app.selectbox(key="task").select("Random forest classifier").run()
        self.assertFalse(app.exception)
        app.number_input(key="rf_tree_index").set_value(99).run()
        app.number_input(key="rf_trees").set_value(3).run()
        app.selectbox(key="rf_mode").select("Log2").run()
        app.checkbox(key="rf_bootstrap").uncheck().run()
        self.assertTrue(app.info)
        self.assertEqual(app.session_state.rf_result[0].trees, 100)
        app.button(key="rf_run").click().run()
        self.assertFalse(app.exception)
        cfg, result = app.session_state.rf_result
        self.assertEqual(cfg.trees, 3)
        self.assertIsNone(cfg.max_samples)
        self.assertEqual(result["model"].max_features, "log2")
        app.checkbox(key="rf_bootstrap").check().run()
        app.selectbox(key="rf_data").select("Iris").run()
        app.button(key="rf_run").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.rf_result[1]["matrix"].shape, (3, 3))
        app.button(key="rf_reset").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.rf_result[0], ForestConfig())
        app.selectbox(key="task").select("Voting classifier").run()
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
