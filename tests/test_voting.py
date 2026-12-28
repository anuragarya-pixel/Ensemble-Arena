import unittest

import numpy as np
from sklearn.ensemble import VotingClassifier
from streamlit.testing.v1 import AppTest

from engine import DATASETS, MODELS, Settings, estimators, evaluate, fit, vote


class VotingTests(unittest.TestCase):
    def test_weighted_tie_and_different_rules(self):
        probs = np.array([[[.51, .49]], [[.02, .98]]])
        shares, pred = vote(probs, [1, 1])
        np.testing.assert_array_equal(pred[:, 0], [0, 1, 0, 1])
        np.testing.assert_allclose(shares[:, 0, 0], [.5, .265])
        self.assertEqual(vote(probs, [1, 3])[1][0, 0], 1)
        with self.assertRaises(ValueError):
            vote(probs, [0, 1])

    def test_datasets(self):
        for name in DATASETS:
            with self.subTest(name=name):
                r = fit(Settings(dataset=name, models=MODELS, samples=100, trees=10), 32)
                test, train = r["test"], r["train"]
                self.assertEqual(len(set(test) & set(train)), 0)
                self.assertEqual(len(test) + len(train), len(r["y"]))
                shares, labels, grids, metrics = evaluate(r, [1] * len(MODELS))
                np.testing.assert_allclose(shares.sum(axis=2), 1.)
                np.testing.assert_allclose(metrics[:, 0], (labels[:, test] == r["y"][test]).mean(axis=1))
                self.assertEqual(grids.shape, (8, *r["shape"]))
                self.assertTrue(np.all((metrics >= 0) & (metrics <= 1)))

    def test_reference_agreement(self):
        for name in (DATASETS[0], "Iris"):
            cfg = Settings(dataset=name, models=MODELS, trees=15)
            weights = (1, 2, 1, 3, 2, 1)
            r = fit(cfg, 40)
            train, test = r["train"], r["test"]
            shares, pred, _, _ = evaluate(r, weights)
            for i, rule in enumerate(["hard", "soft"]):
                ref = VotingClassifier(estimators(cfg), voting=rule, weights=weights)
                ref.fit(r["x"][train], r["y"][train])
                np.testing.assert_array_equal(pred[i, test], ref.predict(r["x"][test]))
                if i:
                    np.testing.assert_allclose(shares[i, test], ref.predict_proba(r["x"][test]))

    def test_app_controls(self):
        app = AppTest.from_file("app.py", default_timeout=25).run()
        self.assertFalse(app.exception)
        app.radio(key="rule").set_value("Soft voting").run()
        app.selectbox(key="data").select("Iris").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state.run_data["classes"]), 3)
        app.multiselect(key="models").set_value(list(MODELS)).run()
        app.slider(key="weight_SVM").set_value(3).run()
        app.radio[0].set_value("Errors only").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.run_data["prob"].shape[0], 6)
        app.button[0].click().run()
        self.assertEqual(app.session_state.seed, 43)
        app.button[1].click().run()
        self.assertEqual(app.session_state.last_config, Settings())
        app.multiselect(key="models").set_value([MODELS[0]]).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.info)


if __name__ == "__main__":
    unittest.main()
