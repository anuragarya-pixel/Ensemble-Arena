import unittest
import numpy as np
from sklearn.model_selection import cross_val_predict
from streamlit.testing.v1 import AppTest

from playground import BASES, learner, stack, study


class PlaygroundTests(unittest.TestCase):
    def test_out_of_fold_inputs(self):
        for cls, name, method, meta, folds in [
            (True, "Two moons (U-shaped)", "Auto", "Logistic regression", 3),
            (True, "Iris", "Predict probability", "Random forest", 5),
            (True, "Iris", "Predict", "Ridge", 10),
            (False, "Quadratic", "Predict", "Ridge", 5),
        ]:
            d = stack(cls,name,("Decision tree","KNN"),meta,folds,True,method)
            tr,te = d["train"],d["test"]
            idx = {value:i for i,value in enumerate(tr)}
            folds_local = []
            for fit,held in d["splits"]:
                self.assertFalse(set(fit)&set(held))
                self.assertFalse((set(fit)|set(held)) & set(te))
                folds_local.append(([idx[i] for i in fit],[idx[i] for i in held]))
            self.assertEqual(sorted(np.concatenate([h for _,h in d["splits"]])),sorted(tr))
            x,y = d["raw"],d["y"]
            mat = []
            for base in d["bases"]:
                pred = cross_val_predict(learner(base,cls,42),x[tr],y[tr],cv=folds_local,
                                         method="predict_proba" if d["prob"] else "predict")
                if pred.ndim==1:
                    pred = pred[:,None]
                elif pred.shape[1]==2:
                    pred = pred[:,1:]
                mat.append(pred)
            expected = np.hstack([*mat,x[tr]])
            np.testing.assert_allclose(d["oof"],expected)
            reference = learner(meta,cls,42).fit(expected,y[tr])
            np.testing.assert_allclose(reference.predict(d["inputs"]),d["predictions"][0,te])

    def test_learners(self):
        for cls,data in [(True,"Iris"),(False,"Sine wave")]:
            d = stack(cls,data,BASES,"Random forest")
            self.assertEqual(d["metrics"].shape,(len(BASES)+1,4))
            self.assertTrue(np.isfinite(d["metrics"]).all())
            self.assertEqual(d["inputs"].shape[1],sum(d["widths"]))

    def test_decomposition(self):
        d = study(False,"Damped wave",3,trees=8,repeats=5,noise=.15)
        mse = np.mean((d["predictions"]-d["truth"])**2)
        self.assertAlmostEqual(d["bias2"]+d["variance"],mse)
        self.assertAlmostEqual(d["expected"],mse+.15**2)
        np.testing.assert_allclose(d["scores"][:,1],np.sqrt(((d["predictions"]-d["y"])**2).mean(1)))

    def test_fixed_validation(self):
        data = [study(True,"XOR",mode,trees=5,repeats=3) for mode in range(4)]
        for d in data:
            np.testing.assert_array_equal(data[0]["x"],d["x"])
            self.assertEqual(d["scores"].shape,(len(d["values"]),2))
            self.assertTrue(np.isfinite(d["scores"]).all())
        np.testing.assert_allclose(data[0]["scores"][-1],data[3]["scores"].mean(0))
        np.testing.assert_allclose(data[1]["scores"][data[1]["values"].index(6)],data[0]["scores"][-1])
        np.testing.assert_allclose(data[2]["scores"][data[2]["values"].index(5)],data[0]["scores"][-1])

    def test_student_controls(self):
        a = AppTest.from_file("app.py",default_timeout=40).run()
        for task in ("Stacking classifier","Stacking regressor"):
            a.selectbox(key="task").select(task).run()
            self.assertFalse(a.exception)
            a.checkbox(key="stack_pass").check().run()
            a.slider(key="stack_example").set_value(5).run()
            self.assertFalse(a.exception)
            self.assertTrue(a.session_state.stack_run["pass_raw"])
        a.multiselect(key="stack_models").set_value(["SVM"]).run()
        self.assertTrue(a.info)
        a.selectbox(key="task").select("Bias–variance & learning curves").run()
        a.radio(key="study_mode_True").set_value("Number of trees").run()
        self.assertFalse(a.exception)
        a.radio(key="study_task").set_value("Regression").run()
        a.radio(key="study_mode_False").set_value("Seed stability & bias–variance").run()
        self.assertFalse(a.exception)
        self.assertIn("bias2",a.session_state.curve_run)
