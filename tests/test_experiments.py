from io import BytesIO
import unittest
import warnings

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import benchmark as b
from boosting import Boost, booster, fit_stages, trace, replay, PRESETS, BOOSTERS


class Experiments(unittest.TestCase):
    def test_stages(self):
        for cls, dataset in [(True,"Iris"),(False,"Sine wave")]:
            for algo in BOOSTERS:
                with self.subTest(algo=algo,cls=cls), warnings.catch_warnings():
                    warnings.filterwarnings("ignore",message="X does not have valid feature names.*")
                    c = Boost(cls,algo,dataset,9,.18,2,.8)
                    run = fit_stages(c)
                    x = run["x"] if cls else run["x"][:,None]
                    y, train, test = run["y"],run["train"],run["test"]
                    independent = booster(c).fit(x[train],y[train])
                    np.testing.assert_allclose(independent.predict(x).ravel(),run["predictions"][-1])
                    self.assertTrue(set(train).isdisjoint(test))
                    self.assertTrue(1<len(run["predictions"])<=10)
                    self.assertTrue(np.isfinite(trace(run,cls)).all())

    def test_replays(self):
        for cls, dataset in [(True,"Two moons (U-shaped)"),(False,"Stepped")]:
            for algo in BOOSTERS[2:]:
                for values in PRESETS.values():
                    c = Boost(cls,algo,dataset,*values)
                    data = replay(c)
                    np.testing.assert_array_equal(data["test"],fit_stages(c)["test"])
                    self.assertEqual(len(data["predictions"]),41)
                    self.assertEqual(len(data["maps" if cls else "curves"]),41)

    def test_mixed_csv_models_and_downloads(self):
        for cls in (True,False):
            frame = b.read_csv(b.csv_text(b.demo(cls)).encode())
            columns = frame.columns[:-1].tolist()
            result = b.evaluate(frame,frame.columns[-1],columns,cls,b.MODELS,folds=2,tune=True)
            self.assertFalse(result["failed"])
            self.assertEqual(len(result["report"]),len(b.MODELS))
            self.assertEqual(len(result["predictions"]),80)
            self.assertFalse(result["report"].isna().any().any())
            for name in b.MODELS:
                bundle = joblib.load(BytesIO(b.export_model(result,name)))
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore",message="X does not have valid feature names.*")
                    pred = bundle["pipeline"].predict(result["x_test"]).ravel()
                if cls:
                    pred = bundle["label_encoder"].inverse_transform(pred.astype(int))
                np.testing.assert_array_equal(pred,result["predictions"][name])
            self.assertEqual(set(b.importance(result,"Random forest").index),set(columns))

    def test_leakage_unknowns_and_missing(self):
        df = b.demo(True)
        df.loc[6,"churn"] = np.nan
        features = ["monthly_bill","plan"]
        x,y,enc,tr,te,splits,_,_ = b.prepare(df,"churn",features,True,3)
        df.loc[x.index[te],"monthly_bill"] = 99999
        df.loc[x.index[te],"plan"] = "Unseen"
        result = b.evaluate(df,"churn",features,True,["Decision tree","Bagging"])
        self.assertFalse(result["failed"])
        self.assertEqual(len(set(np.concatenate([t for _,t in splits]))),len(tr))
        self.assertNotIn(7,result["predictions"]["Data row"].tolist())
        for pipe in result["fitted"].values():
            prep = pipe.named_steps["preprocess"].named_transformers_
            self.assertNotIn("Unseen",prep["categorical"]["encode"].categories_[0])
            self.assertAlmostEqual(prep["numeric"]["fill"].statistics_[0],x.iloc[tr].monthly_bill.median())

    def test_invalid_files(self):
        for bad in [b"x,x\n1,2", b"x,y\n2,3,4", b"abc",b"x,y\n",b"\xff\xfe"]:
            with self.assertRaises(ValueError):
                b.read_csv(bad)
        df = b.demo(True)
        with self.assertRaises(ValueError):
            b.evaluate(df,"churn",["plan"],False,["Bagging"])
        with self.assertRaises(ValueError):
            b.evaluate(df,"monthly_bill",["plan"],True,["Bagging"])
        self.assertIn("'=cmd",b.csv_text(pd.DataFrame({"value":["=cmd"]})))

    def test_interaction(self):
        app = AppTest.from_file("app.py",default_timeout=45).run()
        for task in ("Boosting classifier","Boosting regressor","Model comparison","Custom dataset"):
            app.selectbox(key="task").select(task).run()
            self.assertFalse(app.exception)
            if task.startswith("Boosting"):
                app.button[1].click().run()
                self.assertEqual(app.slider(key="round_number").value,6)
                app.selectbox(key="boost_algo").select("CatBoost").run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state.boost_cfg.name,"CatBoost")
            elif task=="Model comparison":
                self.assertEqual(len(app.session_state.compare_result[1]["report"]),3)
                app.radio(key="compare_kind").set_value("Regression").run()
                app.button(key="compare_run").click().run()
                self.assertIn("MAE",app.session_state.compare_result[1]["report"])
            else:
                app.button(key="csv_run").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.session_state.csv_result[1]["predictions"]),80)
                app.radio(key="csv_kind").set_value("Regression").run()
                self.assertFalse(app.exception)
                self.assertNotIn("csv_result",app.session_state)

    def test_csv_upload_ui(self):
        from unittest.mock import patch
        uploaded = BytesIO(b.csv_text(b.demo(False)).encode())
        with patch("streamlit.file_uploader", return_value=uploaded):
            app = AppTest.from_file("app.py",default_timeout=30).run()
            app.selectbox(key="task").select("Custom dataset").run()
            app.radio(key="csv_kind").set_value("Regression").run()
            app.button(key="csv_run").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.csv_result[1]["target"],"next_bill")
            self.assertIn("RMSE",app.session_state.csv_result[1]["report"])

    def test_switch_and_reset(self):
        from regression import score
        self.assertTrue(np.isnan(score([1.,1.],[0.,0.])[0]))
        app = AppTest.from_file("app.py",default_timeout=30).run()
        app.selectbox(key="task").select("Random forest classifier").run()
        app.number_input(key="rf_trees").set_value(17).run()
        app.button(key="rf_run").click().run()
        app.selectbox(key="task").select("Bagging regressor").run()
        app.button(key="br_reset").click().run()
        app.selectbox(key="task").select("Random forest classifier").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.number_input(key="rf_trees").value,17)
        self.assertEqual(app.session_state.rf_result[0].trees,17)
