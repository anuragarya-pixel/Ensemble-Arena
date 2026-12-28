from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest
import benchmark as b


def example(labels):
    return ("x,y\n"+"".join(f"{int(i%3==2)},{labels[i%3]}\n" for i in range(120))).encode()


class CSVTests(TestCase):
    def test_audit_cases(self):
        for labels in (["001","1","2"],["NA","A","B"],["1","1.0","2"]):
            frame = b.read_csv(example(labels))
            self.assertEqual(set(frame.y), set(labels))
            result = b.evaluate(frame,"y",["x"],True,["Decision tree"])
            report = result["report"].iloc[0]
            self.assertEqual((report["Train rows"],report["Test rows"]),(90,30))
            self.assertAlmostEqual(report["Accuracy"],2/3)
            self.assertEqual(set(result["predictions"].Actual),set(labels))
            bundle = joblib.load(BytesIO(b.export_model(result,"Decision tree")))
            self.assertEqual(set(bundle["label_encoder"].classes_),set(labels))

    def test_missing_policy_and_features(self):
        raw = b"code,value,label\n001,1.5,NA\n1, ,NULL\n002,3,nan\n003,,N/A\n"
        df = b.read_csv(raw)
        self.assertEqual(df.label.tolist(),["NA","NULL","nan","N/A"])
        self.assertEqual(df.code.tolist(),["001","1","002","003"])
        self.assertEqual(df.value.isna().sum(),2)
        self.assertTrue(pd.api.types.is_numeric_dtype(df.value))
        self.assertEqual(b.read_csv(raw,missing=("NA",)).label.isna().sum(),1)
        self.assertEqual(b.infer_columns(b.read_csv(raw,infer=False),["value"]).value.iloc[0],"1.5")

    def test_streamlit_labels_and_override(self):
        with patch("streamlit.file_uploader",return_value=BytesIO(example(["NA","001","1"]))):
            a = AppTest.from_file("app.py",default_timeout=40).run()
            a.selectbox(key="task").select("Custom dataset").run()
            a.button(key="csv_run").click().run()
            self.assertFalse(a.exception)
            self.assertEqual(set(a.session_state.csv_result[1]["encoder"].classes_),{"NA","001","1"})
            a.text_input[0].set_value("NA").run()
            self.assertNotIn("csv_result",a.session_state)
            a.button(key="csv_run").click().run()
            self.assertFalse(a.exception)
            self.assertEqual(set(a.session_state.csv_result[1]["encoder"].classes_),{"001","1"})

    def test_regression_large_values(self):
        data = ("x,y\n"+"".join(f"{i},{10**17+i}\n" for i in range(40))).encode()
        with patch("streamlit.file_uploader",return_value=BytesIO(data)):
            a = AppTest.from_file("app.py",default_timeout=40).run()
            a.selectbox(key="task").select("Custom dataset").run()
            a.radio(key="csv_kind").set_value("Regression").run()
            self.assertFalse(a.exception)
            self.assertTrue(any("bin edges" in x.value for x in a.caption))
