# Ensemble Arena

[**Launch the live app**](https://ensemble-arena-anurag.streamlit.app/) · [GitHub and Streamlit setup](docs/DEPLOYMENT.md) · [Sample CSVs and expected scores](examples/README.md)

Ensemble Arena is a Streamlit app for exploring ensemble learning through 12 interactive experiments. Choose an **Experiment** in the sidebar to compare models, follow individual predictions or test your own CSV. Start with the two lessons below or [run the app locally](#run-locally).

## Start here — two short lessons

### Stacking classifier and regressor

1. Open **Stacking classifier → How it works**. Move **Test example** until the models disagree. Follow their predictions through the diagram, then check the actual class below it.
2. In **Compare models**, compare the stack’s decision boundary and test scores with the strongest base model. Switch to **Stacking regressor** to compare prediction curves.
3. In **Training folds**, select a fold. Each row gets a prediction from a model trained on the other folds. These out-of-fold predictions train the meta-model while the test set stays separate. Download the inputs or scores to inspect them.
4. Under **Advanced settings**, choose 3, 5 or 10 folds. Enable **Passthrough** to include the original features alongside the predictions.

For classification, **Auto** and **Predict probability** pass probabilities. Binary models pass only one because the two probabilities sum to one. **Predict** passes class codes starting at zero. Regression uses numeric predictions.

Both experiments start with three base models and update automatically. Choose from decision trees, random forests, SVM, KNN and gradient boosting. Python also supports XGBoost. SVM calibration runs within each training fold.

### Bias–variance & learning curves

- Compare **5, 20 and 80 trees** under **Number of trees**. Does validation accuracy improve as much as training accuracy?
- Choose **Tree depth** to vary complexity or **Training samples** to vary dataset size. Use the slider to inspect a point and **Forest & data settings** to adjust noise or seeds.
- Open **Regression → Seed stability & bias–variance**. Compare shallow and deep forests. Dashed colored curves show individual fits, and the solid blue curve shows their average.
- Each run changes the training sample and forest seed while keeping 300 validation examples fixed. Learning curves average 3–6 runs. The stability view shows each run separately.

For regression, squared bias measures how far the average prediction is from the true function. Variance measures how much the fits differ. The noise term is the squared noise standard deviation. With only a few seeds, these estimates and the warnings under **Scores & interpretation** are illustrative.

## Boosting classifier and regressor

Choose Gradient Boosting, AdaBoost, XGBoost, LightGBM or CatBoost. In **Boosting regressor → Sine wave**, start at round 1. Compare the current fit (solid blue) with the previous fit (dashed green). In **Boosting classifier**, watch the decision boundary change and count errors fixed or introduced. Expand the inspector to review individual predictions or export scores.

- **Rounds.** Set 1–100 estimators. The viewer opens at round 5 or the final round if earlier. Each step shows cumulative predictions. Multiclass rounds may add several trees. Round 0 uses the training mean or majority class as a baseline.
- **Controls.** Adjust learning rate, depth, subsampling and seed. AdaBoost reweights a fixed training subset. The other methods can sample each round. Watch test accuracy or RMSE as the training fit improves.
- **Runtime.** Python trains all five models. The optional browser build trains Gradient Boosting and AdaBoost and replays fitted results for the other three. Those three are unavailable for browser CSV training and benchmarking. Run `python boosting.py` to regenerate the 60 replays.

## Model comparison

The first comparison runs automatically with a decision tree, random forest and gradient boosting. To try another combination, choose a task, dataset and models, then click **Run comparison**. Python also offers bagging, voting, AdaBoost, XGBoost, LightGBM and CatBoost.

- **Shared split.** Every model uses the same 75% training and 25% test rows with seed 42. Classification splits are stratified.
- **Validation.** The default is three shuffled folds. **Optional settings** offers 2–5 folds and a quick grid search over two or three values of one parameter per model. Preprocessing is fitted separately in each fold.
- **Selection.** Validation accuracy or RMSE determines the winning setting. The model then refits on all training rows before evaluation on the test set.

The leaderboard ranks by validation score. It reports test accuracy and macro F1 for classification, or RMSE, MAE and R² for regression. Training time covers the final refit. The CSV includes the selected setting, folds, validation spread and split details.

**Possible overfitting** flags an accuracy gap above 10 percentage points or training RMSE more than 25% below validation RMSE. Investigate the gap before drawing conclusions. If you repeatedly tune against test results, use a fresh holdout for the final estimate.

## Custom dataset

**CSV labels.** Classification preserves text such as `001`, `1`, `NA` and `NULL`. Blank cells count as missing. In **CSV settings**, add missing markers or mark numeric codes as categories. Inputs with leading zeros or multiple spellings of one number stay categorical. Check the label count before training. Regression requires numeric targets.

1. Try the sample customer data or upload a UTF-8 CSV with unique headers. Select the target and exclude IDs, unused columns and fields that reveal the answer.
2. Open **Explore data** to review missing values, unique counts, target distribution, Pearson correlations and sample rows. Rows without targets are excluded. Numeric features use mean or median imputation and scaling. Categories use the most frequent value and one-hot encoding. Unseen categories are ignored at prediction time.
3. Choose models and click **Train & compare**. Download the report or predictions. Row numbers start at 1 after the header. Exported text that resembles a spreadsheet formula gets a leading apostrophe.
4. Under **Feature importance & trained model**, shuffle each feature three times to measure the average accuracy drop or RMSE increase. Correlated features can mask each other. Download the fitted pipeline with preprocessing and, for classification, the label encoder.

| Runtime | File size | Rows | Selected features |
| --- | ---: | ---: | ---: |
| Python / Streamlit | 10 MB | 50,000 | 60 |
| Optional browser build | 2 MB | 5,000 | 25 |

Use at least 20 labeled rows, at most 120 columns and 2–30 classes for classification. Encoded data also has memory limits. Random splits assume independent rows. Split grouped or time-ordered data separately. For sensitive files, run locally because hosted Streamlit processes uploads on its server.

### Use a downloaded model

Load only trusted joblib files with matching library versions, feature names and data types. This example uses the sample customer CSV and a saved random forest. If you specified missing markers, pass them through the `missing` argument of `read_csv`.

```python
import joblib
from pathlib import Path
from benchmark import read_csv, infer_columns

bundle = joblib.load("random_forest.joblib")
raw = read_csv(Path("sample.csv").read_bytes(), infer=False)
rows = infer_columns(raw, bundle["categorical"])
x = rows[bundle["features"]]
pred = bundle["pipeline"].predict(x).ravel()
if bundle["label_encoder"] is not None:
    pred = bundle["label_encoder"].inverse_transform(pred.astype(int))
print(pred[:5])
```

## Random forest classifier

1. Start with **Twin clusters**. The 500 points form two clouds whose centers and outer regions have opposite labels. Other datasets include two moons, concentric circles, Gaussian blobs, XOR and Iris.
2. Set **Number of estimators** (1–500) and **Max features**. Manual allows one or two features per split. Square root and Log2 start with one, and All features uses both. A tree can inspect more features to find a valid split.
3. Enable **Bootstrap** to sample with replacement. **Max samples** counts draws, including repeats. With bootstrap off, each tree uses every training row.
4. Adjust the seed, test size, depth, minimum leaf size and split criterion under **Data & tree settings**. Synthetic datasets also support noise and sample size controls. Click **Run algorithm** to refresh the results.
5. Select **Errors only** to locate mistakes. Feature importance shows normalized impurity reduction. It does not establish causation.
6. Use **Inspect trees** to compare a tree’s decision regions and accuracy with the forest. The forest picks the class with the highest average probability.
7. **Metrics & export** includes the confusion matrix, scores and class probabilities. Scores use stratified test rows. A separate grid approximates the decision boundary.

With seed 42, 100 trees, two features per split and 170 bootstrap draws per tree, the default forest classified **108 of 125 test points correctly (86.4%)**. Change one setting at a time to see its effect.

## Bagging experiments

Both experiments open with fitted examples. Change the controls and select **Run algorithm** to refresh the charts. The baseline uses all training rows and features. Both models share the same test rows.

| Experiment | Default data | Training / test | Draws per estimator | Single tree | 50 bagged trees |
| --- | --- | --- | ---: | ---: | ---: |
| Bagging classifier | Gaussian blobs | 375 / 125 | 50 | 83.2% accuracy | 87.2% accuracy |
| Bagging regressor | Double peak | 150 / 50 | 75 | 0.951 R² | 0.971 R² |

These synthetic examples use seed 42 and sampling with replacement. Different settings can change the ranking.

### Try a comparison

1. In **Bagging classifier**, try a decision tree, an extremely randomized tree or KNN. Use **Errors only** to compare mistakes.
2. Increase **Number of estimators** from 50 to 100 (range 1–500). Raise **Max samples** to draw more rows per estimator. Large KNN ensembles can take longer in the browser.
3. Disable **Bootstrap samples**, rerun and open **Inspect sampling**. Each estimator draws distinct rows, but different estimators may share rows. Re-enable bootstrap to see repeated draws.
4. Set **Max features** to 1 to train each classifier on one input. With two draws and **Bootstrap features** enabled, a model may receive the same column twice.
5. In **Bagging regressor**, try 100 trees and 75 samples per tree without replacement. Compare the red baseline with the blue average on **Double peak**. You can show the true signal or try Ridge regression. Each dataset has one input, so feature sampling is hidden.
6. **Metrics & export** provides predictions and scores. Classification reports accuracy, precision, recall and F1. Regression reports R², MAE, RMSE and median absolute error.

Bagging averages class probabilities for classification and numeric predictions for regression. Using every row and feature without replacement can reduce diversity. KNN needs at least as many draws as neighbors.

The voting experiments below update automatically as you change a setting.

## Voting regressor

1. Start with **Sine wave**. The default uses 80 observations, 0.09 noise, 10% outliers and seed 42. It reserves 20 points for testing.
2. Compare the dashed model curves with the blue ensemble line. Yellow dots mark training data and orange dots mark test data. Enable **Show the true function** to reveal the original signal.
3. Choose **Weighted** and set SVR to 3. With the other weights at 1 each, SVR contributes 60% of the prediction. Open **Inspect prediction** to see the calculation.
4. In **Metrics & export**, compare scores and download test predictions. A positive residual means the model predicted too low.
5. Try linear, quadratic, stepped or damped wave data. Add outliers and compare the fits. **Reset defaults** restores the current experiment.

### Regression results

Example from the default equal-weight experiment in the pinned Python environment. The browser environment can give slightly different results.

| Regressor | R² | MAE | RMSE | Median absolute error |
| --- | ---: | ---: | ---: | ---: |
| Voting regressor | 0.377 | 0.326 | 0.518 | 0.152 |
| Linear regression | 0.124 | 0.489 | 0.614 | 0.434 |
| SVR | 0.517 | 0.255 | 0.456 | 0.097 |
| Decision tree | 0.040 | 0.351 | 0.643 | 0.098 |

- Choose at least two models from linear regression, RBF SVR, decision tree, random forest, KNN and polynomial ridge.
- Scikit-learn’s `VotingRegressor` fits each model on the same rows and returns a weighted average. Equal weights give the arithmetic mean.
- Inputs range from 0 to 5. The app adds Gaussian noise and shifts selected targets by ±0.5 to ±1.3. Scores use the noisy test observations. The 700-point grid is only for plotting.
- Higher R² and lower errors are better. Negative R² means the test mean would predict better. RMSE emphasizes large misses, while median absolute error is less sensitive to them.

## Voting classifier

1. Start with **Two moons** using 300 points, noise 0.22, a 25% test split and seed 42.
2. Switch between **Hard voting** and **Soft voting**. Background colors show predictions, dots show true classes and rings mark mistakes.
3. Open **Inspect votes** and find sample 3. SVM and random forest narrowly favor class 1. Logistic regression gives class 0 about 85% probability. Hard voting picks class 1 by two votes to one, while soft voting picks class 0 with about 60% average probability.
4. Increase the logistic regression weight and compare the predictions. Try **Concentric circles** to see how a linear model handles a nonlinear pattern.
5. Open **Metrics & export** for the confusion matrix, scores and CSV downloads.

### Example results

One measured run with the default settings and equal weights.

| Model | Test accuracy | Correct out of 75 |
| --- | ---: | ---: |
| Hard voting | 90.7% | 68 |
| Soft voting | 88.0% | 66 |
| Logistic regression | 86.7% | 65 |
| SVM | 90.7% | 68 |
| Random forest | 94.7% | 71 |

Random forest leads on this split. Try another seed to check how stable the ranking is. Library versions can also affect scores.

## Run locally

Use **Python 3.12**. The built-in datasets run locally without API keys, accounts or additional downloads after installation.

### Windows

Open the folder containing `app.py` and double-click `run_windows.bat`. The launcher creates a virtual environment, installs dependencies and starts Streamlit.

You can also use PowerShell in the same folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Run from the project root. Open [localhost:8501](http://localhost:8501) if needed. Stop the server with Ctrl+C.

## Publish on Streamlit Community Cloud

Follow the [deployment walkthrough](docs/DEPLOYMENT.md) for new and existing GitHub repositories. Use Python 3.12 and the entrypoint `app.py`. The project includes `requirements.txt` for Python and `packages.txt` for Linux dependencies.

### Optional browser build

To run the optional [Stlite](https://github.com/whitphx/stlite) and Pyodide build, start `python -m http.server 8000 --bind 127.0.0.1` from the project root and open [localhost:8000](http://localhost:8000). The browser needs internet access to load packages, which can take a minute. Use Streamlit for the pinned Python environment.

## How classification works

- Choose two to six classifiers. Add KNN, a decision tree or Gaussian Naive Bayes to the default three. Changes apply automatically.
- Two moons, circles, Gaussian blobs and XOR are binary datasets. Noise changes the coordinates or cluster spread. Iris uses petal length and width from 150 flowers.
- Stratification preserves class proportions. The training pipelines fit scaling, and the RBF SVM uses three-fold sigmoid calibration.
- The app fits one `VotingClassifier` per configuration and reuses its probabilities for both rules. Tests compare the results with separate hard and soft voting models.
- **Hard voting** totals the weights behind each label. **Soft voting** averages probabilities using those weights. Weights are positive integers. Ties favor the first class in display order.
- Scores use held-out observations. Precision, recall and F1 are macro averages, with undefined terms counted as zero. CSV scores range from 0 to 1.
- Use cross-validation to select models and reserve an untouched test set for final evaluation.

## Tests and project structure

From an activated environment run `python -m unittest discover -s tests -v`. On Windows you can use `.\.venv\Scripts\python.exe` in place of `python`. The CI workflow runs these tests on pushes and pull requests.

| File | Purpose |
| --- | --- |
| boosting.py and boosting_app.py | Boosting models, stage inspection and replay generation |
| benchmark.py and benchmark_app.py | CSV preparation, validation, leaderboard and downloads |
| tests/test_experiments.py | New algorithms, UI, preprocessing isolation, replay and model export tests |
| playground.py and playground_app.py | Stacking, learning curves and bias–variance lessons |
| tests/test_playground.py | Cross-fitting, reproducibility, decomposition and interface checks |
| app.py | Streamlit controls, charts, vote inspector and CSV exports |
| forest.py | Two-dimensional datasets, forest training and individual tree predictions |
| forest_app.py | Random forest controls, plots, feature importance and exports |
| tests/test_forest.py | Reference predictions, feature choices, sampling and interaction tests |
| bagging.py | Base estimators, sampling, fitting and held-out bagging metrics |
| bagging_app.py | Comparisons, sample inspector and CSV exports |
| tests/test_bagging.py | Sampling, independent model checks, limits and user interface |
| engine.py | Classification pipelines, predictions and scoring |
| regression.py | Regression data, scikit-learn VotingRegressor and test metrics |
| regressor_app.py | Regression controls, residuals, contribution breakdown and downloads |
| visuals.py | Decision regions, prediction curves, residuals and model comparisons |
| style.css | Responsive styling |
| tests/test_voting.py | Dataset, voting, tie handling and Streamlit interaction tests |
| tests/test_regression.py | Weighted averaging, independent metric checks, mode switching and controls |
| requirements.txt | Pinned direct dependencies for Python 3.12 |
| index.html | Browser host and browser-specific download handling |
