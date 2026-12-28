# Ensemble Arena

[GitHub and Streamlit setup](docs/DEPLOYMENT.md) · [Sample CSVs and expected scores](examples/README.md)

Explore twelve experiments in a single Streamlit app. Choose an **Experiment** in the sidebar. The original voting, bagging and random forest experiments are included. See [Run locally](#run-locally) for setup or [Publish on Streamlit Community Cloud](#publish-on-streamlit-community-cloud) for deployment. On Windows with Python 3.12 installed, extract the archive and double-click `run_windows.bat`.

## Start here — two short lessons

### Stacking classifier and regressor

1. Choose **Stacking classifier** and keep the defaults. In **How it works**, move **Test example** until you find a row where the models disagree. The numbers in the diagram are the inputs to the final model, rounded for display. Check the actual answer underneath.
2. Open **Compare models**. Compare the stack with the strongest base model on identical test rows. Look at the shapes of the decision boundaries. Try **Stacking regressor** for a comparison of prediction curves instead.
3. In **Training folds**, select a fold to see which examples the base models predicted without training on them. Those predictions teach the meta-model. Each training row contributes once. The test set stays separate. Download the inputs or scores for a closer look.
4. **Advanced settings** lets you switch between 3, 5 and 10 folds. Passthrough supplies the original features alongside model outputs. For classification, Auto passes probabilities, Predict passes class codes and Predict probability passes probabilities explicitly. A binary model only needs one probability because the other is its complement. Class codes in the CSV follow dataset order, starting at zero. Regression uses numeric predictions.

Both stacking pages use built-in datasets. The browser offers a decision tree, random forest, SVM, KNN and gradient boosting. The installed Python project also supports XGBoost. SVM classification uses probability calibration within each training fold. The first run uses three base models. The diagrams update automatically.

### Bias–variance & learning curves

- Select **Number of trees** and compare 5, 20 and 80 trees. Check the change in validation accuracy. A higher training score alone does not mean the model improved.
- Choose **Tree depth** to explore model complexity, or **Training samples** to see whether more examples help. The slider highlights one setting. Open **Forest & data settings** to change the forest, noise or seeds.
- Choose **Regression**, then **Seed stability & bias–variance**. Compare a shallow forest with a deeper forest. The dashed curves come from different training samples. The solid blue curve averages their predictions.
- Each comparison uses random forests and 300 fixed synthetic validation examples. Changing a seed redraws the training data and changes forest randomness. Curve points average 3–6 runs, while the stability view displays individual runs. For regression, squared bias uses the known generating function, variance uses the population variance across the fitted predictions, and the noise contribution is the squared noise standard deviation. With only a few seeds these are illustrative estimates. The fit warnings are rules of thumb explained under **Scores & interpretation**.

## Boosting classifier and regressor

Choose Gradient Boosting, AdaBoost, XGBoost, LightGBM or CatBoost. Start with **Boosting regressor → Sine wave**, move to round 1 and then advance one round at a time. The solid blue curve is the new fit and the dashed green curve is the previous fit. Compare the number of test predictions moving closer to and farther from the target. Switch to **Boosting classifier** to see the changing decision regions, corrected mistakes and new mistakes. Expand the inspection panel to compare individual rows or export the score history.

- The number of estimators sets a maximum of 1–100 rounds. The viewer opens at round 5 or the final round if earlier. A round can contain multiple trees for multiclass data. The inspector uses cumulative predictions from the fitted estimators. Round 0 is a reference prediction using the training mean or majority label.
- Adjust learning rate, depth, subsampling and seed. AdaBoost adapts training weights, so its fraction selects one fixed training subset before fitting. Other methods sample per round. The chart reports test accuracy or RMSE, which can worsen even as training improves.
- Full Python Streamlit supports all five live engines. The browser build trains Gradient Boosting and AdaBoost locally. For XGBoost, LightGBM and CatBoost it replays genuine fitted predictions for each dataset and two configurations. To regenerate all 60 replays using the installed native engines, run `python boosting.py`. The browser excludes these three engines from CSV training and comparisons.

## Model comparison

Select classification or regression, a dataset and models, then click **Run comparison**. The first example runs automatically. Defaults compare a decision tree, random forest and gradient boosting. In Python you can also select bagging, voting, AdaBoost, XGBoost, LightGBM and CatBoost.

Every algorithm uses the same 75% training rows and 25% test rows with seed 42. The training rows share three shuffled cross-validation folds by default. Classification uses stratification. **Optional settings** allows 2–5 folds and quick tuning with GridSearchCV over two or three values of a single parameter per algorithm. Each fold fits its own preprocessing. Candidates are selected by validation accuracy or RMSE, then refitted on all training rows. The test set is excluded from selection.

The leaderboard sorts by validation score by default. Classification includes held-out accuracy and macro F1. Regression includes held-out RMSE, MAE and R². Training time is the duration of the final refit, excluding cross-validation. The possible overfitting flag uses a heuristic of a train–validation accuracy gap above 10 percentage points or training RMSE more than 25% below validation RMSE. It is a prompt to investigate. Repeated tuning on a visible test set can make scores optimistic. Use a new holdout for a final estimate. The CSV report includes the chosen setting, fold count, validation spread and split information.

## Custom dataset

**CSV handling in version 8.** Classification targets retain their original text, including `001`, `1`, `NA` and `NULL`. Empty and whitespace-only cells are missing. Use **CSV settings** to declare additional missing markers for the entire file or specify numeric codes that should be categories. Input columns with leading zeros or multiple spellings of the same number stay categorical. Check the label count before training. Regression expects numeric targets.

1. Choose a task. Try the synthetic customer example or upload a comma-delimited UTF-8 CSV with unique column headers. Choose the target and remove IDs, leakage and unused features.
2. Check **Explore data** for missing counts, unique values, target distribution, numeric Pearson correlations and example rows. Rows missing a target are excluded from modeling. Numeric inputs use median or mean imputation and standardization. Categorical inputs use the most frequent value and one-hot encoding. Unseen categories are ignored when predicting.
3. Select one or more models and click **Train & compare**. The same leaderboard and optional settings are available. Predictions use one-based data row numbers excluding the header. Download the report or predictions. Text that could be read as a spreadsheet formula is prefixed with an apostrophe.
4. Under **Feature importance & trained model**, pick a model and calculate permutation importance. This measures the average drop in test accuracy or increase in RMSE over three shuffles of each original feature. Correlated inputs can mask one another. Download the fitted pipeline including preprocessing and a label encoder for classification.

Python accepts up to 10 MB, 50,000 rows and 60 selected features. The browser accepts 2 MB, 5,000 rows and 25 selected features. Use at least 20 labeled rows, up to 120 source columns and 2–30 classes for classification. Additional memory limits apply after encoding. Use random splits for independent examples. Grouped or time-ordered data require an appropriate split outside this app. Use local Python for sensitive files. In a hosted Python deployment, CSVs are sent to that server for processing.

### Use a downloaded model

Only open trusted joblib files. Use the same library versions used for training. Supply a DataFrame with matching input names and types. This example runs from the project folder with the default customer CSV and a fitted random forest. If you supplied missing markers, pass the same values to read_csv using its missing argument.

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

1. Select **Random forest classifier** in the sidebar. The default Twin clusters dataset contains 500 synthetic observations in two neighboring clouds. The center of each cloud has the opposite label to its outer region. Noise perturbs the coordinates. You can also choose two moons, concentric circles, Gaussian blobs, XOR or Iris.
2. Change **Number of estimators** (1–500) and **Max features**, then select **Run algorithm**. Manual lets you select one or two candidate features per split. Square root and Log2 use one candidate for these two-dimensional datasets. All features uses both. A tree may inspect more features if it cannot find a valid split.
3. Enable **Bootstrap** to draw training rows with replacement for each tree. **Max samples** sets the number of draws, including repetitions. With bootstrap disabled, each tree uses all training rows and the sample slider is disabled.
4. Open **Data & tree settings** to adjust the seed, test proportion, depth limit, minimum leaf size and split criterion. You can adjust noise and sample size on the synthetic datasets. Select **Run algorithm** after changes. The previous results stay visible with a notice until the next fit.
5. Use **Errors only** to locate incorrect test predictions. The feature importance bars show normalized impurity reductions. They describe how this forest used the two inputs. They do not measure causal effects.
6. Open **Inspect trees** and choose a tree number to compare its decision regions and test accuracy with the full forest. The forest chooses the class with the highest average probability across all trees.
7. Open **Metrics & export** for a confusion matrix and CSVs with metrics and per-class probabilities. Metrics use a stratified held-out split. The colored boundary is an approximation from a separate display grid.

With the default seed of 42, 100 trees, two candidate features per split and 170 bootstrap draws per tree, the forest classified 108 of 125 test points correctly (86.4%). This score describes one run on generated data. Change one control at a time to study its effect.

## Bagging experiments

Both modes show default results immediately. Adjust the controls and select **Run algorithm** to apply changes. A notice appears while the charts still show a previous run. The baseline uses every training observation and feature. Both models are scored on exactly the same held-out observations.

| Experiment | Default data | Training / test | Draws per estimator | Single tree | 50 bagged trees |
| --- | --- | --- | ---: | ---: | ---: |
| Bagging classifier | Gaussian blobs | 375 / 125 | 50 | 83.2% accuracy | 87.2% accuracy |
| Bagging regressor | Double peak | 150 / 50 | 75 | 0.951 R² | 0.971 R² |

These examples use seed 42 and sampling with replacement. Other settings may produce different rankings. The synthetic datasets illustrate the patterns in the examples. Scores come from fitted models on the generated data.

### Try a comparison

1. Choose **Bagging classifier** to compare decision boundaries. Try a decision tree, an extremely randomized tree or k-nearest neighbors. Select **Errors only** to see where each method misclassifies test observations.
2. Change **Number of estimators** from 50 to 100. The supported range is 1–500. Increase **Max samples** to draw more training rows per estimator. Larger ensembles can take longer in the browser, particularly with nearest neighbors.
3. Disable **Bootstrap samples**, select **Run algorithm** and open **Inspect sampling**. Each estimator now draws distinct rows. Re-enable it to see repeated observations and their counts. Samples are drawn independently for each estimator, so two estimators may share rows even when sampling without replacement.
4. With **Max features** at 1, each classifier sees a single input feature. With two draws and **Bootstrap features** enabled, an estimator can receive the same column twice. Use the sampling inspector to check which columns it received.
5. Switch to **Bagging regressor**. The default signal has two peaks over the interval from −5 to 5. Try 100 trees, 75 samples per tree and sampling without replacement. Compare the red single-model curve with the blue averaged prediction. Optionally show the underlying signal. Ridge regression is also available. Each regression dataset uses one feature, so feature sampling controls are hidden.
6. Open **Metrics & export** to download the scores and predictions for either experiment. Classification reports accuracy, precision, recall and F1. Regression reports R², MAE, RMSE and median absolute error.

The classifier averages the models' class probabilities and picks the highest. The regressor averages numeric predictions. Charts use a display grid, while test scores use the actual held-out inputs. Choosing all rows and features without replacement can remove most of the variation between estimators. The nearest-neighbors control requires at least as many training draws as neighbors.

The voting experiments below update automatically as you change a setting.

## Voting regressor

1. Choose **Voting regressor**. The default dataset is a sine wave with 80 observations, noise 0.09, 10% outliers and seed 42. The split reserves 20 points for testing.
2. Compare the dashed model curves with the thick blue ensemble line. Yellow dots are training observations and orange dots are held-out observations. Enable **Show the true function** to see the original signal.
3. Choose **Weighted** and increase the SVR slider to 3. With the other two weights set to 1, the SVR contributes 60% of each combined prediction. **Inspect prediction** shows the calculation for a single test point.
4. In **Metrics & export**, compare R², MAE, RMSE and median absolute error. Download scores or individual test predictions. A positive residual means the actual value exceeds the prediction.
5. Try the linear, quadratic, stepped or damped wave datasets. Compare the fits before and after adding outliers. Use **Reset defaults** to return to the original settings in the current mode.

### Regression results

Example from the default equal-weight experiment in the pinned Python environment. The browser environment can give slightly different results.

| Regressor | R² | MAE | RMSE | Median absolute error |
| --- | ---: | ---: | ---: | ---: |
| Voting regressor | 0.377 | 0.326 | 0.518 | 0.152 |
| Linear regression | 0.124 | 0.489 | 0.614 | 0.434 |
| SVR | 0.517 | 0.255 | 0.456 | 0.097 |
| Decision tree | 0.040 | 0.351 | 0.643 | 0.098 |

- The six options are linear regression, RBF support vector regression, decision tree, random forest, k-nearest neighbors and polynomial ridge. Choose at least two. The settings panel exposes parameters for the selected models.
- Scikit-learn's VotingRegressor fits the members on the same training rows. It predicts the weighted sum of model outputs divided by the sum of weights. Equal weights produce the arithmetic mean. Hard and soft voting apply to class labels and probabilities in the classifier.
- Inputs are drawn uniformly from 0 to 5. Gaussian noise is added to the synthetic targets, then a random subset receives a signed shift of magnitude 0.5 to 1.3. The true function is shown only for visual comparison. Test metrics use the actual noisy targets and exact test inputs, independently of the 700-point display grid.
- Higher R² is better. R² can be negative if the squared error exceeds that of predicting the test mean. Lower error metrics are better. RMSE emphasizes larger errors, while the median absolute error is less sensitive to extreme misses.

## Voting classifier

1. Select **Voting classifier** with its defaults. The two-moons dataset has 300 points, noise 0.22, a 25% test split and seed 42.
2. Compare **Hard voting** and **Soft voting** in the sidebar. The colored regions are model predictions. Dot colors are true classes. Rings mark incorrect test predictions.
3. Open **Inspect votes**. The selector lists disagreements first. On sample 3, the SVM and random forest narrowly support class 1. Logistic regression assigns class 0 about 85%. Hard voting chooses class 1 with two votes. Soft voting chooses class 0 with about 60% mean probability.
4. Increase the logistic regression weight and compare both predictions. Switch to **Concentric circles** to explore how a linear boundary handles a nonlinear pattern.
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

The random forest wins on this split. An ensemble can still make mistakes when several members make similar errors. Change the seed to explore how stable the ranking is. Library versions and numerical backends can affect results.

## Run locally

Use Python 3.12. Built-in datasets are generated locally or bundled with scikit-learn. No API keys, accounts or dataset downloads are needed for local use after installation.

### Windows

Extract the ZIP and open the folder containing `app.py`. With Python 3.12 and its Windows launcher installed, double-click `run_windows.bat`. It creates a virtual environment, installs dependencies and starts Streamlit.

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

Open [localhost:8501](http://localhost:8501) if the browser does not open automatically. Stop the server with Ctrl+C. Run from the project root so Streamlit can locate the theme and stylesheet.

## Publish on Streamlit Community Cloud

Follow the [deployment walkthrough](docs/DEPLOYMENT.md) for new and existing GitHub repositories. Use Python 3.12 and the entrypoint `app.py`. The project includes `requirements.txt` for Python and `packages.txt` for Linux dependencies.

### Optional browser build

The included `index.html` runs the same app via [Stlite](https://github.com/whitphx/stlite) and Pyodide. To test this separately, run `python -m http.server 8000 --bind 127.0.0.1` from this directory and open [localhost:8000](http://localhost:8000). Opening the HTML directly from disk blocks dependency loading in most browsers. The browser build needs internet access for the runtime and packages. Its first startup can take a minute. It uses the browser runtime's compatible library versions. Use the regular Streamlit command for the pinned Python environment.

## How classification works

- Choose two to six classifiers. The default three can be combined with k-nearest neighbors, a decision tree and Gaussian Naive Bayes. Sliders adjust training and voting settings. Changes apply automatically.
- Two moons, circles, Gaussian blobs and XOR are synthetic binary datasets. Noise controls feature perturbation or cluster spread. Iris uses all 150 flowers with petal length and width, so every chart displays the actual input space.
- A stratified split preserves class proportions as closely as possible. Feature scaling is fitted within training pipelines. The RBF SVM uses three-fold sigmoid calibration on training data.
- A scikit-learn VotingClassifier fits the selected models once per configuration. The app reuses their class probabilities for both rules. All supported models choose their highest-probability class. The tests compare the resulting predictions with independently fitted hard and soft VotingClassifier instances.
- Hard voting sums the weights for each predicted label. Soft voting computes the weighted average probability of each class. All weights are positive integers. The highest score wins, with exact ties going to the first class in the displayed order.
- The boundary is a grid approximation. Accuracy is calculated directly on held-out samples. Precision, recall and F1 are macro averages, with zero for undefined terms. The CSV reports proportions between zero and one.
- Each result describes one split. Repeatedly adjusting settings after inspecting test scores can bias performance estimates. For model selection, use cross-validation on training data and preserve an untouched final test set.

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
