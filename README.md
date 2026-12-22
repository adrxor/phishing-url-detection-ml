# Phishing URL Detection with Classical Machine Learning

A reproducible machine-learning project that compares five classical classifiers on the **PhiUSIIL Phishing URL (Website) dataset** from the UCI Machine Learning Repository.

The project includes data auditing, preprocessing, four feature scenarios, model training, evaluation, visualizations, optional model export, and a CSV-based prediction utility.

> **Scope note:** This repository evaluates pre-engineered PhiUSIIL URL and webpage features. It does not crawl a live website or extract all 54 benchmark features from a raw URL. Several dataset attributes are derived from webpage HTML or other page-level information, so a raw URL string alone is not a valid substitute for the feature table.

## Contents

- [Project objectives](#project-objectives)
- [Dataset](#dataset)
- [Methods](#methods)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [Run the experiments](#run-the-experiments)
- [Feature scenarios](#feature-scenarios)
- [Evaluation](#evaluation)
- [Artifacts](#artifacts)
- [Predict with a saved model](#predict-with-a-saved-model)
- [Reproducibility and limitations](#reproducibility-and-limitations)
- [References](#references)
- [Publishing on GitHub](#publishing-on-github)
- [License](#license)

## Project objectives

1. Prepare and audit the PhiUSIIL dataset.
2. Compare Logistic Regression, Decision Tree, Random Forest, Linear Support Vector Machine, and K-Nearest Neighbors.
3. Evaluate models with multiple classification metrics rather than accuracy alone.
4. Examine how performance changes when selected feature groups are removed.
5. Produce plots and machine-readable experiment outputs.

## Dataset

**PhiUSIIL Phishing URL (Website)** is hosted by the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset), dataset ID **967**.

According to UCI, the dataset contains 235,795 records and 54 features, with 134,850 legitimate samples and 100,945 phishing samples. The CSV also contains the target column and an auxiliary filename field. UCI states that the dataset has no missing values and documents the original class mapping as:

| Original `label` | Meaning in UCI | Project target `phishing` |
|---:|---|---:|
| 0 | Phishing | 1 |
| 1 | Legitimate | 0 |

The code explicitly maps the positive class to **phishing = 1**. This makes recall, precision, F1, and the confusion matrix easier to interpret consistently.

### Download the data

The raw CSV is intentionally **not committed** to this repository. The download script retrieves the public archive from UCI:

```bash
python main.py --download
```

Alternatively, download the CSV from the [official UCI dataset page](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset) and place it at:

```text
data/raw/PhiUSIIL_Phishing_URL_Dataset.csv
```

You can also provide a custom path with `--data /path/to/file.csv`.

## Methods

### Data validation and preprocessing

- Validate that the `label` column exists and contains only 0 and 1.
- Audit missing values, exact duplicate rows, repeated URLs, repeated domains, and the distribution of `URLSimilarityIndex` by class.
- Exclude raw identifiers and high-cardinality text fields (`FILENAME`, `URL`, `Domain`, `TLD`, and `Title`) from the numeric baseline.
- Map the original UCI target to `phishing = 1` and `legitimate = 0`.
- Create one stratified train/test split shared by every model and feature scenario.
- Fit median imputation and scaling, where needed, inside each training pipeline. The test partition is only transformed, never used to fit preprocessing steps.

The provided CSV contains no missing values, but the imputer keeps the pipeline robust to future input files with missing numeric values.

### Classifiers

| Classifier | Implementation | Scaling |
|---|---|---|
| Logistic Regression | `sklearn.linear_model.LogisticRegression` | StandardScaler |
| Decision Tree | `sklearn.tree.DecisionTreeClassifier` | Not required |
| Random Forest | `sklearn.ensemble.RandomForestClassifier` | Not required |
| Linear SVM | `sklearn.svm.LinearSVC` | StandardScaler |
| K-Nearest Neighbors | `sklearn.neighbors.KNeighborsClassifier` | StandardScaler |

KNN can be computationally expensive on a large training set. By default, it uses a reproducible stratified training subset of at most 12,000 records; all other classifiers use the complete training partition. The output records both the full training-partition size and the number of rows actually used to fit each model. Set `--knn-train-cap 0` to disable this cap.

## Feature scenarios

Four scenarios are run by default:

| Scenario | Description | Purpose |
|---|---|---|
| `full_numeric` | All 50 numeric engineered features | Main benchmark |
| `without_similarity` | Full numeric features except `URLSimilarityIndex` | Sensitivity analysis for the similarity feature |
| `url_features` | 21 selected URL/host-derived numeric features | Reduced-feature experiment |
| `url_features_without_similarity` | The same URL/host subset without `URLSimilarityIndex` | Tests reduced features without the similarity index |

The URL/host subset is a collection of **precomputed dataset attributes**, not a raw-URL parser. In particular, `URLSimilarityIndex` is a benchmark feature and may depend on the dataset's similarity methodology. This repository does not claim that a newly submitted raw URL can provide every one of these attributes without additional extraction or reference data.

## Setup

Python 3.10 or newer is recommended.

### Linux, macOS, and Windows

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the package in editable mode (required for the `phishing_detection` package imports):

```bash
pip install -e .
```

## Run the experiments

Download the dataset if it is not already present, then run all four scenarios:

```bash
python main.py --download
```

Use a local CSV file:

```bash
python main.py --data data/raw/PhiUSIIL_Phishing_URL_Dataset.csv
```

Run only the main full-feature benchmark:

```bash
python main.py --scenarios full_numeric
```

Run the reduced-feature experiments:

```bash
python main.py --scenarios url_features url_features_without_similarity
```

Save trained model pipelines and predictions:

```bash
python main.py --save-models --save-predictions
```

Change the Random Forest size, random seed, or test ratio:

```bash
python main.py --rf-estimators 120 --random-state 17 --test-size 0.25
```

Change the random seed or test ratio:

```bash
python main.py --random-state 17 --test-size 0.25
```

Show all command-line options:

```bash
python main.py --help
```

### Reproducible default configuration

- Random seed: `42`
- Test size: `0.20`
- Stratified train/test split
- KNN training cap: `12,000`
- Random Forest trees: `30` (maximum depth 14, minimum leaf size 3, 50% bootstrap sample per tree)
- KNN neighbors: `5`
- Linear SVM: `C=1.0`

The exact settings used in a run are saved to `results/experiment_config.json`.

## Evaluation

The positive class is phishing. The following metrics are reported:

- **Accuracy:** fraction of all predictions that are correct.
- **Precision:** fraction of predicted phishing samples that are phishing.
- **Recall:** fraction of phishing samples correctly detected.
- **F1-score:** harmonic mean of precision and recall.
- **Specificity:** fraction of legitimate samples correctly identified.
- **ROC-AUC:** area under the receiver operating characteristic curve.
- **PR-AUC:** average precision, summarizing the precision–recall curve.
- **Training and prediction time:** wall-clock time measured during the run.
- **Confusion matrix:** TN, FP, FN, and TP counts.

`LinearSVC` does not produce calibrated probabilities in this configuration. Its decision scores are used to calculate ranking metrics such as ROC-AUC and average precision.

## Artifacts

The repository includes one completed example run from the supplied CSV. After a fresh successful run, the generated artifacts include:

```text
results/
├── dataset_audit.json
├── experiment_config.json
├── feature_metadata.json
├── metrics.csv
├── metrics.json
├── split_info.json
└── random_forest_feature_importance.csv

figures/
├── dataset_distribution.png
├── url_similarity_diagnostic.png
├── experimental_workflow.png
├── model_comparison_full_numeric.png
├── confusion_matrix_*.png
├── roc_curves.png
├── precision_recall_curves.png
└── random_forest_feature_importance.png
```

The interpretation of the completed example run is documented in [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md). If `--save-predictions` is enabled, per-model predictions are written under `results/predictions/`. If `--save-models` is enabled, model pipelines are written under `models/<scenario>/`.

## Predict with a saved model

First train and save models:

```bash
python main.py --scenarios full_numeric --save-models
```

Then provide a CSV containing the feature columns recorded for that model. The input must contain the **engineered PhiUSIIL features**, not just a single raw URL string:

```bash
python scripts/predict.py \
  --model models/full_numeric/random_forest.joblib \
  --input path/to/engineered_features.csv \
  --output results/new_predictions.csv
```

The output contains the predicted class and, when supported by the estimator, a phishing probability. For `LinearSVC`, the output contains a decision score instead of a calibrated probability.

## Reproducibility and limitations

1. **Random-split evaluation:** the default split is stratified and random, not time-based or domain-disjoint. Similar domains may occur in both partitions. Results therefore describe performance under this split and should not be interpreted as proof of generalization to unseen domains or future phishing campaigns.
2. **Similarity-feature dependence:** UCI documents `URLSimilarityIndex` as one of the engineered dataset features. The audit and feature-ablation experiments make its contribution visible. A high score with this feature does not by itself establish robust detection in a live environment.
3. **Page-level attributes:** PhiUSIIL represents URLs and their corresponding webpages. Some variables are derived from webpage source code. Live use requires an extraction component that can safely and consistently compute the same features.
4. **KNN cap:** KNN uses a configurable stratified subset for practical runtime. Its fit sample size is recorded separately.
5. **No live blocking:** this is a research benchmark, not a browser extension, URL reputation service, or production security control.

Recommended next steps include domain-disjoint evaluation, temporal evaluation on newer data, calibration and threshold analysis, and testing on an independently collected dataset.

## References

1. Prasad, A., & Chandra, S. (2024). *PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning*. **Computers & Security, 136**, 103545. https://doi.org/10.1016/j.cose.2023.103545
2. Prasad, A., & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)* [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset
3. Bahaghighat, M., Ghasemi, A., & Ozen, F. (2023). *A high-accuracy phishing website detection method based on machine learning*. **Journal of Information Security and Applications, 77**, 103553. https://doi.org/10.1016/j.jisa.2023.103553
4. Aung, E. M., & Yamana, H. (2024). *PhiSN: Phishing URL Detection Using Segmentation and NLP Features*. **Journal of Information Processing, 32**, 973–989. https://doi.org/10.2197/ipsjjip.32.973
5. Rashid, R., Doyle, J., Han, S., & Seneviratne, A. (2024). *Phishing URL detection generalisation using Unsupervised Domain Adaptation*. **Computer Networks, 245**, 110398. https://doi.org/10.1016/j.comnet.2024.110398
6. Ghalechyan, H., et al. (2024). *Phishing URL detection with neural networks: an empirical study*. **Scientific Reports, 14**, 25134. https://doi.org/10.1038/s41598-024-74725-6
7. Etem, O., & Teke, M. (2024). *Advanced Phishing Detection: Leveraging t-SNE Feature Extraction and Machine Learning on a Comprehensive URL Dataset*. **Acta Infologica, 8**(2), 213–221. https://doi.org/10.26650/acin.1521835

## Publishing on GitHub

See [`docs/GITHUB_UPLOAD.md`](docs/GITHUB_UPLOAD.md) for the Git commands to create and push this repository.

## License

The source code in this repository is released under the MIT License. The PhiUSIIL dataset is a separate work distributed by UCI under **CC BY 4.0**; see the [UCI dataset page](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset) and cite its authors when redistributing or using the data. The dataset itself is not bundled with this repository.

---

**Maintainer:** Replace `Your Name` in `pyproject.toml`, `CITATION.cff`, and `LICENSE` with your own name before publishing.

The repository includes an example run on the supplied UCI CSV in `results/` and `figures/`. These results are dataset- and split-specific; rerun the project to produce your own results on a fresh copy of the dataset.
