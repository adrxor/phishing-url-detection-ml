# Results

The CSV/JSON files in this directory were generated from the provided PhiUSIIL CSV using the configuration recorded in `experiment_config.json`.

- `metrics.csv` / `metrics.json`: 20 test-set result rows (four feature scenarios and five classifiers).
- `dataset_audit.json`: dataset quality and class-label audit.
- `split_info.json`: shared stratified train/test split details.
- `feature_metadata.json`: the exact feature names used in each scenario.
- `random_forest_feature_importance.csv`: feature importance from the full numeric Random Forest model.
- `scenario_summary.csv`: mean classifier scores by feature scenario.
- `data_provenance.json`: file size and SHA-256 checksum of the CSV used for this run.

The raw dataset and per-row prediction files are not included. Re-run the experiment to regenerate them.
