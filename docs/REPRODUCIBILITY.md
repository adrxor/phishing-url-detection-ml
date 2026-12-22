# Reproducibility Checklist

Before running an experiment:

- [ ] Use Python 3.10 or newer.
- [ ] Install dependencies from `requirements.txt`.
- [ ] Obtain the official PhiUSIIL CSV from UCI.
- [ ] Record the dataset version and checksum if you are preparing a formal report.
- [ ] Keep the random seed and test ratio fixed across compared models.

After running an experiment:

- [ ] Check `results/dataset_audit.json` for row counts, missing values, and duplicates.
- [ ] Check `results/split_info.json` for the train/test distribution.
- [ ] Check `results/feature_metadata.json` to verify which features were used in each scenario.
- [ ] Compare all metrics, not accuracy alone.
- [ ] Inspect confusion matrices and the precision-recall curve.
- [ ] Report the KNN fit sample size separately from the full training partition.
- [ ] State clearly that the split is random and not domain-disjoint or chronological.
- [ ] Do not interpret the benchmark as a live URL scanner unless a matching feature-extraction pipeline has been implemented and tested.
