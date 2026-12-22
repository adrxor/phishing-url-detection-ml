# Research Notes

This document records the methodological decisions used by the repository. It is intended to make the experiment easier to inspect and reproduce.

## Dataset target semantics

The UCI PhiUSIIL target is named `label`. Its source semantics are unusual for some binary-classification conventions:

- `label = 0`: phishing
- `label = 1`: legitimate

The implementation maps `label == 0` to the positive project target `phishing = 1`.

## Why raw text columns are excluded from the baseline

`FILENAME`, `URL`, `Domain`, `TLD`, and `Title` are not passed directly to the numeric baseline. The project focuses on a controlled comparison of classical classifiers over engineered numeric attributes. This also avoids an uncontrolled high-cardinality encoding of URL, domain, and page-title text.

## Why multiple feature scenarios are included

The full numeric baseline includes `URLSimilarityIndex`. Since this feature is specifically designed to capture similarity information, it is important to test how the results change when it is removed. The URL/host-derived subset provides a smaller-feature experiment; its companion scenario removes the similarity index as well.

The UCI dataset page notes that some attributes are extracted from webpage source code or derived from other features. Therefore, the reduced URL/host scenario must not be described as a model that only needs a raw URL string. A live feature-extraction system is outside the current implementation scope.

## Split protocol

A single stratified random hold-out split is created with a fixed seed and shared across all scenarios and algorithms. This allows direct within-run comparison. The split is not grouped by domain and is not chronological. Repeated domains can therefore appear across train and test partitions, which limits claims about generalization to unseen domains.

## KNN computational setting

KNN stores training samples and computes neighbor distances at prediction time. To keep the full dataset experiment practical, its training subset is capped at 12,000 rows by default using stratified sampling. The output records both the complete training partition size and the effective KNN fit size.

## Metric definitions

The positive class is phishing. Specificity is computed as `TN / (TN + FP)`. PR-AUC in the output is represented by scikit-learn's average precision score. LinearSVC decision scores are used for ranking metrics; they are not calibrated probabilities.

## Dataset citation

Prasad, A., & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.1016/j.cose.2023.103545
