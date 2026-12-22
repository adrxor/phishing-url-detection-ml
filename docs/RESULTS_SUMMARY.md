# Experimental Results Summary

This file records the results produced by the repository implementation using the provided PhiUSIIL CSV file and the configuration stored in `results/experiment_config.json`.

## Dataset and split

- Total records: 235,795
- CSV columns: 56
- Original UCI labels: 100,945 phishing (`label=0`) and 134,850 legitimate (`label=1`)
- Missing cells: 0
- Exact duplicate rows: 0
- Repeated URL rows: 425
- Repeated domain rows: 15,709
- Training partition: 188,636 records
- Test partition: 47,159 records
- Split: stratified random hold-out, test size 20%, random seed 42
- Positive class in the experiment: phishing

## Test-set performance

PR-AUC in this table is average precision. Training and prediction times are measured wall-clock times and may vary by hardware and software versions.

| Feature scenario | Model | Accuracy | Precision | Recall | F1 | Specificity | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full numeric (50) | Logistic Regression | 0.99989 | 1.00000 | 0.99975 | 0.99988 | 1.00000 | 1.00000 | 1.00000 |
| Full numeric (50) | Decision Tree | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| Full numeric (50) | Random Forest | 0.99992 | 1.00000 | 0.99980 | 0.99990 | 1.00000 | 1.00000 | 1.00000 |
| Full numeric (50) | Linear SVM | 0.99998 | 1.00000 | 0.99995 | 0.99998 | 1.00000 | 1.00000 | 1.00000 |
| Full numeric (50) | K-Nearest Neighbors | 0.99707 | 0.99895 | 0.99420 | 0.99657 | 0.99922 | 0.99942 | 0.99931 |
| Without similarity (49) | Logistic Regression | 0.99932 | 0.99955 | 0.99886 | 0.99921 | 0.99967 | 0.99999 | 0.99999 |
| Without similarity (49) | Decision Tree | 0.99896 | 0.99881 | 0.99876 | 0.99879 | 0.99911 | 0.99894 | 0.99810 |
| Without similarity (49) | Random Forest | 0.99977 | 0.99980 | 0.99965 | 0.99973 | 0.99985 | 1.00000 | 1.00000 |
| Without similarity (49) | Linear SVM | 0.99992 | 1.00000 | 0.99980 | 0.99990 | 1.00000 | 1.00000 | 1.00000 |
| Without similarity (49) | K-Nearest Neighbors | 0.99567 | 0.99751 | 0.99237 | 0.99493 | 0.99815 | 0.99888 | 0.99844 |
| URL/host features (21) | Logistic Regression | 0.99979 | 1.00000 | 0.99950 | 0.99975 | 1.00000 | 0.99993 | 0.99995 |
| URL/host features (21) | Decision Tree | 0.99987 | 0.99990 | 0.99980 | 0.99985 | 0.99993 | 0.99986 | 0.99979 |
| URL/host features (21) | Random Forest | 0.99992 | 1.00000 | 0.99980 | 0.99990 | 1.00000 | 0.99994 | 0.99996 |
| URL/host features (21) | Linear SVM | 0.99987 | 1.00000 | 0.99970 | 0.99985 | 1.00000 | 0.99991 | 0.99993 |
| URL/host features (21) | K-Nearest Neighbors | 0.99822 | 0.99975 | 0.99609 | 0.99792 | 0.99981 | 0.99889 | 0.99870 |
| URL/host without similarity (20) | Logistic Regression | 0.99597 | 0.99940 | 0.99118 | 0.99528 | 0.99956 | 0.99848 | 0.99881 |
| URL/host without similarity (20) | Decision Tree | 0.99523 | 0.99431 | 0.99455 | 0.99443 | 0.99574 | 0.99514 | 0.99122 |
| URL/host without similarity (20) | Random Forest | 0.99680 | 0.99841 | 0.99411 | 0.99625 | 0.99881 | 0.99869 | 0.99898 |
| URL/host without similarity (20) | Linear SVM | 0.99676 | 1.00000 | 0.99242 | 0.99620 | 1.00000 | 0.99863 | 0.99901 |
| URL/host without similarity (20) | K-Nearest Neighbors | 0.99442 | 0.99666 | 0.99029 | 0.99347 | 0.99752 | 0.99683 | 0.99610 |

## Interpretation

The highest F1 score in the full numeric scenario was obtained by the Decision Tree (1.00000), while Linear SVM and Random Forest were also near 1.0. After removing `URLSimilarityIndex`, the best F1 score was 0.99990 for Linear SVM. In the 21-feature URL/host scenario, Random Forest achieved an F1 score of 0.99990. In the 20-feature URL/host scenario without the similarity index, Random Forest achieved an F1 score of 0.99625.

These values are exceptionally high and should not be interpreted as proof of real-world generalization. The dataset audit shows that `URLSimilarityIndex` equals 100 for every legitimate record (134,850 of 134,850) and for 786 phishing records. This makes the feature a strong class-associated signal and justifies the explicit ablation scenarios.

The random split is not domain-disjoint or chronological. Since 15,709 rows share a domain with at least one other row, related domains can appear in both partitions. A follow-up study should use a domain-grouped split and a time-based or external-dataset evaluation before making claims about unseen domains or future phishing campaigns.

## Runtime settings

- Random Forest: 30 trees, maximum depth 14, minimum leaf size 3, 50% bootstrap sample per tree.
- KNN: 5 neighbors, distance weighting, up to 12,000 stratified training samples.
- Logistic Regression: maximum 2,000 iterations.
- Linear SVM: `C=1.0`, maximum 5,000 iterations.
- All model comparisons share a fixed stratified 80/20 split with seed 42.

For exact confusion-matrix counts, fit sizes, runtime measurements, and all decimal places, see `results/metrics.csv`.
