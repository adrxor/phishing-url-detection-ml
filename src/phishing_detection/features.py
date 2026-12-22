from __future__ import annotations

from collections.abc import Iterable


NON_NUMERIC_OR_IDENTIFIER_COLUMNS = {
    "FILENAME",
    "URL",
    "Domain",
    "TLD",
    "Title",
}

URL_FEATURES = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "URLSimilarityIndex",
    "CharContinuationRate",
    "URLCharProb",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]

SCENARIO_DESCRIPTIONS = {
    "full_numeric": "All numeric engineered URL and webpage features (excluding raw identifiers and text).",
    "without_similarity": "All numeric engineered features except URLSimilarityIndex.",
    "url_features": "A predefined set of 21 URL/host-derived numeric features.",
    "url_features_without_similarity": "URL/host-derived numeric features excluding URLSimilarityIndex.",
}


def get_feature_sets(columns: Iterable[str]) -> dict[str, list[str]]:
    column_set = set(columns)
    excluded = NON_NUMERIC_OR_IDENTIFIER_COLUMNS | {"label"}
    full_numeric = sorted(column_set - excluded)

    # Preserve the documented feature order for interpretable URL-only runs.
    url_features = [name for name in URL_FEATURES if name in column_set]

    scenarios = {
        "full_numeric": full_numeric,
        "without_similarity": [name for name in full_numeric if name != "URLSimilarityIndex"],
        "url_features": url_features,
        "url_features_without_similarity": [
            name for name in url_features if name != "URLSimilarityIndex"
        ],
    }

    empty = [name for name, features in scenarios.items() if not features]
    if empty:
        raise ValueError(f"No usable features were found for scenarios: {empty}")

    return scenarios
