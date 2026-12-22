from phishing_detection.features import get_feature_sets


def test_feature_scenarios_have_expected_sizes():
    columns = [
        "FILENAME", "URL", "Domain", "TLD", "Title", "label",
        "URLLength", "DomainLength", "IsDomainIP", "URLSimilarityIndex",
        "CharContinuationRate", "URLCharProb", "TLDLength", "NoOfSubDomain",
        "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
        "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL",
        "DegitRatioInURL", "NoOfEqualsInURL", "NoOfQMarkInURL",
        "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL",
        "IsHTTPS", "LineOfCode", "LargestLineLength", "HasTitle",
    ]
    scenarios = get_feature_sets(columns)
    assert len(scenarios["url_features"]) == 21
    assert len(scenarios["url_features_without_similarity"]) == 20
    assert "URLSimilarityIndex" not in scenarios["without_similarity"]
    assert "URL" not in scenarios["full_numeric"]
