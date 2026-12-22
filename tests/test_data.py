import pandas as pd

from phishing_detection.data import audit_dataset, build_target, load_dataset


def test_target_mapping_uses_phishing_as_positive_class():
    frame = pd.DataFrame({"label": [0, 1, 0, 1]})
    result = build_target(frame)
    assert result.tolist() == [1, 0, 1, 0]
    assert result.name == "phishing"


def test_dataset_audit_counts_duplicates_and_labels():
    frame = pd.DataFrame(
        {
            "URL": ["https://a.test", "https://a.test", "https://b.test"],
            "Domain": ["a.test", "a.test", "b.test"],
            "label": [1, 0, 1],
        }
    )
    audit = audit_dataset(frame)
    assert audit["rows"] == 3
    assert audit["duplicate_url_rows"] == 1
    assert audit["duplicate_domain_rows"] == 1
    assert audit["original_label_counts"] == {"0": 1, "1": 2}


def test_load_dataset_rejects_invalid_target(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1, 2], "label": [0, 2]}).to_csv(path, index=False)
    try:
        load_dataset(path)
    except ValueError as exc:
        assert "Unexpected target labels" in str(exc)
    else:
        raise AssertionError("Expected invalid target labels to be rejected")
