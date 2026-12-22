import numpy as np
from sklearn.linear_model import LogisticRegression

from phishing_detection.preprocessing import build_pipeline


def test_preprocessing_pipeline_handles_missing_numeric_values():
    x = np.array([[0.0, 1.0], [1.0, np.nan], [2.0, 0.0], [3.0, 1.0]])
    y = np.array([0, 0, 1, 1])
    pipeline = build_pipeline(LogisticRegression(), scale=True)
    pipeline.fit(x, y)
    prediction = pipeline.predict(x)
    assert len(prediction) == len(y)
