from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .config import ExperimentConfig


def build_models(config: ExperimentConfig) -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2_000,
            solver="lbfgs",
            random_state=config.random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=config.random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=config.random_forest_estimators,
            max_features="sqrt",
            max_depth=config.random_forest_max_depth,
            min_samples_leaf=config.random_forest_min_samples_leaf,
            max_samples=config.random_forest_max_samples,
            n_jobs=-1,
            random_state=config.random_state,
        ),
        "Linear SVM": LinearSVC(
            C=1.0,
            max_iter=config.svm_max_iter,
            dual="auto",
            random_state=config.random_state,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=config.knn_neighbors,
            weights="distance",
            n_jobs=-1,
        ),
    }


def requires_scaling(model_name: str) -> bool:
    return model_name in {"Logistic Regression", "Linear SVM", "K-Nearest Neighbors"}
