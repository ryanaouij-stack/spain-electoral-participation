# Reusable preprocessing and evaluation functions developed jointly with
# ChatGPT (OpenAI) throughout the project, from the author's pipeline
# design, and continuously reviewed and adapted by the author.


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# Define feature types
NUMERIC_FEATURES = [
    "agea",
    "eisced",
    "income_decile",
    "household_size_capped",
    "hincfel",
    "political_interest"
]

BINARY_FEATURES = [
    "female",
    "born_abroad",
    "income_not_reported"
]

CATEGORICAL_FEATURES = [
    "activity_group",
    "residence_group",
    "nuts1_region",
    "marital_group"
]

TRUST_FEATURES = [
    "trstprl",
    "trstlgl",
    "trstplc",
    "trstplt",
    "trstprt",
    "trstep",
    "trstun"
]


def build_preprocessor(features, trust_indicators=False):
    """Construct a reusable preprocessing pipeline."""

    numeric = [
        f for f in features
        if f in NUMERIC_FEATURES + TRUST_FEATURES
    ]

    binary = [
        f for f in features
        if f in BINARY_FEATURES
    ]

    categorical = [
        f for f in features
        if f in CATEGORICAL_FEATURES
    ]

    assert set(features) == set(
        numeric + binary + categorical
    ), "Unclassified predictor detected."

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        ))
    ])

    transformers = []

    if numeric:
        transformers.append(
            ("numeric", numeric_pipeline, numeric)
        )

    if binary:
        transformers.append(
            ("binary", binary_pipeline, binary)
        )

    if categorical:
        transformers.append(
            ("categorical", categorical_pipeline, categorical)
        )

    trust = [
        f for f in features if f in TRUST_FEATURES
    ]

    if trust_indicators and trust:
        transformers.append(
            ("trust_missing",
             MissingIndicator(features="all"),
             trust)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0
    )


import pandas as pd

from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def evaluate_nested_cv(
    estimator,
    param_grid,
    X,
    y,
    nested_splits,
    model_name
):
    """Evaluate a model using nested cross-validation."""

    records = []
    prediction_records = []

    for fold in nested_splits:

        train_idx = fold["train_idx"]
        val_idx = fold["val_idx"]

        X_fit = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_fit = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # Select hyperparameters using inner CV
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            scoring="neg_log_loss",
            cv=fold["inner_splits"],
            refit=True,
            n_jobs=1,
            error_score="raise"
        )

        search.fit(X_fit, y_fit)

        # Evaluate on the outer validation fold
        probabilities = search.predict_proba(X_val)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        record = {
            "model": model_name,
            "fold_id": fold["fold_id"],
            "roc_auc": roc_auc_score(y_val, probabilities),
            "average_precision": average_precision_score(
                y_val, probabilities
            ),
            "accuracy": accuracy_score(y_val, predictions),
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_val, predictions, zero_division=0
            )
        }

        for parameter, value in search.best_params_.items():
            record["param_" + parameter] = value

        records.append(record)

        # Store out-of-fold probabilities
        prediction_records.append(pd.DataFrame({
            "model": model_name,
            "fold_id": fold["fold_id"],
            "row_position": val_idx,
            "actual": y_val.to_numpy(),
            "probability": probabilities
        }))

        if fold["fold_id"] % 10 == 0:
            print(
                f"{model_name}: "
                f"{fold['fold_id']}/{len(nested_splits)} "
                "outer folds completed."
            )

    return (
        pd.DataFrame(records),
        pd.concat(prediction_records, ignore_index=True)
    )

from sklearn.preprocessing import PolynomialFeatures


def build_quadratic_preprocessor(
    features,
    trust_indicators=False
):
    """Construct a preprocessor with a quadratic age term."""

    assert "agea" in features

    remaining_features = [
        f for f in features if f != "agea"
    ]

    preprocessor = build_preprocessor(
        remaining_features,
        trust_indicators=trust_indicators
    )

    # Centre age before constructing polynomial terms
    age_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("centering", StandardScaler(with_std=False)),
        ("polynomial", PolynomialFeatures(
            degree=2,
            include_bias=False
        )),
        ("scaler", StandardScaler())
    ])

    preprocessor.transformers.append(
        ("quadratic_age", age_pipeline, ["agea"])
    )

    return preprocessor

from sklearn.preprocessing import FunctionTransformer


def multiply_age_by_features(X):
    """Multiply centred and scaled age by other features."""
    return X[:, :1] * X[:, 1:]


def interaction_feature_names(transformer, input_features):
    """Generate readable interaction feature names."""
    return [
        f"{input_features[0]}_x_{feature}"
        for feature in input_features[1:]
    ]


def build_interaction_preprocessor(
    features,
    quadratic=True,
    age_residence=False,
    age_education=False,
    trust_indicators=False
):
    """Construct a preprocessor with selected age interactions."""

    if quadratic:
        preprocessor = build_quadratic_preprocessor(
            features,
            trust_indicators=trust_indicators
        )
    else:
        preprocessor = build_preprocessor(
            features,
            trust_indicators=trust_indicators
        )

    age_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    if age_residence:

        assert "residence_group" in features

        residence_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="most_frequent"
            )),
            ("encoder", OneHotEncoder(
                drop="first",
                handle_unknown="ignore"
            ))
        ])

        interaction_pipeline = Pipeline([
            ("prepare", ColumnTransformer([
                ("age", age_pipeline, ["agea"]),
                ("residence", residence_pipeline,
                 ["residence_group"])
            ], sparse_threshold=0.0)),

            ("interaction", FunctionTransformer(
                multiply_age_by_features,
                feature_names_out=interaction_feature_names
            )),

            ("scaler", StandardScaler())
        ])

        preprocessor.transformers.append(
            ("age_residence",
             interaction_pipeline,
             ["agea", "residence_group"])
        )

    if age_education:

        assert "eisced" in features

        education_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        interaction_pipeline = Pipeline([
            ("prepare", ColumnTransformer([
                ("age", age_pipeline, ["agea"]),
                ("education", education_pipeline,
                 ["eisced"])
            ], sparse_threshold=0.0)),

            ("interaction", FunctionTransformer(
                multiply_age_by_features,
                feature_names_out=interaction_feature_names
            )),

            ("scaler", StandardScaler())
        ])

        preprocessor.transformers.append(
            ("age_education",
             interaction_pipeline,
             ["agea", "eisced"])
        )

    return preprocessor


from sklearn.decomposition import PCA


def build_pca_preprocessor(
    features,
    variance_target=0.80,
    quadratic=True,
    age_residence=False,
    age_education=False,
    trust_indicators=False
):
    """Construct a preprocessor with PCA on trust variables."""

    trust = [
        f for f in features
        if f in TRUST_FEATURES
    ]

    remaining_features = [
        f for f in features
        if f not in TRUST_FEATURES
    ]

    assert len(trust) == len(TRUST_FEATURES)

    assert 0 < variance_target < 1

    # Preserve the selected demographic specification
    preprocessor = build_interaction_preprocessor(
        remaining_features,
        quadratic=quadratic,
        age_residence=age_residence,
        age_education=age_education,
        trust_indicators=False
    )

    # Reduce institutional trust dimensionality
    trust_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(
            n_components=variance_target,
            svd_solver="full",
            whiten=False
        ))
    ])

    preprocessor.transformers.append(
        ("trust_pca", trust_pipeline, trust)
    )

    # Preserve missingness indicators if selected
    if trust_indicators:

        preprocessor.transformers.append(
            ("trust_missing",
             MissingIndicator(features="all"),
             trust)
        )

    return preprocessor


def build_tree_preprocessor(features):
    """Construct preprocessing for decision tree models."""

    numeric = [
        f for f in features
        if f in NUMERIC_FEATURES + TRUST_FEATURES
    ]

    binary = [
        f for f in features
        if f in BINARY_FEATURES
    ]

    categorical = [
        f for f in features
        if f in CATEGORICAL_FEATURES
    ]

    assert set(features) == set(
        numeric + binary + categorical
    ), "Unclassified predictor detected."

    transformers = []

    # Impute numerical predictors without scaling
    if numeric:

        transformers.append((
            "numeric",
            SimpleImputer(strategy="median"),
            numeric
        ))

    # Impute binary predictors
    if binary:

        transformers.append((
            "binary",
            SimpleImputer(strategy="most_frequent"),
            binary
        ))

    # Preserve all categorical levels
    if categorical:

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="most_frequent"
            )),
            ("encoder", OneHotEncoder(
                drop=None,
                handle_unknown="ignore"
            ))
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical
        ))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0
    )


# Shared evaluation functions, moved from Notebooks 04 and 05 so that
# the same code is not repeated (Requirement 4.9).

import numpy as np

from sklearn.base import clone
from sklearn.metrics import precision_recall_curve


def corrected_standard_error(differences, validation_training_ratio):
    """Corrected standard error of a mean paired difference across
    repeated cross-validation folds (Nadeau and Bengio, 2003)."""

    differences = pd.Series(differences, dtype=float)

    return float(
        differences.std(ddof=1)
        * np.sqrt(
            1 / len(differences)
            + validation_training_ratio
        )
    )


def fixed_parameter_oof_predictions(
    pipeline,
    parameters,
    X,
    y,
    splits,
    model_name
):
    """Out-of-fold probabilities with fixed hyperparameters
    on repeated cross-validation splits."""

    prediction_records = []

    for fold_id, (train_idx, val_idx) in enumerate(
        splits, start=1
    ):

        fixed_pipeline = clone(pipeline).set_params(
            **parameters
        )

        fixed_pipeline.fit(
            X.iloc[train_idx],
            y.iloc[train_idx]
        )

        probabilities = fixed_pipeline.predict_proba(
            X.iloc[val_idx]
        )[:, 1]

        prediction_records.append(pd.DataFrame({
            "model": model_name,
            "fold_id": fold_id,
            "row_position": val_idx,
            "actual": y.iloc[val_idx].to_numpy(),
            "probability": probabilities
        }))

    return pd.concat(
        prediction_records,
        ignore_index=True
    )


def select_f1_threshold(y_true, probabilities):
    """Probability threshold maximising F1 among the
    observed precision-recall thresholds."""

    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(thresholds),
        where=(precision[:-1] + recall[:-1]) > 0
    )

    best_idx = np.argmax(f1_values)

    return float(thresholds[best_idx])
