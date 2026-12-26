# Unit test cases selected by the author and coded with ChatGPT (OpenAI),
# which also helped review and correct them.

import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import helpers


def z(values):
    values = np.asarray(values, dtype=float)
    return (values - values.mean()) / values.std()


class TestPreprocessing(unittest.TestCase):

    def test_training_only_preprocessing(self):

        train = pd.DataFrame({
            "agea": [20., 40., np.nan, 60.],
            "trstprl": [2., 4., np.nan, 6.],
            "female": [0., 0., 1., np.nan],
            "residence_group": ["City", "Village", "City", np.nan],
            "nonvote": [0, 1, 0, 1]
        })

        test = pd.DataFrame({
            "agea": [np.nan, 1000.],
            "trstprl": [np.nan, 9.],
            "female": [np.nan, 1.],
            "residence_group": ["Unknown", np.nan]
        })

        pre = helpers.build_preprocessor(
            ["agea", "trstprl", "female", "residence_group"],
            trust_indicators=True
        )

        pre.fit(train)

        numeric = pre.named_transformers_["numeric"]

        np.testing.assert_allclose(
            numeric.named_steps["imputer"].statistics_,
            [40., 4.]
        )

        np.testing.assert_allclose(
            numeric.named_steps["scaler"].mean_,
            [40., 4.]
        )

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Found unknown categories"
            )
            actual = pre.transform(test)

        self.assertEqual(actual.shape, (2, 5))

        np.testing.assert_allclose(actual, [
            [0., 0., 0., 0., 1.],
            [960. / np.sqrt(200.), 5. / np.sqrt(2.), 1., 0., 0.]
        ])

        np.testing.assert_allclose(
            numeric.named_steps["scaler"].mean_,
            [40., 4.]
        )

        self.assertFalse(any(
            "nonvote" in name
            for name in pre.get_feature_names_out()
        ))

    def test_unknown_predictor_rejected(self):

        for forbidden in ["idno", "nonvote"]:
            with self.subTest(feature=forbidden):
                with self.assertRaises(AssertionError):
                    helpers.build_preprocessor(
                        ["agea", forbidden]
                    )

    def test_quadratic_and_interaction_terms(self):

        age = np.array([20., 30., 40., 50., 60., 70.])
        education = np.array([1., 3., 2., 5., 4., 6.])
        village = np.array([0., 1., 0., 1., 1., 0.])

        train = pd.DataFrame({
            "agea": age,
            "eisced": education,
            "residence_group": np.where(
                village == 1, "Village", "City"
            )
        })

        pre = helpers.build_interaction_preprocessor(
            list(train.columns),
            quadratic=True,
            age_residence=True,
            age_education=True
        )

        actual = pre.fit_transform(train)
        names = list(pre.get_feature_names_out())

        np.testing.assert_allclose(
            actual[:, names.index("quadratic_age__agea")],
            z(age)
        )

        np.testing.assert_allclose(
            actual[:, names.index("quadratic_age__agea^2")],
            z((age - age.mean()) ** 2)
        )

        for prefix, expected in [
            ("age_residence__", z(z(age) * village)),
            ("age_education__", z(z(age) * z(education)))
        ]:
            indices = [
                i for i, name in enumerate(names)
                if name.startswith(prefix)
            ]

            self.assertEqual(len(indices), 1)

            np.testing.assert_allclose(
                actual[:, indices[0]], expected
            )

    def test_pca_training_only_and_variance_target(self):

        rng = np.random.default_rng(42)

        values = (
            rng.normal(size=(24, 1))
            + 0.2 * rng.normal(size=(24, 7))
        )

        values[0, 0] = np.nan
        trust = helpers.TRUST_FEATURES

        train = pd.DataFrame(values, columns=trust)
        train["agea"] = np.arange(24.) + 20

        pre = helpers.build_pca_preprocessor(
            list(train.columns)
        )

        pre.fit(train)

        pipe = pre.named_transformers_["trust_pca"]
        pca = pipe.named_steps["pca"]

        filled = np.where(
            np.isnan(values),
            np.nanmedian(values, axis=0),
            values
        )

        np.testing.assert_allclose(
            pipe.named_steps["scaler"].mean_,
            filled.mean(axis=0)
        )

        self.assertEqual(pca.n_features_in_, 7)
        self.assertFalse(pca.whiten)

        self.assertGreaterEqual(
            pca.explained_variance_ratio_.sum(), 0.8
        )

        if pca.n_components_ > 1:
            self.assertLess(
                pca.explained_variance_ratio_[:-1].sum(),
                0.8
            )

        components = pca.components_.copy()

        test = train.iloc[:2].copy()
        test.loc[:, trust] = test.loc[:, trust] + 100

        actual = pre.transform(test)
        expected = pipe.transform(test[trust])

        np.testing.assert_allclose(
            actual[:, -pca.n_components_:], expected
        )

        np.testing.assert_array_equal(
            pca.components_, components
        )

        self.assertTrue(np.isfinite(actual).all())

    def test_tree_preserves_numeric_scale_and_categories(self):

        train = pd.DataFrame({
            "agea": [20., 40., 60.],
            "residence_group": ["City", "Village", "City"]
        })

        pre = helpers.build_tree_preprocessor(
            list(train.columns)
        )

        pre.fit(train)

        test = pd.DataFrame({
            "agea": [np.nan, 90.],
            "residence_group": ["Village", "Unknown"]
        })

        np.testing.assert_allclose(
            pre.transform(test),
            [[40., 0., 1.], [90., 0., 0.]]
        )


class TestNestedCV(unittest.TestCase):

    def test_outer_validation_never_used_for_fitting(self):

        X = pd.DataFrame(
            {"agea": np.arange(12.)},
            index=np.arange(100, 112)
        )

        y = pd.Series([0, 1] * 6, index=X.index)

        fit_idx = np.arange(8)
        val_idx = np.array([11, 8, 9, 10])

        allowed = set(X.index[fit_idx])
        fit_calls = []

        class CheckedLogisticRegression(LogisticRegression):

            def fit(self, X, y, sample_weight=None):

                seen = set(X.index)

                if not seen.issubset(allowed):
                    raise AssertionError(
                        "Outer validation data leaked into fit."
                    )

                fit_calls.append(seen)

                return super().fit(
                    X, y, sample_weight=sample_weight
                )

        inner = StratifiedKFold(
            n_splits=2,
            shuffle=True,
            random_state=42
        )

        splits = [{
            "train_idx": fit_idx,
            "val_idx": val_idx,
            "inner_splits": list(
                inner.split(X.iloc[fit_idx], y.iloc[fit_idx])
            ),
            "fold_id": 1
        }]

        scores, predictions = helpers.evaluate_nested_cv(
            CheckedLogisticRegression(),
            {"C": [0.1, 1.]},
            X, y, splits, "Synthetic"
        )

        self.assertEqual(len(fit_calls), 5)

        self.assertTrue(all(
            seen < allowed for seen in fit_calls[:-1]
        ))

        self.assertEqual(fit_calls[-1], allowed)
        self.assertEqual(len(scores), 1)

        np.testing.assert_array_equal(
            predictions["row_position"], val_idx
        )

        np.testing.assert_array_equal(
            predictions["actual"], y.iloc[val_idx]
        )

        self.assertTrue(
            predictions["probability"].between(0, 1).all()
        )

        self.assertAlmostEqual(
            scores.loc[0, "roc_auc"],
            roc_auc_score(
                predictions["actual"],
                predictions["probability"]
            )
        )


if __name__ == "__main__":
    unittest.main()
