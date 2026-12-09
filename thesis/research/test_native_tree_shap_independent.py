"""Independent exact-coalition checks of branch encoding; no fitted PVOD model."""
import itertools
import math
import numpy as np
import pytest
import shap
from shap.explainers._tree import TreeEnsemble
from native_tree_shap import encode_columns, encode_tree_dictionary


def original_dictionary():
    # Root and left child both use feature 0. Feature 2 is entirely unused.
    return {'trees': [{
        'children_left': np.array([1, 3, 5, -1, -1, -1, -1]),
        'children_right': np.array([2, 4, 6, -1, -1, -1, -1]),
        'children_default': np.array([1, 3, 5, -1, -1, -1, -1]),
        'features': np.array([0, 0, 1, -1, -1, -1, -1]),
        'thresholds': np.array([1.00000005, -0.250000005, 2.00000011, 0., 0., 0., 0.]),
        'values': np.array([[0.], [0.], [0.], [-1.], [3.], [5.], [11.]]),
        'node_sample_weight': np.array([4., 2., 2., 1., 1., 1., 1.])}],
        'base_offset': 0.375, 'objective': 'squared_error', 'tree_output': 'raw_value'}


def direct_prediction(rows, dtype):
    # No SHAP parser, encoded representation, or ensemble predict is used here.
    values = np.asarray(rows, dtype=dtype).astype(np.float64)
    left = values[:, 0] <= 1.00000005
    leaf = np.where(left, np.where(values[:, 0] <= -0.250000005, -1., 3.),
                    np.where(values[:, 1] <= 2.00000011, 5., 11.))
    return leaf + 0.375


def exact_interventional_values(background, row, dtype):
    width = len(row)
    coalition_values = {}
    for count in range(width + 1):
        for selected in itertools.combinations(range(width), count):
            mixed = background.copy()
            mixed[:, list(selected)] = row[list(selected)]
            coalition_values[frozenset(selected)] = direct_prediction(mixed, dtype).mean()
    result = np.zeros(width)
    for feature in range(width):
        others = [i for i in range(width) if i != feature]
        for count in range(width):
            weight = math.factorial(count)*math.factorial(width-count-1)/math.factorial(width)
            for selected in itertools.combinations(others, count):
                group = frozenset(selected)
                result[feature] += weight*(coalition_values[group | {feature}]-coalition_values[group])
    return result, coalition_values[frozenset()]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_repeated_splits_and_unused_feature_match_exhaustive_interventional_game(dtype):
    background = np.array([[-1., 3., -10.], [0., 0., 10.], [2., 1., 20.], [3., 4., 30.]])
    samples = np.array([[-.250000004, 4., 100.], [1.00000004, 2.00000010, 1.],
                        [1.00000006, 2.00000012, -7.], [3., -1., 0.]])
    parsed = TreeEnsemble(original_dictionary(), model_output='raw')
    dictionary, boundaries = encode_tree_dictionary(parsed, 3)
    explainer = shap.TreeExplainer(dictionary,
        data=shap.maskers.Independent(encode_columns(background, boundaries, dtype), max_samples=4),
        feature_perturbation='interventional', model_output='raw')
    actual = explainer.shap_values(encode_columns(samples, boundaries, dtype), check_additivity=True)
    expected = np.array([exact_interventional_values(background, row, dtype)[0] for row in samples])
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(explainer.expected_value, direct_prediction(background, dtype).mean(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual.sum(axis=1)+explainer.expected_value, direct_prediction(samples, dtype), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(actual[:, 2], 0.)


def test_all_real_branch_boundaries_in_this_tree_with_neighbors():
    parsed = TreeEnsemble(original_dictionary(), model_output='raw')
    dictionary, boundaries = encode_tree_dictionary(parsed, 3)
    encoded_model = TreeEnsemble(dictionary, model_output='raw')
    for dtype in (np.float32, np.float64):
        rows = []
        for feature, thresholds in enumerate(boundaries):
            for threshold in thresholds:
                for value in (np.nextafter(threshold, -np.inf), threshold, np.nextafter(threshold, np.inf)):
                    row = np.array([2., 3., 100.])
                    row[feature] = value
                    rows.append(row)
        rows = np.array(rows)
        np.testing.assert_array_equal(encoded_model.predict(encode_columns(rows, boundaries, dtype)), direct_prediction(rows, dtype))
