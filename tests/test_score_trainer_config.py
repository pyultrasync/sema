from __future__ import annotations

import pandas as pd
import pytest

from ai_sema import feature_panel, score_trainer
from tests.test_score_trainer import MIN_TRAIN, _features, _panel


@pytest.fixture(scope="module")
def inputs():
    features = _features()
    return features, _panel(features, 1.0)


@pytest.fixture(scope="module")
def default_scores(inputs):
    return score_trainer.build_scores(*inputs, MIN_TRAIN)


@pytest.mark.parametrize("family", score_trainer.FAMILIES)
def test_declared_defaults_equal_no_config(inputs, default_scores, family):
    scores = score_trainer.build_scores(*inputs, MIN_TRAIN, config=score_trainer.training_config(family))
    assert list(scores.columns) == [family]
    pd.testing.assert_series_equal(scores[family], default_scores[family], check_exact=True)


def test_defaults_derived_from_fixed_params():
    st = score_trainer
    assert st.training_config("ridge").regularisation == st.RIDGE_PARAMS["alpha"]
    ranker = st.training_config("boosted_ranker")
    assert (ranker.depth, ranker.learning_rate, ranker.seed) == (
        st.RANKER_PARAMS["max_depth"],
        st.RANKER_PARAMS["learning_rate"],
        st.RANKER_PARAMS["random_state"],
    )
    tree = st.training_config("boosted_tree")
    assert (tree.learning_rate, tree.regularisation, tree.seed) == (
        st.TREE_PARAMS["learning_rate"],
        st.TREE_PARAMS["l2_regularization"],
        st.TREE_PARAMS["random_state"],
    )
    mlp = st.training_config("mlp_ensemble")
    assert mlp.seed == st.MLP_SEEDS[0]
    assert mlp.regularisation == st.MLP_PARAMS["alpha"]
    assert tree.features == tuple(feature_panel.FEATURES)


@pytest.mark.parametrize(
    "family, settings", [("ridge", {"features": ("momentum",)}), ("boosted_tree", {"depth": 2})]
)
def test_differing_setting_changes_scores(inputs, family, settings):
    base = score_trainer.build_scores(*inputs, MIN_TRAIN, config=score_trainer.training_config(family))
    changed = score_trainer.build_scores(*inputs, MIN_TRAIN, config=score_trainer.training_config(family, **settings))
    assert not base[family].equals(changed[family])


def test_unknown_key_refused():
    with pytest.raises(score_trainer.ScoreTrainerRefused) as exc:
        score_trainer.training_config("boosted_tree", max_depth=3)
    assert exc.value.reason == "config-unknown-key"


def test_unknown_feature_refused(inputs):
    config = score_trainer.training_config("ridge", features=("momentum", "not_a_feature"))
    with pytest.raises(score_trainer.ScoreTrainerRefused) as exc:
        score_trainer.build_scores(*inputs, MIN_TRAIN, config=config)
    assert exc.value.reason == "config-unknown-feature"


@pytest.mark.parametrize(
    "family, settings",
    [
        ("ridge", {"depth": 3}),
        ("ridge", {"seed": 1}),
        ("mlp_ensemble", {"learning_rate": 0.1}),
        ("mlp_ensemble", {"depth": 2}),
    ],
)
def test_inapplicable_setting_refused(family, settings):
    with pytest.raises(score_trainer.ScoreTrainerRefused) as exc:
        score_trainer.training_config(family, **settings)
    assert exc.value.reason == "config-inapplicable"


@pytest.mark.parametrize(
    "family, settings",
    [
        ("boosted_tree", {"seed": None}),
        ("boosted_ranker", {"depth": 0}),
        ("ridge", {"features": ()}),
        ("ridge", {"features": ["momentum"]}),
        ("boosted_tree", {"learning_rate": True}),
    ],
)
def test_invalid_value_refused(family, settings):
    with pytest.raises(score_trainer.ScoreTrainerRefused) as exc:
        score_trainer.training_config(family, **settings)
    assert exc.value.reason == "config-invalid"


def test_unknown_family_refused():
    with pytest.raises(score_trainer.ScoreTrainerRefused) as exc:
        score_trainer.training_config("lasso")
    assert exc.value.reason == "config-unknown-family"
