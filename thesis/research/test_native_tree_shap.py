"""Exact branch-adapter proofs, including adversarial float32 threshold rounding."""
import numpy as np
import pandas as pd
import pytest
import shap
from shap.explainers._tree import TreeEnsemble
from native_tree_shap import canonical_values,encode_columns,encode_tree_dictionary,validate_lightgbm_numeric_semantics,native_predict
from types import SimpleNamespace


@pytest.mark.parametrize('dtype',[np.float64,np.float32])
def test_rank_equivalence_at_every_threshold_and_neighbors(dtype):
    T=np.unique(np.array([-1e20,-7.1,-1.,-1e-20,-0.,1e-20,1.,1.00000005,3.141592653589793,1e20]))
    X=np.concatenate([T,np.nextafter(T,-np.inf),np.nextafter(T,np.inf),[-9.,0.,2.,1e30]])[:,None]
    encoded=encode_columns(X,[T],dtype)[:,0]
    native=canonical_values(X,dtype)[:,0]
    for i,threshold in enumerate(T):
        np.testing.assert_array_equal(native<=threshold,encoded<=i)


def test_encode_is_featurewise_and_commutes_with_coalition_mixing():
    rng=np.random.default_rng(12)
    T=[np.unique(rng.normal(size=50)) for _ in range(7)]
    a,b=rng.normal(size=(100,7)),rng.normal(size=(100,7))
    mask=rng.integers(0,2,size=a.shape).astype(bool)
    for dtype in (np.float64,np.float32):
        np.testing.assert_array_equal(encode_columns(np.where(mask,a,b),T,dtype),
            np.where(mask,encode_columns(a,T,dtype),encode_columns(b,T,dtype)))


def test_unused_feature_and_negative_zero_are_preserved_as_equivalence_classes():
    X=np.array([[-0.,-4.],[0.,100.],[1e-40,200.]])
    encoded=encode_columns(X,[np.array([0.]),np.array([])])
    np.testing.assert_array_equal(encoded,[[0,0],[0,0],[1,0]])


@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_missing_or_nonfinite_paths_fail_closed(bad):
    with pytest.raises(ValueError,match='finite'):
        encode_columns([[bad]],[np.array([0.])])


def single_tree(threshold=1.00000005):
    return {'trees':[{'children_left':np.array([1,-1,-1]),'children_right':np.array([2,-1,-1]),
        'children_default':np.array([1,-1,-1]),'features':np.array([0,-1,-1]),
        'thresholds':np.array([threshold,0.,0.]),'values':np.array([[2.5],[1.],[4.]]),
        'node_sample_weight':np.array([2.,1.,1.])}], 'base_offset':0.,
        'objective':'squared_error','tree_output':'raw_value'}


def test_integer_threshold_adapter_corrects_real_independent_kernel_rounding():
    original=single_tree()
    parsed=TreeEnsemble(original, model_output="raw")
    dictionary,boundaries=encode_tree_dictionary(parsed,1)
    background=np.array([[1.],[1.0000001]])
    sample=np.array([[1.00000002],[1.00000008]])
    raw=parsed.predict(sample)
    # Native double split sees left/right; float32 threshold alone rounds to1.0.
    np.testing.assert_array_equal(raw,[1.,4.])
    assert np.float32(1.00000005)==1.
    masker=shap.maskers.Independent(encode_columns(background,boundaries),max_samples=2)
    exact=shap.TreeExplainer(dictionary,masker,feature_perturbation='interventional',model_output='raw')
    phi=exact.shap_values(encode_columns(sample,boundaries),check_additivity=True)
    np.testing.assert_allclose(phi[:,0],[-1.5,1.5],atol=1e-12,rtol=0)
    np.testing.assert_allclose(exact.expected_value+phi.sum(axis=1),raw,atol=1e-12,rtol=0)


def test_native_scale_bias_are_explicit_and_linearly_preserve_mw_contributions():
    parsed=TreeEnsemble(single_tree(0.), model_output="raw")
    dictionary,T=encode_tree_dictionary(parsed,1,scale=2.5,bias=3.75)
    X=np.array([[-1.],[1.]])
    explainer=shap.TreeExplainer(dictionary,shap.maskers.Independent(encode_columns(X,T),max_samples=2),
        feature_perturbation='interventional',model_output='raw')
    values=explainer.shap_values(encode_columns(X,T))
    np.testing.assert_allclose(explainer.model.predict(encode_columns(X,T)),parsed.predict(X)*2.5+3.75,atol=1e-12)
    np.testing.assert_allclose(values[:,0],[-3.75,3.75],atol=1e-12)
    assert explainer.expected_value==10.


def test_original_tree_arrays_are_not_mutated():
    parsed=TreeEnsemble(single_tree(), model_output="raw")
    before=parsed.thresholds.copy(),parsed.values.copy()
    encode_tree_dictionary(parsed,1,scale=4.,bias=2.)
    np.testing.assert_array_equal(parsed.thresholds,before[0])
    np.testing.assert_array_equal(parsed.values,before[1])


@pytest.mark.parametrize('params,node,match',[
    ({'zero_as_missing':True},{'leaf_value':1.},'zero-as-missing'),
    ({'linear_tree':'true'},{'leaf_value':1.},'linear'),
    ({},{'leaf_coeff':[1.],'leaf_features':[0]},'linear'),
    ({},{'split_index':0,'missing_type':'Zero'},'zero-as-missing'),
    ({},{'split_index':0,'decision_type':'=='},'numerical'),
])
def test_lightgbm_unsupported_finite_numeric_modes_fail_closed(params,node,match):
    model=SimpleNamespace(booster_=SimpleNamespace(params=params,
        dump_model=lambda:{'tree_info':[{'tree_structure':node}]}))
    with pytest.raises(ValueError,match=match):
        validate_lightgbm_numeric_semantics(model)


def test_lightgbm_ordinary_numeric_finite_routing_passes():
    node={'split_index':0,'missing_type':'None','decision_type':'<=',
          'left_child':{'leaf_value':1.},'right_child':{'leaf_value':4.}}
    model=SimpleNamespace(booster_=SimpleNamespace(params={'linear_tree':False,'zero_as_missing':False},
        dump_model=lambda:{'tree_info':[{'tree_structure':node}]}))
    validate_lightgbm_numeric_semantics(model)


def test_catboost_native_prediction_receives_explicit_eight_thread_bound():
    calls=[]
    def predict(frame, **kwargs):
        calls.append(kwargs)
        return np.asarray(frame)
    model=SimpleNamespace(predict=predict)
    for family in ('CatBoost','LightGBM','ExtraTrees'):
        np.testing.assert_array_equal(native_predict(model,family,[2.,4.]),[2.,4.])
    assert calls==[{'thread_count':8},{},{}]
