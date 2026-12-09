"""Exact finite-numeric branch encoding for SHAP 0.53 interventional trees.

SHAP's independent C++ Node stores split thresholds as float32, but native
LightGBM splits use float64. CatBoost's SHAP parser omits scale/bias and native
float32 input conversion. Represent each numeric feature by its rank among the
tree's original split boundaries: x <= T[i] iff searchsorted(T,x,'left') <= i.
Integer thresholds <=2**24 are exactly representable in float32. This preserves
all featurewise background/sample coalitions, tree topology and output units.
No data-fitted transformation, model refit, tolerance relaxation or method change.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from research_runtime import THREADS


def native_predict(model, family, frame):
    """CatBoost prediction has its own thread setting, separate from fitting."""
    return model.predict(frame, thread_count=THREADS) if family == 'CatBoost' else model.predict(frame)


def validate_lightgbm_numeric_semantics(model):
    """Reject finite-input routing/leaf modes outside the branch-rank proof."""
    params = model.booster_.params
    disabled = (None, False, 0, 'false', 'False', '0')
    if params.get('zero_as_missing') not in disabled:
        raise ValueError('LightGBM zero-as-missing routing is unsupported')
    if params.get('linear_tree') not in disabled:
        raise ValueError('LightGBM linear leaves are unsupported')
    pending = [tree['tree_structure'] for tree in model.booster_.dump_model()['tree_info']]
    while pending:
        node = pending.pop()
        if node.get('leaf_coeff') or node.get('leaf_features'):
            raise ValueError('LightGBM linear leaves are unsupported')
        if 'split_index' in node:
            if node.get('missing_type') == 'Zero':
                raise ValueError('LightGBM zero-as-missing routing is unsupported')
            if node.get('decision_type') != '<=':
                raise ValueError('Only numerical less-than-or-equal LightGBM splits are supported')
            pending.extend([node['left_child'], node['right_child']])


def canonical_values(values, dtype):
    result=np.asarray(values,dtype=dtype).astype(np.float64)
    if result.ndim!=2 or not np.isfinite(result).all():
        raise ValueError('Exact branch adapter supports finite numeric matrices only')
    return result


def encode_columns(values, boundaries, dtype=np.float64):
    canonical=canonical_values(values,dtype)
    if canonical.shape[1]!=len(boundaries):
        raise ValueError('Unexpected feature width')
    result=np.empty_like(canonical)
    for j,thresholds in enumerate(boundaries):
        if len(thresholds)>=2**24:
            raise ValueError('Too many unique thresholds for exact float32 integer encoding')
        result[:,j]=np.searchsorted(thresholds,canonical[:,j],side='left')
    return result


def encode_tree_dictionary(parsed, n_features, scale=1., bias=None):
    """Build numerical trees with exact integer split boundaries, same MW leaves."""
    if parsed.trees is None or parsed.num_outputs!=1:
        raise ValueError('Need a parsed single-output numerical tree ensemble')
    boundaries=[]
    for feature in range(n_features):
        values=[]
        for tree in parsed.trees:
            split=tree.children_left>=0
            if np.any(tree.threshold_types[split]!=0):
                raise ValueError('Categorical thresholds are unsupported')
            selected=split & (tree.features==feature)
            values.extend(tree.thresholds[selected].tolist())
        thresholds=np.unique(values)
        if not np.isfinite(thresholds).all() or len(thresholds)>=2**24:
            raise ValueError('Thresholds must be finite and integer-rank representable')
        boundaries.append(thresholds)
    trees=[]
    for tree in parsed.trees:
        split=tree.children_left>=0
        if np.any((tree.features[split]<0)|(tree.features[split]>=n_features)):
            raise ValueError('Split feature is outside the numeric schema')
        thresholds=np.zeros_like(tree.thresholds)
        for feature in np.unique(tree.features[split]):
            selected=split & (tree.features==feature)
            thresholds[selected]=np.searchsorted(boundaries[feature],tree.thresholds[selected],side='left')
        trees.append({'children_left':tree.children_left.copy(),
                      'children_right':tree.children_right.copy(),
                      'children_default':tree.children_default.copy(),
                      'features':tree.features.copy(),'thresholds':thresholds,
                      'values':tree.values.copy()*scale,
                      'node_sample_weight':tree.node_sample_weight.copy()})
    offset=np.asarray(parsed.base_offset,dtype=float)*scale if bias is None else np.asarray([bias],dtype=float)
    return {'trees':trees,'base_offset':offset,'objective':'squared_error',
            'tree_output':'raw_value','internal_dtype':np.float64,'input_dtype':np.float64}, boundaries


class NativeTreeShap:
    def __init__(self, model, family, background, features):
        import shap
        from shap.explainers._tree import TreeEnsemble
        if family not in ('ExtraTrees','LightGBM','CatBoost'):
            raise ValueError('Unsupported native tree family')
        if list(background.columns)!=list(features):
            raise ValueError('Background does not match the original feature schema')
        canonical_values(background,np.float64)
        self.native_model=model
        self.features=list(features)
        self.family=family
        if family=='CatBoost':
            if model.get_cat_feature_indices() or model.get_text_feature_indices() or model.get_embedding_feature_indices():
                raise ValueError('Only finite numerical CatBoost features are supported')
            scale,bias=model.get_scale_and_bias()
            if np.ndim(bias)!=0 or not np.isfinite([scale,bias]).all():
                raise ValueError('Need finite scalar CatBoost scale and bias')
            self.native_dtype=np.float32
        else:
            scale,bias=1.,None
            self.native_dtype=np.float32 if family=='ExtraTrees' else np.float64
            if family=='LightGBM':
                validate_lightgbm_numeric_semantics(model)
        parsed=TreeEnsemble(model, model_output="raw")
        dictionary,self.boundaries=encode_tree_dictionary(parsed,len(features),scale,bias)
        encoded=self.encode(background)
        masker=shap.maskers.Independent(encoded,max_samples=len(encoded))
        self.explainer=shap.TreeExplainer(dictionary,data=masker,feature_names=features,
            feature_perturbation='interventional',model_output='raw')
        if len(self.explainer.data)!=len(background) or self.explainer.feature_perturbation!='interventional':
            raise ValueError('SHAP changed required background or perturbation mode')
        self.metadata={'adapter':'native_branch_rank_v1','family':family,
            'native_input_dtype':str(np.dtype(self.native_dtype)),
            'native_scale':float(scale),'native_bias':float(bias) if bias is not None else None,
            'parsed_base_offset':np.asarray(parsed.base_offset).tolist(),
            'unique_threshold_counts':dict(zip(features,map(len,self.boundaries))),
            'shap_version':shap.__version__,'feature_names_unchanged':True,
            'raw_output_units':'MW','proof':'x<=T[i] iff searchsorted(T,x,side=left)<=i after native input conversion; coordinatewise encoding commutes with featurewise coalition mixing.'}
        self.metadata['background_equivalence']=self.verify_equivalence(background)
        native_mean=float(np.asarray(native_predict(model,family,background)).mean())
        expected=float(np.asarray(self.explainer.expected_value).squeeze())
        if not np.isclose(native_mean,expected,atol=1e-10,rtol=1e-10):
            raise ValueError('Encoded background mean differs from native raw predictions')
        self.metadata.update(native_background_mean_mw=native_mean,encoded_expected_value_mw=expected)

    def encode(self, frame):
        if isinstance(frame,pd.DataFrame) and list(frame.columns)!=self.features:
            raise ValueError('Unexpected feature names/order')
        values=encode_columns(frame,self.boundaries,self.native_dtype)
        return pd.DataFrame(values,columns=self.features,index=frame.index if isinstance(frame,pd.DataFrame) else None)

    def verify_equivalence(self, frame, label='finite_numeric_rows'):
        native=np.asarray(native_predict(self.native_model,self.family,frame),dtype=float)
        represented=np.asarray(self.explainer.model.predict(self.encode(frame)),dtype=float)
        if native.shape!=represented.shape or not np.isfinite(native).all():
            raise ValueError('Native/encoded predictions have invalid shape or values')
        difference=np.abs(native-represented)
        if not np.allclose(native,represented,atol=1e-10,rtol=1e-10):
            raise ValueError(f'Native/encoded prediction mismatch {label}: {difference.max()}')
        return {'label':label,'rows':len(frame),'passed':True,
                'max_abs_error_mw':float(difference.max()),'atol':1e-10,'rtol':1e-10}

    def verify_mixed_coalitions(self, background, sample, seed, n=1024):
        rng=np.random.default_rng(seed)
        a=background.iloc[rng.integers(0,len(background),n)].to_numpy()
        b=sample.iloc[rng.integers(0,len(sample),n)].to_numpy()
        mask=rng.integers(0,2,size=a.shape,dtype=np.int8).astype(bool)
        mixed=pd.DataFrame(np.where(mask,a,b),columns=self.features)
        return self.verify_equivalence(mixed,'random_featurewise_background_sample_coalitions')

    def shap_values(self, frame):
        return np.asarray(self.explainer.shap_values(self.encode(frame),check_additivity=True))

    @property
    def expected_value(self):
        return float(np.asarray(self.explainer.expected_value).squeeze())
