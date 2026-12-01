"""Regression checks for explicit routing and context-normalized view fusion."""
import numpy as np
import pytest

from compare_hand_route import use_hand_model
from hand_reliability_gate import fuse_in_context


def test_route_requires_opt_in_and_is_only_for_mechanics():
    assert not use_hand_model('mechanics')
    assert use_hand_model('mechanics',enabled=True)
    assert not use_hand_model('redox',enabled=True)
    assert not use_hand_model('unknown',enabled=True)


def test_context_confidence_gate_uses_experiment_restriction_not_global_mass():
    # Most global RGB mass is on an irrelevant class, but within this experiment
    # background is the best explanation. A local branch must not gain arbitrary
    # weight merely because its total allowed probability mass is larger.
    rgb=np.array([[.06,.90,.04]])
    local=np.array([[.01,.10,.89]])
    support=np.ones(1)
    allowed=np.array([True,False,True])
    old=fuse_in_context(rgb,local,support,allowed,{'mode':'old'})
    gated=fuse_in_context(rgb,local,support,allowed,
                          {'mode':'background-veto','threshold':.5,'normalize_first':False})
    assert old.argmax(1).item()==2
    assert gated.argmax(1).item()==0
    assert gated[0,1]==0 and np.allclose(gated.sum(1),1)


def test_missing_view_fallback_returns_context_rgb_and_does_not_mutate_inputs():
    rgb=np.array([[.7,.1,.2]])
    local=np.array([[.01,.01,.98]])
    before=rgb.copy()
    result=fuse_in_context(rgb,local,np.zeros(1),np.array([True,False,True]),{'mode':'missing-rgb'})
    assert np.allclose(result,[[7/9,0,2/9]])
    assert np.array_equal(rgb,before)


def test_fusion_rejects_empty_context_mass_instead_of_fabricating_background():
    rgb=np.array([[1.,0,0]])
    with pytest.raises(ValueError,match='No allowed probability mass'):
        fuse_in_context(rgb,rgb,np.ones(1),np.array([False,True,False]),{'mode':'old'})


def test_normalize_first_keeps_each_expert_equal_after_context_masking():
    rgb=np.array([[.01,.98,.01]])
    local=np.array([[.8,.1,.1]])
    result=fuse_in_context(rgb,local,np.ones(1),np.array([True,False,True]),{'mode':'normalize-first'})
    assert np.allclose(result,[[.25+4/9,0,.25+1/18]])


def test_fusion_rejects_unknown_support_and_unnormalized_expert_inputs():
    p=np.array([[.6,.4]])
    with pytest.raises(ValueError,match='Invalid hand context support'):
        fuse_in_context(p,p,np.array([np.nan]),np.ones(2,bool),{'mode':'old'})
    with pytest.raises(ValueError,match='normalized global probability'):
        fuse_in_context(p*2,p,np.ones(1),np.ones(2,bool),{'mode':'old'})
