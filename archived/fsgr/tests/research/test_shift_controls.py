import numpy as np
import pytest
from fsgr.research.shift_controls import positional_controls, rank_map


def test_axis_controls_preserve_values_and_compose_to_full_shift():
    a = np.arange(20, dtype=np.float16).reshape(4, 5)/20
    rows = dict(positional_controls({'a':a,'b':a[::-1].copy()}, {'a':(2,3),'b':(1,2)}))
    r=rows['a']
    for kind in ['aligned','vertical','horizontal','shifted']:
        assert np.array_equal(np.sort(a.ravel()),np.sort(r[kind].ravel()))
    assert np.array_equal(np.roll(r['vertical'],3,axis=1),r['shifted'])
    assert np.array_equal(a,np.arange(20,dtype=np.float16).reshape(4,5)/20)


def test_residual_removes_only_other_map_row_profile_and_preserves_content():
    a=np.array([[.1,.3],[.7,.9]],dtype=np.float16)
    b=np.array([[.2,.2],[.8,.8]],dtype=np.float16)
    r=dict(positional_controls({'a':a,'b':b},{'a':(1,1),'b':(1,1)}))['a']
    assert np.array_equal(r['residual'],rank_map(a.astype(float)-b.astype(float).mean(1,keepdims=True)))
    assert r['residual'][0,1]>r['residual'][0,0]
    assert np.array_equal(r['template'],rank_map(b))


def test_equal_values_receive_equal_midrank():
    a=rank_map(np.array([[1.,1.],[3.,3.]]))
    assert np.array_equal(a,np.array([[.25,.25],[.75,.75]],dtype=np.float16))
    assert np.array_equal(rank_map(np.ones((2,2))),np.full((2,2),.5,dtype=np.float16))


@pytest.mark.parametrize('maps,offsets',[
    ({'a':np.ones((2,2))},{'a':(1,1)}),
    ({'a':np.ones((2,2)),'b':np.ones((3,2))},{'a':(1,1),'b':(1,1)}),
    ({'a':np.ones((2,2)),'b':np.full((2,2),np.nan)},{'a':(1,1),'b':(1,1)}),
])
def test_invalid_controls_rejected(maps,offsets):
    with pytest.raises(ValueError):list(positional_controls(maps,offsets))
