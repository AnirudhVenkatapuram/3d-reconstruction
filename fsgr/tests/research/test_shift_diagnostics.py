import numpy as np
import pytest
from fsgr.research.shift_diagnostics import tile_boxes,replace_region,detail_proxy


def test_tiles_cover_nondivisible_image_exactly_once():
    count=np.zeros((17,23),int)
    for x0,y0,x1,y1 in tile_boxes(17,23):count[y0:y1,x0:x1]+=1
    assert len(tile_boxes(17,23))==16 and np.all(count==1)


def test_complementary_swaps_change_only_the_declared_region_and_do_not_mutate_inputs():
    a=np.zeros((8,9,3),np.uint8);b=np.full_like(a,255);box=(2,1,7,6)
    inside=replace_region(a,b,box);outside=replace_region(a,b,box,outside=True)
    assert np.all(inside[1:6,2:7]==255) and np.all(outside[1:6,2:7]==0)
    assert np.all(inside.astype(int)+outside.astype(int)==255)
    assert not np.any(a) and np.all(b==255)


def test_same_image_swaps_are_identity():
    a=np.arange(8*9*3,dtype=np.uint8).reshape(8,9,3)
    assert np.array_equal(replace_region(a,a,(1,2,4,7)),a)


def test_flat_field_has_zero_detail_and_edge_has_local_response():
    a=np.full((12,12,3),128,np.uint8);assert not detail_proxy(a).any()
    a[:,6:]=255;d=detail_proxy(a)
    assert d[:,5:7].sum()>0 and not d[:,:4].any() and not d[:,8:].any()


@pytest.mark.parametrize('box',[(0,0,0,1),(-1,0,4,4),(0,0,11,4)])
def test_invalid_region_rejected(box):
    with pytest.raises(ValueError):replace_region(np.zeros((5,5,3)),np.ones((5,5,3)),box)
