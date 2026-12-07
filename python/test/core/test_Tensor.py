# python/test/core/test_Tensor.py
import pytest

from flowmatrix._cBasic import _cTensor




def test_create_2d_and_read():
    t = _cTensor([[1.0, 2.0], [3.0, 4.0]])
    assert t[0, 0] == 1.0
    assert t[0, 1] == 2.0
    assert t[1, 0] == 3.0
    assert t[1, 1] == 4.0


def test_create_1d_and_read():
    t = _cTensor([10.0, 20.0, 30.0])
    assert t[0] == 10.0
    assert t[1] == 20.0
    assert t[2] == 30.0



def test_setitem_changes_value():
    t = _cTensor([[1.0, 2.0], [3.0, 4.0]])
    t[0, 0] = 99.0
    assert t[0, 0] == 99.0
    assert t[0, 1] == 2.0



def test_index_out_of_range_raises_indexerror():
    t = _cTensor([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(IndexError):
        t[2, 0]

    with pytest.raises(IndexError):
        t[0, 2]


def test_wrong_ndim_key_raises_indexerror():
    t = _cTensor([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(IndexError):
        t[0]


def test_empty_sequence_raises_valueerror():
    with pytest.raises(ValueError):
        _cTensor([])

@pytest.mark.xfail(reason="0-dim scalar tensor not implemented yet")
def test_non_sequence_data_raises_typeerror():
    with pytest.raises(TypeError):
        _cTensor(123)

    with pytest.raises(TypeError):
        _cTensor({"a": 1})
