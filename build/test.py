import sys;

sys.path.insert(0, "build/lib.linux-x86_64-cpython-313")

from flowmatrix._cBasic import _cTensor

t = _cTensor([[1.0,2.0],[3.0,4.0]])
print(t[0,0])
t[0,0]=99.0
print(t[0,0])

