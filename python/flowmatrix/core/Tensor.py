#    Copyright [2026] [shuo liu]

#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at

#        http://www.apache.org/licenses/LICENSE-2.0

#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.



# python/flowmatrix/core/Tensor.py
from flowmatrix._cBasic import _cTensor
from typing import List,Tuple
_VALID_DTYPES = ("float32", "float64", "int32", "int64")


class Tensor(_cTensor):
    def __init__(self,
                 data:List | Tuple,
                 dtype:str="float32"):
        if not isinstance(data, (list, tuple)):
            raise TypeError(
                f"data must be a nested list/tuple, got {type(data).__name__}"
            )
        if dtype not in _VALID_DTYPES:
            raise ValueError(
                f"unsupported dtype={dtype!r}, expected one of {list(_VALID_DTYPES)}"
            )
        super().__init__(data, dtype)

    

    