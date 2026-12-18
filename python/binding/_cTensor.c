/**
 *  Copyright [2026] [shuo liu]
 *Licensed under the Apache License, Version 2.0 (the "License");
 *you may not use this file except in compliance with the License.
 *You may obtain a copy of the License at
 *[http://www.apache.org/licenses/LICENSE-2.0](http://www.apache.org/licenses/LICENSE-2.0)
 *Unless required by applicable law or agreed to in writing, software
 *distributed under the License is distributed on an "AS IS" BASIS,
 *WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *See the License for the specific language governing permissions and
 *limitations under the License.
 */



/**
 * 
 * The `_cTensor` base class defined in this file is used for binding 
 * to the Python layer.
 * 
 */


#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "flowmatrix/autograd/function.h"
#include "flowmatrix/core/dtype_ops.h"
#include "flowmatrix/autograd/_apply.h"
typedef struct {
    PyObject_HEAD
    Tensor *t;
} _cTensor;
// __new__

typedef struct {
    int  *data;
    int   len;
    int   cap;
} ShapeBuf;

static int _shapebuf_push(ShapeBuf *b, int v)
{
    if (b->len >= b->cap)
    {
        int new_cap = (b->cap == 0) ? 4 : b->cap * 2;
        int *p = (int *)realloc(b->data, (size_t)new_cap * sizeof(int));
        if (p == NULL) return -1;
        b->data = p;
        b->cap  = new_cap;
    }
    b->data[b->len++] = v;
    return 0;
}

static int _compute_sizes(PyObject *data, int **out_shape)
{
    ShapeBuf buf = {NULL, 0, 0};
    PyObject *cur = data;
    
    while (PySequence_Check(cur)) {
        Py_ssize_t length = PySequence_Length(cur);
        if (length < 0)
        { 
            free(buf.data); 
            return -1; 
        }

        if (_shapebuf_push(&buf, (int)length) < 0)
        {
            PyErr_SetString(PyExc_MemoryError, "shape alloc failed");
            free(buf.data);
            return -1;
        }

        if (length == 0)
        {
            PyErr_SetString(PyExc_ValueError,
                            "empty tensor is not supported yet");
            if (buf.len > 0) Py_DECREF(cur);
            free(buf.data);
            return -1;
        }


        PyObject *child = PySequence_GetItem(cur, 0);
        if (child == NULL)
        { 
            free(buf.data); 
            return -1; 
        }

        if (buf.len > 1) Py_DECREF(cur);
        
        cur = child;
    }

    if (PyNumber_Check(cur) == 0) {
        PyErr_SetString(PyExc_TypeError,
                        "data must be a nested list/tuple of numbers");
        if (buf.len > 0) Py_DECREF(cur);
        free(buf.data);
        return -1;
    }

    if (buf.len > 0) Py_DECREF(cur);

    *out_shape = buf.data;
    return buf.len;
}


static PyObject* _new_cTensor(PyTypeObject *type,PyObject *args,
                            PyObject*kwds)
{
    _cTensor *self = (_cTensor*)type->tp_alloc(type, 0);
    if(self == NULL) return NULL;
    PyObject *data;
    const char *dtype = "float32";
    int requires_grad = 0;
    static const char *kwlist[] = {"data", "dtype","requires_grad", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|si",
                                     (char **)kwlist,
                                     &data, &dtype, &requires_grad))
    {
        Py_DECREF(self);
        return NULL;
    }
    int *shape = NULL;
    Dtype _dtype = _format_Dtype(dtype);
    
    int ndim = _compute_sizes(data, &shape);
    if (ndim < 0)
    {
        Py_DECREF(self);
        return NULL;
    }
    self->t = _new_tensor(shape, _dtype, ndim,0);
    if (self->t == NULL) 
    {
        PyErr_SetString(PyExc_MemoryError, "failed to allocate tensor");
        Py_DECREF(self);
        free(shape);
        return NULL;
    }
    free(shape);
    if (requires_grad)
    {
        AccumulateGrad *leaf = _create_accumulate(_accum_apply,self->t);
        if (leaf == NULL) 
        {
            PyErr_SetString(PyExc_MemoryError, "accumulate node alloc failed");
            Py_DECREF(self);
            return NULL;
        }
        _new_AutogradMeta(self->t,(BaseNode *)leaf, 0, 1);
    }
    return (PyObject *)self;
}

// __init__

static int recursive_store(Tensor *t, PyObject *data,
                           int dim, long flat)
{
    
    if (dim == t->ndim)
    {
        double v = PyFloat_AsDouble(data);
        if (v == -1.0 && PyErr_Occurred()) return -1;
        dtype_ops[t->dtype].set(t, (int)flat, (float)v);
        return 0;
    }

    if (!PySequence_Check(data)) {
        PyErr_Format(PyExc_ValueError,
                     "expected a sequence at dim %d", dim);
        return -1;
    }

    Py_ssize_t n = PySequence_Length(data);
    if (n < 0) return -1;

    if (n!= t->shape[dim]) {
        PyErr_Format(PyExc_ValueError,
                     "dim %d: expected length %d, got %zd",
                     dim, t->shape[dim], n);
        return -1;
    }
    long stride = t->strides[dim];

    for (Py_ssize_t i = 0; i < n; i++) 
    {
        PyObject *item = PySequence_GetItem(data, i);
        if (item == NULL) return -1;

        int rc = recursive_store(t, item, dim + 1, flat + i * stride);
        Py_DECREF(item);
        if (rc < 0) return -1;
    }
    return 0;
}

static int _init_cTensor(PyObject *self, PyObject *args, PyObject *kwds)
{
    _cTensor *cself = (_cTensor *)self;

    PyObject *data;
    const char *dtype = "float32";
    int requires_grad = 0;
    static const char *kwlist[] = {"data", "dtype", "requires_grad", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|si",
                                     (char **)kwlist,
                                     &data, &dtype, &requires_grad))
    {
        return -1;
    }

    if (recursive_store(cself->t, data, 0, 0) < 0) {
        return -1;
    }
    cself->t->offset = 0;
    return 0;
}


// __destory__
static void _dealloc_cTensor(_cTensor *self)
{
    if (self->t != NULL)
    {
        if (self->t->autograd_meta != NULL) 
        {
            _destroy_AutogradMeta(self->t->autograd_meta);
            self->t->autograd_meta = NULL;
        }
        _destory_tensor(self->t);
        self->t = NULL;
    }
    Py_TYPE(self)->tp_free((PyObject *)self);
}

// __getitem__

static PyObject *_getitem_cTensor(PyObject *self, PyObject *key)
{
    _cTensor *cself = (_cTensor *)self;
    Tensor *t = cself->t;
    int ndim = t->ndim;

    int *coord = (int *)malloc(sizeof(int) * (size_t)ndim);
    if (coord == NULL) {
        return PyErr_NoMemory();
    }

    if (PyLong_Check(key)) {
        if (ndim != 1) {
            PyErr_Format(PyExc_IndexError,
                         "tensor has %d dims, need a tuple index", ndim);
            free(coord);
            return NULL;
        }
        coord[0] = (int)PyLong_AsLong(key);
        if (PyErr_Occurred()) {
            free(coord);
            return NULL;
        }
    }
    else if (PyTuple_Check(key))
    {
        Py_ssize_t n = PyTuple_Size(key);
        if (n != ndim)
        {
            PyErr_Format(PyExc_IndexError,
                         "getitem expects %d indices, got %zd", ndim, n);
            free(coord);
            return NULL;
        }
        for (Py_ssize_t i = 0; i < n; i++) 
        {
            PyObject *item = PyTuple_GetItem(key, i);
            if (!PyLong_Check(item))
            {
                PyErr_SetString(PyExc_IndexError, "index must be int");
                free(coord);
                return NULL;
            }
            coord[i] = (int)PyLong_AsLong(item);
            if (PyErr_Occurred())
            {
                free(coord);
                return NULL;
            }
        }
    }
    else {
        PyErr_SetString(PyExc_IndexError, "index must be int or tuple of ints");
        free(coord);
        return NULL;
    }

    for (int i = 0; i < ndim; i++)
    {
        if (coord[i] < 0 || coord[i] >= t->shape[i]) 
        {
            PyErr_Format(PyExc_IndexError,
                         "index %d out of range for dim %d (size %d)",
                         coord[i], i, t->shape[i]);
            free(coord);
            return NULL;
        }
    }

    float v = _getitem(t, coord);
    free(coord);
    return PyFloat_FromDouble((double)v);
}

// __setitem__
static int _setitem_cTensor(PyObject *self, PyObject *key, PyObject *value)
{
    _cTensor *cself = (_cTensor *)self;
    Tensor *t = cself->t;
    int ndim = t->ndim;

    if (value == NULL) 
    {
        PyErr_SetString(PyExc_TypeError, "deleting tensor element is not supported");
        return -1;
    }

    int *coord = (int *)malloc(sizeof(int) * (size_t)ndim);
    if (coord == NULL) 
    {
        PyErr_NoMemory();
        return -1;
    }

    if (PyLong_Check(key)) 
    {
        if (ndim != 1) 
        {
            PyErr_Format(PyExc_IndexError,
                         "tensor has %d dims, need a tuple index", ndim);
            free(coord);
            return -1;
        }
        coord[0] = (int)PyLong_AsLong(key);
        if (PyErr_Occurred()) 
        {
            free(coord);
            return -1;
        }
    }
    else if (PyTuple_Check(key)) 
    {
        Py_ssize_t n = PyTuple_Size(key);
        if (n != ndim) 
        {
            PyErr_Format(PyExc_IndexError,
                         "setitem expects %d indices, got %zd", ndim, n);
            free(coord);
            return -1;
        }
        for (Py_ssize_t i = 0; i < n; i++) 
        {
            PyObject *item = PyTuple_GetItem(key, i);
            if (!PyLong_Check(item)) 
            {
                PyErr_SetString(PyExc_IndexError, "index must be int");
                free(coord);
                return -1;
            }
            coord[i] = (int)PyLong_AsLong(item);
            if (PyErr_Occurred()) 
            {
                free(coord);
                return -1;
            }
        }
    }
    else {
        PyErr_SetString(PyExc_IndexError, "index must be int or tuple of ints");
        free(coord);
        return -1;
    }

  
    for (int i = 0; i < ndim; i++) 
    {
        if (coord[i] < 0 || coord[i] >= t->shape[i]) 
        {
            PyErr_Format(PyExc_IndexError,
                         "index %d out of range for dim %d (size %d)",
                         coord[i], i, t->shape[i]);
            free(coord);
            return -1;
        }
    }


    double v = PyFloat_AsDouble(value);
    if (v == -1.0 && PyErr_Occurred()) 
    {
        free(coord);
        return -1;
    }

    _setitem(t, coord, (float)v);
    free(coord);
    return 0;
}

// Mapping
static PyMappingMethods _cTensor_Mapping = 
{
    .mp_subscript     = _getitem_cTensor,
    .mp_ass_subscript = _setitem_cTensor,
};

// Type

static PyTypeObject _cTensorType = 
{
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name       = "flowmatrix._cBasic._cTensor",
    .tp_basicsize  = sizeof(_cTensor),
    .tp_flags      = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc        = "_cTensor",
    .tp_new        = _new_cTensor,
    .tp_init       = _init_cTensor,
    .tp_dealloc    = (destructor)_dealloc_cTensor,
    .tp_as_mapping = &_cTensor_Mapping,
};

// Module
static PyModuleDef _cBasic = {
    PyModuleDef_HEAD_INIT,
    .m_name    = "_cBasic",
    .m_doc     = "flowmatrix C extension",
    .m_size    = -1,
};


PyMODINIT_FUNC PyInit__cBasic(void)
{
    PyObject *m;

    if (PyType_Ready(&_cTensorType) < 0)
        return NULL;

    m = PyModule_Create(&_cBasic);
    if (m == NULL)
        return NULL;

    Py_INCREF(&_cTensorType);
    if (PyModule_AddObject(m, "_cTensor", (PyObject *)&_cTensorType) < 0)
    {
        Py_DECREF(&_cTensorType);
        Py_DECREF(m);
        return NULL;
    }

    return m;
}
