#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "Include/flowmatrix/core/tensor.h"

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
    static const char *kwlist[] = {"data", "dtype", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|s",
                                     (char **)kwlist,
                                     &data, &dtype)) {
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
    self->t = _new_tensor(shape, _dtype, ndim);

    if (self->t == NULL) {
        PyErr_SetString(PyExc_MemoryError, "failed to allocate tensor");
        Py_DECREF(self);
        return NULL;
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

    long stride = 1;
    for (int d = dim + 1; d < t->ndim; d++) stride *= t->shape[d];

    for (Py_ssize_t i = 0; i < n; i++) {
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
    static const char *kwlist[] = {"data", "dtype", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|s",
                                     (char **)kwlist,
                                     &data, &dtype)) {
        return -1;
    }

    if (recursive_store(cself->t, data, 0, 0) < 0) {
        return -1;
    }

    return 0;
}


// __destory__
static void _dealloc_cTensor(_cTensor *self)
{
    if (self->t != NULL) {
        _destory_tensor(self->t);
        self->t = NULL;
    }

    Py_TYPE(self)->tp_free((PyObject *)self);
}

// __getitem__
