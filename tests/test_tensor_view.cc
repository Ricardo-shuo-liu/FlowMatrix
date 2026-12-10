/*
 * test_tensor_view.cpp
 *
 * GoogleTest suite for FlowMatrix core tensor + _getView.
 *
 * Build (demo):
 *   cmake -S . -B build && cmake --build build -j
 *   ./build/tests/test_tensor_view
 *
 * In the real project, add this file to your existing gtest target and
 * link against the flowmatrix core library; only the #include paths and
 * the target name may differ.
 */

#include <gtest/gtest.h>

extern "C" {
#include "flowmatrix/core/tensor.h"
#include "flowmatrix/core/dtype_ops.h"
}

#include <cstdint>
#include <cstring>

namespace {

/* RAII helper: always calls _destory_tensor, even on ASSERT failure. */
struct TensorGuard {
    explicit TensorGuard(Tensor *t) : t_(t) {}
    ~TensorGuard() { if (t_) _destory_tensor(t_); }
    Tensor *get() const { return t_; }
    Tensor *release() { Tensor *p = t_; t_ = nullptr; return p; }
private:
    Tensor *t_;
};

/* Fill a contiguous FLOAT32 tensor with 0..nums-1. */
Tensor *MakeFloatTensor(const int *shape, int ndim)
{
    Tensor *t = _new_tensor(const_cast<int *>(shape), FLOAT32, ndim, 0);
    if (!t) return nullptr;
    float *p = static_cast<float *>(t->data);
    for (long i = 0; i < t->nums; ++i) p[i] = static_cast<float>(i);
    return t;
}

DimIndex IntIdx(int v)
{
    DimIndex d{};
    d.kind = IDX_INT;
    d.ival = v;
    return d;
}

DimIndex SliceIdx(int start, int stop, int step)
{
    DimIndex d{};
    d.kind = IDX_SLICE;
    d.start = start;
    d.stop = stop;
    d.step = step;
    return d;
}

} // namespace

/* ------------------------------------------------------------------ */
/* 1. Basic allocation and default contiguous strides                   */
/* ------------------------------------------------------------------ */
TEST(TensorCore, NewContiguousShapeAndStrides)
{
    int shape[] = {3, 4};
    TensorGuard g(MakeFloatTensor(shape, 2));
    ASSERT_NE(g.get(), nullptr);

    Tensor *t = g.get();
    EXPECT_EQ(t->ndim, 2);
    EXPECT_EQ(t->nums, 12);
    EXPECT_EQ(t->shape[0], 3);
    EXPECT_EQ(t->shape[1], 4);
    EXPECT_EQ(t->strides[0], 4);
    EXPECT_EQ(t->strides[1], 1);
    EXPECT_EQ(t->offset, 0);
    EXPECT_EQ(t->is_view, 0);
    EXPECT_NE(t->data, nullptr);
    ASSERT_NE(t->refcount, nullptr);
    EXPECT_EQ(*t->refcount, 1);
}

TEST(TensorCore, NewRejectsBadArgs)
{
    EXPECT_EQ(_new_tensor(nullptr, FLOAT32, 2, 0), nullptr);
    int shape[] = {2, 3};
    EXPECT_EQ(_new_tensor(shape, FLOAT32, 0, 0), nullptr);
}

/* ------------------------------------------------------------------ */
/* 2. Integer index removes that dimension and moves offset            */
/* ------------------------------------------------------------------ */
TEST(GetView, IntegerIndexMovesOffsetAndDropsDim)
{
    int shape[] = {3, 4};
    TensorGuard a(MakeFloatTensor(shape, 2));
    ASSERT_NE(a.get(), nullptr);

    // a[1, :]  -> shape=[4], stride=[1], offset = 1*4 = 4
    DimIndex idx[2] = { IntIdx(1), SliceIdx(0, 4, 1) };
    TensorGuard b(_getView(a.get(), idx, 2));
    ASSERT_NE(b.get(), nullptr);

    Tensor *v = b.get();
    EXPECT_EQ(v->ndim, 1);
    EXPECT_EQ(v->shape[0], 4);
    EXPECT_EQ(v->strides[0], 1);
    EXPECT_EQ(v->offset, 4);
    EXPECT_EQ(v->data, a.get()->data);
    EXPECT_EQ(v->refcount, a.get()->refcount);
    EXPECT_EQ(*a.get()->refcount, 2);

    int c0[] = {0}, c3[] = {3};
    EXPECT_FLOAT_EQ(_getitem(v, c0), 4.0f); // a[1,0]
    EXPECT_FLOAT_EQ(_getitem(v, c3), 7.0f); // a[1,3]
}

/* ------------------------------------------------------------------ */
/* 3. Positive step slice: a[0, 0:4:2] -> [0,2], stride=2, offset=0    */
/* ------------------------------------------------------------------ */
TEST(GetView, PositiveStepSlice)
{
    int shape[] = {3, 4};
    TensorGuard a(MakeFloatTensor(shape, 2));
    ASSERT_NE(a.get(), nullptr);

    DimIndex idx[2] = { IntIdx(0), SliceIdx(0, 4, 2) };
    TensorGuard b(_getView(a.get(), idx, 2));
    ASSERT_NE(b.get(), nullptr);

    Tensor *v = b.get();
    EXPECT_EQ(v->ndim, 1);
    EXPECT_EQ(v->shape[0], 2);
    EXPECT_EQ(v->strides[0], 2);
    EXPECT_EQ(v->offset, 0);

    int c0[] = {0}, c1[] = {1};
    EXPECT_FLOAT_EQ(_getitem(v, c0), 0.0f);
    EXPECT_FLOAT_EQ(_getitem(v, c1), 2.0f);
}

/* ------------------------------------------------------------------ */
/* 4. Negative step slice: a[0, 3::-1] -> [3,2,1,0], stride=-1, off=3 */
/* ------------------------------------------------------------------ */
TEST(GetView, NegativeStepSlice)
{
    int shape[] = {3, 4};
    TensorGuard a(MakeFloatTensor(shape, 2));
    ASSERT_NE(a.get(), nullptr);

    // stop = -1 means "down to and including index 0"
    DimIndex idx[2] = { IntIdx(0), SliceIdx(3, -1, -1) };
    TensorGuard b(_getView(a.get(), idx, 2));
    ASSERT_NE(b.get(), nullptr);

    Tensor *v = b.get();
    EXPECT_EQ(v->ndim, 1);
    EXPECT_EQ(v->shape[0], 4);
    EXPECT_EQ(v->strides[0], -1);
    EXPECT_EQ(v->offset, 3);

    int c0[] = {0}, c1[] = {1}, c2[] = {2}, c3[] = {3};
    EXPECT_FLOAT_EQ(_getitem(v, c0), 3.0f);
    EXPECT_FLOAT_EQ(_getitem(v, c1), 2.0f);
    EXPECT_FLOAT_EQ(_getitem(v, c2), 1.0f);
    EXPECT_FLOAT_EQ(_getitem(v, c3), 0.0f);
}

/* ------------------------------------------------------------------ */
/* 5. Multi-dimensional slice keeps both dims                          */
/* ------------------------------------------------------------------ */
TEST(GetView, MultiDimensionalSlice)
{
    int shape[] = {3, 4};
    TensorGuard a(MakeFloatTensor(shape, 2));
    ASSERT_NE(a.get(), nullptr);

    // a[0:2, 1:3] -> shape=[2,2], strides=[4,1], offset = 0*4 + 1*1 = 1
    DimIndex idx[2] = { SliceIdx(0, 2, 1), SliceIdx(1, 3, 1) };
    TensorGuard b(_getView(a.get(), idx, 2));
    ASSERT_NE(b.get(), nullptr);

    Tensor *v = b.get();
    EXPECT_EQ(v->ndim, 2);
    EXPECT_EQ(v->shape[0], 2);
    EXPECT_EQ(v->shape[1], 2);
    EXPECT_EQ(v->strides[0], 4);
    EXPECT_EQ(v->strides[1], 1);
    EXPECT_EQ(v->offset, 1);

    int p00[] = {0, 0}; // a[0,1] = 1
    int p01[] = {0, 1}; // a[0,2] = 2
    int p10[] = {1, 0}; // a[1,1] = 5
    int p11[] = {1, 1}; // a[1,2] = 6
    EXPECT_FLOAT_EQ(_getitem(v, p00), 1.0f);
    EXPECT_FLOAT_EQ(_getitem(v, p01), 2.0f);
    EXPECT_FLOAT_EQ(_getitem(v, p10), 5.0f);
    EXPECT_FLOAT_EQ(_getitem(v, p11), 6.0f);
}

/* ------------------------------------------------------------------ */
/* 6. View shares storage: writing through view writes back to base    */
/* ------------------------------------------------------------------ */
TEST(GetView, ViewWriteBackToSharedData)
{
    int shape[] = {3, 4};
    TensorGuard a(MakeFloatTensor(shape, 2));
    ASSERT_NE(a.get(), nullptr);

    DimIndex idx[2] = { IntIdx(1), SliceIdx(0, 4, 1) };
    TensorGuard b(_getView(a.get(), idx, 2));
    ASSERT_NE(b.get(), nullptr);

    int c0[] = {0};
    _setitem(b.get(), c0, 99.0f);

    int orig[] = {1, 0};
    EXPECT_FLOAT_EQ(_getitem(a.get(), orig), 99.0f);
}

/* ------------------------------------------------------------------ */
/* 7. Base destroyed first: view still valid, data kept by refcount   */
/* ------------------------------------------------------------------ */
TEST(GetView, BaseDestroyedFirstViewSurvives)
{
    int shape[] = {3, 4};
    Tensor *a = MakeFloatTensor(shape, 2);
    ASSERT_NE(a, nullptr);

    DimIndex idx[2] = { IntIdx(1), SliceIdx(0, 4, 1) };
    Tensor *b = _getView(a, idx, 2);
    ASSERT_NE(b, nullptr);

    ASSERT_EQ(*a->refcount, 2);

    // Destroy base first. refcount 2 -> 1, data must NOT be freed.
    _destory_tensor(a);
    a = nullptr;

    EXPECT_EQ(*b->refcount, 1);
    EXPECT_NE(b->data, nullptr);

    int c0[] = {0}, c3[] = {3};
    EXPECT_FLOAT_EQ(_getitem(b, c0), 4.0f);
    EXPECT_FLOAT_EQ(_getitem(b, c3), 7.0f);

    // Last holder destroys the view -> data + refcount block released.
    _destory_tensor(b);
    b = nullptr;
}

/* ------------------------------------------------------------------ */
/* 8. Chained views: a[1,:][0:2] shares the same refcount block       */
/* ------------------------------------------------------------------ */
TEST(GetView, ChainedViewsShareRefcount)
{
    int shape[] = {3, 4};
    TensorGuard a(MakeFloatTensor(shape, 2));
    ASSERT_NE(a.get(), nullptr);

    DimIndex first[2] = { IntIdx(1), SliceIdx(0, 4, 1) };
    TensorGuard b(_getView(a.get(), first, 2));
    ASSERT_NE(b.get(), nullptr);
    EXPECT_EQ(*a.get()->refcount, 2);

    // b[0:2]
    DimIndex second[1] = { SliceIdx(0, 2, 1) };
    TensorGuard c(_getView(b.get(), second, 1));
    ASSERT_NE(c.get(), nullptr);

    EXPECT_EQ(c.get()->refcount, a.get()->refcount);
    EXPECT_EQ(*a.get()->refcount, 3);
    EXPECT_EQ(c.get()->offset, b.get()->offset); // start=0
    EXPECT_EQ(c.get()->strides[0], 1);

    int c0[] = {0}, c1[] = {1};
    EXPECT_FLOAT_EQ(_getitem(c.get(), c0), 4.0f);
    EXPECT_FLOAT_EQ(_getitem(c.get(), c1), 5.0f);
}

/* ------------------------------------------------------------------ */
/* 9. Error paths                                                      */
/* ------------------------------------------------------------------ */
TEST(GetView, RejectsOutOfRangeIntIndex)
{
    int shape[] = {3, 4};
    TensorGuard a(MakeFloatTensor(shape, 2));
    ASSERT_NE(a.get(), nullptr);

    DimIndex idx[2] = { IntIdx(5), SliceIdx(0, 4, 1) }; // 5 >= 3
    EXPECT_EQ(_getView(a.get(), idx, 2), nullptr);
}

TEST(GetView, RejectsStepZero)
{
    int shape[] = {3, 4};
    TensorGuard a(MakeFloatTensor(shape, 2));
    ASSERT_NE(a.get(), nullptr);

    DimIndex idx[2] = { IntIdx(0), SliceIdx(0, 4, 0) };
    EXPECT_EQ(_getView(a.get(), idx, 2), nullptr);
}

TEST(GetView, RejectsEmptySlice)
{
    int shape[] = {3, 4};
    TensorGuard a(MakeFloatTensor(shape, 2));
    ASSERT_NE(a.get(), nullptr);

    // a[0, 2:2] -> length 0, currently rejected
    DimIndex idx[2] = { IntIdx(0), SliceIdx(2, 2, 1) };
    EXPECT_EQ(_getView(a.get(), idx, 2), nullptr);
}

TEST(GetView, RejectsWrongNDim)
{
    int shape[] = {3, 4};
    TensorGuard a(MakeFloatTensor(shape, 2));
    ASSERT_NE(a.get(), nullptr);

    DimIndex idx[1] = { IntIdx(0) }; // only 1 index for a 2-D tensor
    EXPECT_EQ(_getView(a.get(), idx, 1), nullptr);
}

TEST(GetView, RejectsNullArgs)
{
    int shape[] = {3, 4};
    TensorGuard a(MakeFloatTensor(shape, 2));
    ASSERT_NE(a.get(), nullptr);

    EXPECT_EQ(_getView(nullptr, nullptr, 0), nullptr);
    EXPECT_EQ(_getView(a.get(), nullptr, 2), nullptr);

    DimIndex idx[2] = { IntIdx(0), SliceIdx(0, 4, 1) };
    EXPECT_EQ(_getView(a.get(), idx, 0), nullptr);
}

/* ------------------------------------------------------------------ */
/* 10. All-integer index is rejected as a view (scalar path)          */
/* ------------------------------------------------------------------ */
TEST(GetView, AllIntegerIndexReturnsNullView)
{
    int shape[] = {3, 4};
    TensorGuard a(MakeFloatTensor(shape, 2));
    ASSERT_NE(a.get(), nullptr);

    // a[1,2] is a scalar; _getView currently returns NULL (new_ndim == 0).
    DimIndex idx[2] = { IntIdx(1), IntIdx(2) };
    EXPECT_EQ(_getView(a.get(), idx, 2), nullptr);

    // The scalar value itself is still reachable via _getitem.
    int coord[] = {1, 2};
    EXPECT_FLOAT_EQ(_getitem(a.get(), coord), 6.0f);
}

/* ------------------------------------------------------------------ */
/* 11. _getitem / _setitem bounds checking                             */
/* ------------------------------------------------------------------ */
TEST(GetItemSetItem, OutOfBoundsReturnsSafeDefault)
{
    int shape[] = {3, 4};
    TensorGuard a(MakeFloatTensor(shape, 2));
    ASSERT_NE(a.get(), nullptr);

    int bad[] = {3, 0}; // row 3 out of range
    EXPECT_FLOAT_EQ(_getitem(a.get(), bad), 0.0f);

    _setitem(a.get(), bad, 123.0f); // must be ignored, no crash
    int ok[] = {2, 3};
    EXPECT_FLOAT_EQ(_getitem(a.get(), ok), 11.0f);
}

/* ------------------------------------------------------------------ */
/* 12. _promote_dtype basic ordering                                   */
/* ------------------------------------------------------------------ */
TEST(PromoteDtype, PromotesToWiderType)
{
    int s1[] = {2}, s2[] = {2};
    TensorGuard t1(_new_tensor(s1, FLOAT32, 1, 0));
    TensorGuard t2(_new_tensor(s2, INT32, 1, 0));
    ASSERT_NE(t1.get(), nullptr);
    ASSERT_NE(t2.get(), nullptr);

    const Tensor *ts[2] = { t1.get(), t2.get() };
    EXPECT_EQ(_promote_dtype(ts, 2), FLOAT32);
}
