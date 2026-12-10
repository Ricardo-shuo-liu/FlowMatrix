#include <gtest/gtest.h>
extern "C" {
#include "flowmatrix/core/tensor.h"
#include "flowmatrix/core/dtype.h"
}

TEST(TensorTest, CreateFloat32) {
    int shape[] = {2, 2};
    Tensor* t = _new_tensor(shape, FLOAT32, 2,0);
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->ndim, 2);
    EXPECT_EQ(t->nums, 4);
    EXPECT_EQ(t->dtype, FLOAT32);
    _destory_tensor(t);
}

TEST(TensorTest, GetSetItem) {
    int shape[] = {3};
    Tensor* t = _new_tensor(shape, FLOAT32, 1,0);
    ASSERT_NE(t, nullptr);

    int coord0[] = {0};
    int coord2[] = {2};
    _setitem(t, coord0, 10.0f);
    _setitem(t, coord2, 99.0f);

    EXPECT_FLOAT_EQ(_getitem(t, coord0), 10.0f);
    EXPECT_FLOAT_EQ(_getitem(t, coord2), 99.0f);
    _destory_tensor(t);
}

TEST(TensorTest, PromoteDtype) {
    int shape[] = {1};
    Tensor* ti32 = _new_tensor(shape, INT32, 1,0);
    Tensor* tf32 = _new_tensor(shape, FLOAT32, 1,0);
    Tensor* tf64 = _new_tensor(shape, FLOAT64, 1,0);

    const Tensor* ts1[] = {ti32, tf32};
    EXPECT_EQ(_promote_dtype(ts1, 2), FLOAT32);

    const Tensor* ts2[] = {tf32, tf64};
    EXPECT_EQ(_promote_dtype(ts2, 2), FLOAT64);

    _destory_tensor(ti32);
    _destory_tensor(tf32);
    _destory_tensor(tf64);
}
