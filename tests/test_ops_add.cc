#include <gtest/gtest.h>
extern "C" {
#include "flowmatrix/core/tensor.h"
#include "flowmatrix/autograd/_ops.h"
}

TEST(AddOpTest, ForwardSameShape) {
    int shape[] = {2, 2};
    Tensor* a = _new_tensor(shape, FLOAT32, 2,0);
    Tensor* b = _new_tensor(shape, FLOAT32, 2,0);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);

    for (int i0 = 0; i0 < 2; i0++) {
        for (int i1 = 0; i1 < 2; i1++) {
            int coord[] = {i0, i1};
            _setitem(a, coord, 1.0f);
            _setitem(b, coord, 2.0f);
        }
    }

    Tensor* out = _add(a, b);
    ASSERT_NE(out, nullptr);

    for (int i0 = 0; i0 < 2; i0++) {
        for (int i1 = 0; i1 < 2; i1++) {
            int coord[] = {i0, i1};
            EXPECT_FLOAT_EQ(_getitem(out, coord), 3.0f);
        }
    }

    _destory_tensor(a);
    _destory_tensor(b);
    _destory_tensor(out);
}

TEST(AddOpTest, ShapeMismatchReturnsNull) {
    int s1[] = {2};
    int s2[] = {3};
    Tensor* a = _new_tensor(s1, FLOAT32, 1,0);
    Tensor* b = _new_tensor(s2, FLOAT32, 1,0);
    Tensor* out = _add(a, b);
    EXPECT_EQ(out, nullptr);
    _destory_tensor(a);
    _destory_tensor(b);
}
