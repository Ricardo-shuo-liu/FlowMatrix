// test_tensor_ops.cc
#include <gtest/gtest.h>
#include <cstring>

extern "C" {
#include "flowmatrix/core/tensor.h"
#include "flowmatrix/autograd/ops/_mul.h"
#include "flowmatrix/core/dtype_ops.h"
}


static Tensor* make_f32_tensor(const float* data, int len)
{
    int shape[] = {len};
    Tensor* t = _new_tensor(shape, FLOAT32, 1);
    if (!t) return nullptr;
    for (int i = 0; i < len; i++)
    {
        ((float*)t->data)[i] = data[i];
    }
    return t;
}


static void expect_f32_eq(const Tensor* t, const float* expect, int len)
{
    ASSERT_NE(t, nullptr);
    ASSERT_EQ(t->ndim, 1);
    ASSERT_EQ(t->nums, len);
    auto* p = (const float*)t->data;
    for (int i = 0; i < len; i++)
    {
        EXPECT_FLOAT_EQ(p[i], expect[i]);
    }
}



TEST(OpsTest, MulForward)
{
    float a_data[] = {2.0f, 3.0f, 4.0f};
    float b_data[] = {5.0f, 6.0f, 7.0f};
    float expect[] = {10.0f, 18.0f, 28.0f};

    Tensor* a = make_f32_tensor(a_data, 3);
    Tensor* b = make_f32_tensor(b_data, 3);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);

    Tensor* out = _mul(a, b);
    expect_f32_eq(out, expect, 3);

    _destory_tensor(a);
    _destory_tensor(b);
    _destory_tensor(out);
}
