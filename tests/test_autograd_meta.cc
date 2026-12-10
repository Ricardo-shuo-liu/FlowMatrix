#include <gtest/gtest.h>
extern "C" {
#include "flowmatrix/core/tensor.h"
#include "flowmatrix/autograd/autograd_meta.h"
#include "flowmatrix/autograd/function.h"
#include "flowmatrix/autograd/_apply.h"
}

TEST(AutogradMetaTest, AnyRequiresGradFalse) {
    int shape[] = {2};
    Tensor* t = _new_tensor(shape, FLOAT32, 1,0);
    const Tensor* arr[] = {t};
    EXPECT_EQ(_any_requires_grad(arr, 1), 0);
    _destory_tensor(t);
}

TEST(AutogradMetaTest, CreateAccumulateGrad) {
    int shape[] = {2};
    Tensor* t = _new_tensor(shape, FLOAT32, 1,0);
    AccumulateGrad* acc = _create_accumulate(_accum_apply, t);
    ASSERT_NE(acc, nullptr);
    EXPECT_EQ(acc->target, t);
    _destory_node(reinterpret_cast<BaseNode*>(acc));
    _destory_tensor(t);
}
