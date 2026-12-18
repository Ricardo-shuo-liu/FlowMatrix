#include <gtest/gtest.h>
extern "C" {
#include "flowmatrix/phi/infermeta.h"
#include "flowmatrix/phi/broadcast.h"
#include "flowmatrix/core/tensor.h"
}


static Tensor make_tensor(const int *shape, int ndim, Dtype dtype)
{
    Tensor t{};
    t.ndim = ndim;
    t.dtype = dtype;
    t.nums = 1;

    t.shape = (int *)malloc(sizeof(int) * ndim);
    t.strides = (int *)malloc(sizeof(int) * ndim);
    t.offset = 0;
    t.is_view = 0;
    t.refcount = nullptr;
    t.autograd_meta = nullptr;
    t.data = nullptr;

    for (int i = 0; i < ndim; i++)
    {
        t.shape[i] = shape[i];
        t.nums *= t.shape[i];
    }
    
    t.strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--)
    {
        t.strides[i] = t.strides[i + 1] * t.shape[i + 1];
    }
    return t;
}

static void free_tensor_shape_strides(Tensor &t)
{
    free(t.shape);
    free(t.strides);
}

TEST(BroadcastInferMetaTest, Basic1DAnd2D)
{
    int shapeA[] = {4};
    int shapeB[] = {2, 4};
    Tensor a = make_tensor(shapeA, 1, FLOAT32);
    Tensor b = make_tensor(shapeB, 2, FLOAT32);

    BroadcastPlan *plan = phi_infer_broadcast_plan(&a, &b);
    ASSERT_NE(plan, nullptr);

    EXPECT_EQ(plan->outNdim, 2);
    EXPECT_EQ(plan->outShape[0], 2);
    EXPECT_EQ(plan->outShape[1], 4);

    EXPECT_EQ(plan->_aMap[0], -1);
    EXPECT_EQ(plan->_aMap[1], 0);
    EXPECT_EQ(plan->_bMap[0], 0);
    EXPECT_EQ(plan->_bMap[1], 1);

    EXPECT_EQ(plan->_aBroadcast[0], 1);
    EXPECT_EQ(plan->_aBroadcast[1], 0);
    EXPECT_EQ(plan->_bBroadcast[0], 0);
    EXPECT_EQ(plan->_bBroadcast[1], 0);

    _free_broadcast_plan(plan);
    free_tensor_shape_strides(a);
    free_tensor_shape_strides(b);
}

TEST(BroadcastMapSingleTest, MapCoord)
{
    int shapeA[] = {4};
    int shapeB[] = {2, 4};
    Tensor a = make_tensor(shapeA, 1, FLOAT32);
    Tensor b = make_tensor(shapeB, 2, FLOAT32);

    BroadcastPlan *plan = phi_infer_broadcast_plan(&a, &b);
    ASSERT_NE(plan, nullptr);

    int coord1[] = {1, 0};
    int ia = _phi_broadcast_map_single(plan, &a, coord1, 1);
    int ib = _phi_broadcast_map_single(plan, &b, coord1, 0);
    EXPECT_EQ(ia, 0);
    EXPECT_EQ(ib, 4);

    int coord2[] = {0, 3};
    ia = _phi_broadcast_map_single(plan, &a, coord2, 1);
    ib = _phi_broadcast_map_single(plan, &b, coord2, 0);
    EXPECT_EQ(ia, 3);
    EXPECT_EQ(ib, 3);

    _free_broadcast_plan(plan);
    free_tensor_shape_strides(a);
    free_tensor_shape_strides(b);
}

TEST(BroadcastCanTest, CannotBroadcast)
{
    int sa[] = {2, 3};
    int sb[] = {4, 5};
    int ok = _can_broadcast(sa, 2, sb, 2);
    EXPECT_EQ(ok, 0);
}

TEST(BroadcastSameShapeTest, SameShape)
{
    int shape[] = {3, 3};
    Tensor a = make_tensor(shape, 2, FLOAT32);
    Tensor b = make_tensor(shape, 2, FLOAT32);

    BroadcastPlan *plan = phi_infer_broadcast_plan(&a, &b);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->outNdim, 2);
    EXPECT_EQ(plan->_aBroadcast[0], 0);
    EXPECT_EQ(plan->_bBroadcast[0], 0);

    _free_broadcast_plan(plan);
    free_tensor_shape_strides(a);
    free_tensor_shape_strides(b);
}
