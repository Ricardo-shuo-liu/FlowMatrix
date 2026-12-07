### dtype_ops

如果你要查看源代码请访问以下文件

- [dtype_ops.h](../../../Include/flowmatrix/core/dtype_ops.h)
- [dtype_ops.c](../../../src/core/dtype_ops.c)

---

在 dtype_ops 中定义了  DtypeOps 结果体：
```
typedef struct
{
    float (*get)(const Tensor *, int);
    void  (*set)(Tensor *, int, float);
    int size;
} DtypeOps;
```

使用 DtypeOps 核心是产生了一个不同的 类型的操作数据的方式

通过：
```
const DtypeOps dtype_ops[] = {
    [FLOAT32] = { f32_get, f32_set, 4 },
    [FLOAT64] = { f64_get, f64_set, 8 },
    [INT32]   = { i32_get, i32_set, 4 },
    [INT64]   = { i64_get, i64_set, 8 },
};
```
实现直接的映射调用

相关实际的函数定义在：
- [dtype_ops.c](../../../src/core/dtype_ops.c)

以 FLOAT32 为例子：

```
static float f32_get(const Tensor *t, int i) {
    return ((float *)t->data)[i];
}

static void f32_set(Tensor *t, int i, float v) {
    ((float *)t->data)[i] = v;
}
```

- get方法获取指定位置的数据并且转化为float

- set接受一个float 数据然后 按照要求的 Dtype 存储到内存

