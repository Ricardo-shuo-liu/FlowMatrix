### Tensor

如果你要查看源代码请访问以下文件

- [tensor.h](../../../Include/flowmatrix/core/tensor.h)
- [tensor.c](../../../src/core/tensor.c)



---

Tensor 定义为 struct 结构体其中暴露了以下数据：

- data：类型为 void * 这个是为了统一数据类型 对于Tensor而言 只需要知道这个是存储数据不需要考虑是什么类型

- shape 类型为 int * 定义tensor的shape

- dtype 类型为 Dtype(详细请访问[dtype说明](dtype.md)) 定义了tensor中存储的数据类型

- strides 类型为 int * 定义了按行储存数据的时候 该维度加一在实际内存空间中应该移动多少位

- offset 类型为 long 定义了本Tensor(View) 取值需要考虑的便宜

- refcount 类型为 int* 定义了 data 的引用计数 对于Tensor 和 View 共享

- is_view 类型为 int 定义了是否为View

- ndim 类型为 int 记录了tensor的总维度

- nums 类型为 int 记录了tensor存储的数据总数

- autograd_meat 类型为 void * 对于tensor 不需要知道 计算图的相关内容 只需要知道这个指向计算图数据即可 通过外部函数进行创建

---


 
定义函数

```
Tensor *_new_tensor(int *shape,Dtype dtype, int ndim,int is_view);
```

本函数用于分配内存不进行数据存储，只会开辟相关的内存空间

```
float _getitem(Tensor *,const int *);
```
本函数定义如何获取指定位置的数据

```
Tensor* _getView(Tensor *t, const DimIndex *indices, int n_indices);
```
本函数定义了获得一个 View(Tensor) 对象

- 对于Tensor 访问多个dim上的数据和一个dim上多个数据 实际上得到的是一个 View(Tensor) 对象

- 本函数实现基于以下数据结构

```
typedef enum {
    IDX_INT,
    IDX_SLICE
} IndexKind;

typedef struct {
    IndexKind kind;
    int ival;
    int start;
    int stop;
    int step;
} DimIndex;
```

- 其中 IndexKind 是 enum 类型数据 核心是定义对于 Tensor 的dim的访问是否需要截断得到 View(Tensor)

- DimIndex 定义了对于Tensor的每个维度的访问规则(如果kind为IDXINT 那么仅仅有 ival 有意义)

 

```
void _setitem(Tensor *,const int *,float);
```
本函数定义如何设置指定位置的数据

```
void _destory_tensor(Tensor *t);
```
本函数实现对于tensor的释放


```
Dtype _promote_dtype(const Tensor **, int );
```

本函数定义了 传入多个 Tensor 对象 如果计算最后的结果应该是什么

- :::(在FlowMatrix中所以的运算基于二元的结合所以可以推出结果类型)
---

Tensor 作为 FlowMatrix 的核心数据结构，是一切操作数的载体

Tensor 为 python 层的API 提供了底层实际的对象数据

