### Tensor

如果你要查看源代码请访问以下文件

- [tensor.h](../../../Include/flowmatrix/core/tensor.h)
- [tensor.c](../../../src/core/tensor.c)

---

Tensor 定义为 struct 结构体其中暴露了以下数据：

- data：类型为 void * 这个是为了统一数据类型 对于Tensor而言 只需要知道这个是存储数据不需要考虑是什么类型

- shape 类型为 int * 定义tensor的shape

- dtype 类型为 Dtype(详细请访问[dtype说明](dtype.md)) 定义了tensor中存储的数据类型

- ndim 类型为 int 记录了tensor的总维度

- nums 类型为 int 记录了tensor存储的数据总数

- autograd_meat 类型为 void * 对于tensor 不需要知道 计算图的相关内容 只需要知道这个指向计算图数据即可 通过外部函数进行创建

---

定义函数
```
Tensor *_init_tensor_space(int *shape, Dtype dtype, int ndim)
```

本函数用于分配内存不进行数据存储，只会开辟相关的内存空间

```
Tensor *_create_tensor(int *shape, Dtype dtype, int ndim,const void *src);
```

本函数提供创建带数据的tensor端口 调用`_init_tensor_space`开辟空间 外部的数据会直接复制到内存空间(安全措施在python层保护)

```
float _getitem(Tensor *,const int *);
```
本函数定义如何获取指定位置的数据

```
void _setitem(Tensor *,const int *,float);
```
本函数定义如何设置指定位置的数据

```
void    _destory_tensor(Tensor *t);
```
本函数实现对于tensor的释放


