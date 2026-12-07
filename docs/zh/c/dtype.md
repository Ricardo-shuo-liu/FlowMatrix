### Dtype

如果你要查看源代码请访问以下文件

- [dtype.h](../../../Include/flowmatrix/core/dtype.h)
- [dtype.c](../../../src/core/dtype.c)

---

Dtype 定义为 enum 可选以下的类型：

- FLOAT32:32位浮点数

- FLOAT64：64位浮点数

- INT32：32位整数

- INT64:64位置整数


---

定义函数
```
size_t _dtype_size(Dtype t);
```

本函数通过识别 Dtype 类型数据返回其在内存中对应的字节数

```
Dtype _format_Dtype(const char *);
```
本函数定义识别传入的字符串转化为对应的 Dtype 数据 (如果任何违法数据走默认的 float32 )

---

dtype 为 Tensor 提供支持 标志了存储数据的精度

使用 dtype 操作定义在 dtype_ops 相关设计中 

请查看：

- [dtype_ops操作设计](dtype_ops.md)：

了解更多