# FlowMatrix

FlowMatrix 深度学习框架

本项目，底层使用C语言编写，上游暴露给python调用，目前开发围绕着在CPU上的可行性

如果希望了解本项目查看

- [中文文档目录](docs/zh/index.md)



## USE

- 本项目目前不使用任何第三方库支持

如果你想要使用 `FlowMatrix` 请遵循以下操作

1. 从Github 获取原文件
```
git clone https://github.com/Ricardo-shuo-liu/FlowMatrix.git
```
2. 本地编译相关代码

```
pip install .
```

- 在以上操作会把 C extern 储存到相关位置 您只需要在您的代码中 `import flowmatrix` 就可以开始使用！

## MORE

- 如果您想要单独编译 C 部分内容 您可以使用`CMakeLists.txt` 实现

1. 从Github 获取原文件
```
git clone https://github.com/Ricardo-shuo-liu/FlowMatrix.git
```
2. 本地编译相关代码

```
mkdir build && cd build
cmake ..
make
```

1. `cmake ..`：读取根目录 CMake，看到 `add_subdirectory(tests)`，继续读 tests 下的脚本；自动下载、配置 gtest；生成 Makefile。

2. `make`：按顺序编译：
   - 先编译你的 C 代码 → `libflowmatrix_lib.a`
   - 再编译 gtest 源码 → `libgtest.a`、`libgtest_main.a`
   - 编译测试 `.cc`，链接上面三个库，产出 `core_test`

3. 运行 `./tests/core_test`，gtest 自动收集所有 `TEST()` 用例，执行并输出结果。

### NOTE!
- 在这里会引入 `gtest` 如果您不希望引入可以将 `CMake.txt` 中的 `add_subdirectory(tests)` 注释掉

- 本项目的 `python` 的测试部分基于pytest框架但是不会自动下载！如果您需要请通过`pip install pytest` 下载


## LICENSE

本项目遵循 `Apache 2.0` 开源协议具体内容请查看相关文件内存
- [Apache 2.0 License](LICENSE):Apache 2.0 协议相关内容发