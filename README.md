# FlowMatrix
FlowMatrix Deep Learning Framework

This project is implemented in C at its core and exposes APIs for Python. Current development focuses on its feasibility on CPUs.

To learn more about this project, see:
- [Chinese Documentation Index](docs/zh/index.md)

## Usage
- This project currently has no third-party dependencies.

To use `FlowMatrix`, follow these steps:
1. Clone the source code from GitHub
```bash
git clone https://github.com/Ricardo-shuo-liu/FlowMatrix.git
```
2. Build the source locally
```bash
pip install .
```
This step installs the C extension in the appropriate location. You may start using it simply by importing `flowmatrix` in your code.

## MORE
If you want to compile only the C components, use `CMakeLists.txt`:

1. Clone the source code from GitHub
```bash
git clone https://github.com/Ricardo-shuo-liu/FlowMatrix.git
```
2. Build locally
```bash
mkdir build && cd build
cmake ..
make
```

1. `cmake ..`: Reads the root CMake configuration. When it encounters `add_subdirectory(tests)`, it processes the scripts under `tests`, automatically fetches and configures gtest, and generates the Makefile.
2. `make`: Compiles in the following order:
   - Your C source code → `libflowmatrix_lib.a`
   - gtest source → `libgtest.a`, `libgtest_main.a`
   - Test `.cc` files, linked against the above libraries to produce `core_test`
3. Run `./tests/core_test`. GTest automatically discovers all `TEST()` cases, executes them, and prints the results.

### Notes!
- This workflow pulls in `gtest`. If you do not want it, comment out `add_subdirectory(tests)` in `CMakeLists.txt`.
- Python tests in this project rely on the pytest framework, which will **not** be installed automatically. Install it manually with `pip install pytest` if needed.

## License
This project is licensed under Apache 2.0. Refer to the file below for details:
- [Apache 2.0 License](LICENSE): Full text of the Apache 2.0 license
