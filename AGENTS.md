# AGENTS

本仓库是上游 Strata 的**源码快照 + 补丁镜像**，不是可以直接就地改写的分叉。改代码前先确认改的是哪一层。

## 结构与规则适用范围

- `upstream/strata-v0.2.29/` 是导入的上游源码树，**事实来源**。改这里就要改 `patches/`（见下）。
- 上游自己的规则管着这棵树：提交标题的区域前缀（`[Engine]` `[GUI]` `[TUI]` `[Benchmark]` `[Docs]` `[Other]`）、新特性必须 opt-in 且默认路径与上一版逐字节一致、**改到哪个后端就要构建哪个后端（CUDA/HIP/SYCL）**、不得提交自己没跑出来的测量或复现步骤、从代码读出的结论要标明是未经确认的静态分析。原文见 `upstream/strata-v0.2.29/AGENTS.md` 与 `.github/CONTRIBUTING.md`。
- `patches/` 管补丁本身：目录分类、全局四位递增编号、`git format-patch` 生成、**不手工拼接**、重放后 `diff -r` 必须为空。原文见 [patches/README.md](patches/README.md)。
- 源码提交与补丁提交成对出现：每个 `[Engine]`/`[Test]`/`[Docs]` 源码提交后跟一个 `[Other] patches: NNNN ...`。

## C++ / CUDA 约定

上游文档没有覆盖这棵树里的 C++ 侧。以下每条都对应本仓库真实踩过的坑，不是泛泛而谈。

**内存所有权**

- "增长并保留"的缓冲区，**容量计数器只能和它所属的那个指针成对出现**。把计数器交给调用方的临时变量，快路会在容量满足时直接返回成功而根本不写指针——调用方随后拿着空指针写入。`vit_gpu.cu` 的 `pin_alloc` 就这样让每个 GPU 视频在第二个帧组崩溃：同一视频各帧组的 patch 数相同，第二组必然走快路。
- 分配失败必须**把指针置空并保持计数器不变**，否则重试和析构各释放一次。
- 分清谁持有资源：长生命周期对象（权重、跨帧组复用的缓冲）持有的指针必须是成员，不能是每次调用的局部变量。声明了成员又在析构里释放、却从未赋值，是死代码加泄漏。

**线程与生命周期**

- 生产者/消费者队列的关闭路径必须唤醒等待者，否则 join 死锁。
- "队列暂时为空"与"生产者已结束"是两种状态，必须能区分，否则 EOF 空 chunk 会变成死循环。
- 取消路径要能打断一个静默的子进程读取。

**错误处理**

- 显式失败，绝不静默降级。本仓库的既定立场：预算不够就拒绝请求，不截断、不悄悄退化成图片。能力缺失（没有 FFmpeg、单 temporal tap 的塔）要给出明确错误。

**可测性**

- GPU 专属路径所依赖的不变式，要能在 CPU 上测。先例：`pin_buf.h` 把 pinned 缓冲的增长逻辑抽成头文件纯函数，`test_pin_buf.cpp` 用计数分配器验证它，无需 CUDA。新增的不可上机验证的逻辑照此处理。

## 验证

- **合并前跑整个 check，不是只跑你改的目录**：`python tools/check`（`--list` 列出步骤，`--only STEP` 跑单个）。它覆盖 `terminal/tests`、`terminal/serve`、`terminal/tools`、宿主类型检查与构建、配置快照、文档检查和 CPU CMake 预设。只跑改动目录曾让红色检查溜过去数周。
- C++ 测试**出树构建**，不要在源码树里留 `build/`：
  `cmake -S terminal/tools/vision/own -B /tmp/strata-vision-build && cmake --build /tmp/strata-vision-build -j 8`
  不带 `-DSTRATA_VIT_OWN_FFMPEG=ON` 也能构建计划数学的测试（CMakeLists 明说计划部分无需 FFmpeg）。
- `terminal/serve` 的 Python 测试最小依赖是 `jinja2` 与 `regex`（后者被仓库内的 `terminal/tools/strata_tokenizer.py` 导入）；`pillow`、`psutil` 按需。系统 Python 受 PEP 668 保护，用独立 venv，且**不要建在源码树内**——那会破坏重放一致性。
- 计划数学的官方对照 fixture 在 `terminal/tools/vision/own/testdata/`：`golden.json` 是官方处理器的输出，`gen_plan_fixture.py` 无参数、就地产出 `plan_fixture.txt` 供 `strata-vision-own-video-test` 读取。新增用例要同时进这两个文件。
- 没跑的部分要在 PR 里明确列出（已跑 / 未跑分开），这是上游的硬规定。

## 已知缺口

- `tools/check` 的 `cmake-cpu` 只构建 engine（`engine/CMakePresets.json` 的 `sourceDir` 是 `engine/`），不碰 `terminal/tools/vision/`；仓库里也没有构建视觉塔的 CI 工作流。视觉塔只能按上面的出树命令单独构建和跑，`cmake-cpu` 绿不代表它绿。
- `strata-vision-own-resize-vectors` 曾经编译失败，原因不是缺 `#include <filesystem>`（它一直在第 8 行）：这个目标不链接库，继承不到 `strata_vit_own` 的 `cxx_std_17`，在默认 C++14 的工具链上 `std::filesystem` 未声明。已补 `target_compile_features(... cxx_std_17)`。该测试还要 `tests/data/clean_p2/image-vectors`（`$STRATA_CLEAN_P2_DATA`），仓库里没有这份数据，缺它时测试会明确报出来而不是静默通过。
- `golden.json` 每条的 `file` / `sha256` 是生成机器的绝对路径，只作溯源；C++ 测试不读这两个字段。