# 本地源码增量（patches）

本目录存放相对导入源码树 `upstream/strata-v0.2.29/` 的本地补丁。源码树是事实来源，补丁是可重放的修改记录：每个补丁由对应的原子源码提交经 `git format-patch` 生成，保留原始作者、日期与完整提交说明；不手工拼接补丁。

## 固定上游

- 上游仓库：https://github.com/Niko1221/Strata.git
- 固定 tag：`v0.2.29`（tag 对象 `c9eea9679fa71b2bb73b4e46128d8b91748c93d1`，对应提交 `3f72fa282604d2405e00a73c928c5076bc0c0df0`）

## 目录规范

按主要目的分类，目录按需创建：

- `bugfix/` —— 修复原仓库不足的补丁。
- `compat/` —— 兼容适配补丁。
- `perf/` —— 性能优化补丁。
- `test/` —— 新增测试或测量能力的补丁。
- `feature/` —— 新增能力的补丁（如原生视频输入）。

## 编号规范

- 全局递增的四位编号，编号即应用顺序，跨目录排序，废弃编号不复用。
- 命名：`NNNN-模块-具体改动.patch`。

## 干净基线与重放

基线 = `v0.2.29` tag 树（上游布局，`engine/` 在根）。补丁用仓库根相对路径（`upstream/strata-v0.2.29/...`），重放时剥离前缀（`-p3`），从干净基线开始按全局编号顺序应用；已在源码上应用过的补丁不得重复应用。

    git clone --depth 1 --branch v0.2.29 https://github.com/Niko1221/Strata.git /tmp/strata-base
    cd /tmp/strata-base && git am -p3 <repo>/patches/bugfix/*.patch

重放后校验源码树与本仓库 `upstream/strata-v0.2.29/` 一致（输出应为空）：

    diff -r /tmp/strata-base/engine <repo>/upstream/strata-v0.2.29/engine

## 重放的已知例外

以下两处是记录本身的既有状态，不是重放失败；在 `main` 上按全局编号重放也会遇到。

- **`0006` 不参与上游树的重放。** 它改的是本仓库的 `patches/README.md`，路径不在 `upstream/strata-v0.2.29/` 下，`-p3` 剥不动（`git am` 报 `git diff header lacks filename information`）。仓库元数据补丁按 `-p1` 单独应用在仓库根；上面的示例命令只 glob `bugfix/`，恰好绕开了它，按编号重放全部目录则不会。
- **`0001` 的改动不在本仓库的源码树里。** 它把 `engine/src/kernels/qsa_rows_bench.cpp` 的几何取自编译期常量，来自 `perf/*` 分支的血统（同题提交 `0e36b3b` 在 `perf/v009` 等分支上）；`main` 与本分支的源码树都还是硬编码的 `constexpr int NH = 24, HD = 256, ...`。因此重放后 `diff -r` 会只剩这一个文件的差异。要消除它，要么把该改动落到源码树（会给无关的引擎基准带来一次提交），要么把它移出本分支的记录——两者都跨分支，需先决定。
- **源码树里的 `__pycache__` / `.pytest_cache` 会让 `diff -r` 多出 "Only in" 行。** 它们被 `upstream/strata-v0.2.29/.gitignore` 忽略，不会进提交，但在源码树内跑过 Python 测试就会出现；校验前清掉。
