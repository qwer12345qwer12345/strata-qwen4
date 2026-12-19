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
    cd /tmp/strata-base && ls <repo>/patches/*/*.patch | sort | xargs git am -p3

重放后校验源码树与本仓库 `upstream/strata-v0.2.29/` 一致（输出应为空）：

    diff -r -x .git /tmp/strata-base <repo>/upstream/strata-v0.2.29

## 重放的已知例外

- **源码树里的 `__pycache__` / `.pytest_cache` 会让 `diff -r` 多出 "Only in" 行。** 它们被 `upstream/strata-v0.2.29/.gitignore` 忽略，不会进提交，但在源码树内跑过 Python 测试就会出现；校验前清掉。

除这一条外，按编号重放全部补丁后 `diff -r` 应为空。

## 已废弃的编号

- **`0001`（`bugfix/`，qsa_rows_bench 取自编译几何）已移出本记录，编号 0001 废弃、不复用。** 它来自 `perf/*` 分支的血统：同题提交 `0e36b3b`（blob `234f32d..77a5454`，与补丁体逐字相同）在 `perf/fb70-opt`、`perf/v009`、`perf/v012`、`origin/perf/v009`、`origin/perf/v010`、`origin/perf/v011` 上，改动没有丢。`main` 与本分支的源码树都还是硬编码的 `constexpr int NH = 24, HD = 256, ...`，所以这个补丁重放出来会与源码树差一个文件，上面写的 `diff -r` 校验永远过不了。要在某条分支上恢复它，从那些分支取 `0e36b3b` 的内容，按编号规范重新入册。
- **`0006`（`feature/`，README 的 feature 目录说明）已移出本记录，编号 0006 废弃、不复用。** 它改的是本仓库的 `patches/README.md`，不在 `upstream/strata-v0.2.29/` 下，`-p3` 剥不动（`git am` 报 `git diff header lacks filename information`），按编号重放全部目录时必然卡住，此前只是被示例命令的 glob 绕开。仓库元数据不属于上游树，本就不该有补丁：那一行说明已经在 README 的目录规范里，源提交 `5dc017e` 也是本分支的祖先，移出记录不丢任何东西。
