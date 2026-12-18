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

## 编号规范

- 全局递增的四位编号，编号即应用顺序，跨目录排序，废弃编号不复用。
- 命名：`NNNN-模块-具体改动.patch`。

## 干净基线与重放

基线 = `v0.2.29` tag 树（上游布局，`engine/` 在根）。补丁用仓库根相对路径（`upstream/strata-v0.2.29/...`），重放时剥离前缀（`-p3`），从干净基线开始按全局编号顺序应用；已在源码上应用过的补丁不得重复应用。

```bash
git clone --depth 1 --branch v0.2.29 https://github.com/Niko1221/Strata.git /tmp/strata-base
# 在本仓库根目录，按文件名中的全局编号排序
python3 - <<'PYTHON'
from pathlib import Path
import subprocess
series = sorted(Path("patches").glob("*/*.patch"), key=lambda p: p.name)
subprocess.run(["git", "-C", "/tmp/strata-base", "am", "-p3",
                *(str(p.resolve()) for p in series)], check=True)
PYTHON
```

v009 使用 0001 和 0015 起的连续增量。0002–0014 属于早先各研究分支，部分互相覆盖。0015 直接从 0001 之后导入 8b1137a 的源码差异，0029 再按适用条件加入单查询注意力。只应用本分支内的补丁。

重放后校验源码树与本仓库 `upstream/strata-v0.2.29/` 一致（输出应为空）：

    diff -r /tmp/strata-base/engine <repo>/upstream/strata-v0.2.29/engine
