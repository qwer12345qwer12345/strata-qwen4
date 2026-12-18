# 给执行模型的提示词 · v009 逐项消融

你负责执行和记录，不改代码、生产配置、管理器、默认参数或发布指针。用户允许本轮通过 strata-lab 分批占用推理窗口，每批必须恢复并检查生产。若你在别的时间或主机接手，先确认这项授权仍适用。每次只做一个计划，不开并行代理。以中文报告。

## 从首批结果接续

先读 ablation-results.md。mode8、clean、single-needle、single 已完成，跳过这四项。旧 storage-needle 启动失败，禁止 retry/resume。获准继续时，重新 validate 修正版 storage-needle.yaml，确认 name=v009-storage-needle-r2、只有 2 和 0、预估 24 样本。以全新任务执行，成功且检索全部正确才继续 storage.yaml 的 8 样本。后续逐项执行 wc、hc、gdn、ple、ready、host、long、topk。合计剩余 104 个样本。优先保持检索质量，再比较 512 token 持续解码，其次看预填。逐项记录生成窗口数、每窗耗时、stage、草稿接受与提议总数。两个 B/A 都小于 1 代表 A 吞吐两次均高，幅度波动与方向冲突分别报告。

## 开始前

1. 在推理主机读 /opt/strata/AGENTS.md、README.md、V2.md。计划在 ~/strata-v009/ablations/，版本库对应 benchmarks/v009/ablations/。若缺失，从 qwer12345qwer12345/strata-qwen4 的 PR #11 取同名文件。只读对应的 algorithms 单页和必要源码，避免一次加载全仓。
2. 执行 strata-lab status。要求 release=v009、model=sakura-qwen4-35b-a3b-abliterated-ud-q6_k_xl、state=PRODUCTION_READY、production=active、active=null。核验 /opt/strata/production/current/build-cuda13-sm86/strata 的 SHA-256 为 dd9659a550358202347ad0c935e170df45ca9d6ce5aa4c039d0d16fc464f42e5。若忙则等待，版本或摘要不符就停止。
3. 新建独立研究目录，先写台账。每条登记计划名、假设、可推翻条件、下一步、YAML 摘要、已有 ID 和恢复状态。先看旧台账与 status.recent，重复接手从未完成的一项继续。*.yaml.check 是旧预检，不是结果。
4. 只用 strata-lab。禁用 sudo、systemctl、直接 HTTP、独立 GPU 程序、手工停产、重置 GPU、清缓存和绕过管理器的环境注入。不得使用 qsa-20261213。网络先直连，失败仅重试 http://127.0.0.1:7897，仍失败就报告。保留平台注入的会话变量。

## 每批操作

在普通前台 Bash 分开执行以下命令，每次替换计划名和 ID。不要写循环自动 submit。validate 失败就留诊断，不能删掉关键参数或换旧算法求通过。

```bash
cd ~/strata-v009/ablations
strata-lab validate storage-needle.yaml
# 检查下述约束并持久化假设后再执行
strata-lab submit storage-needle.yaml
# 记录 accepted 返回的 ID，等待管理器完成
strata-lab status
strata-lab progress <ID>
strata-lab results <ID>
strata-lab compare <ID>
```

- 校验 valid、摘要、candidate=sakura、模型、arm 顺序、cold、seed=42、实际输入预算、样本数和 warnings。吞吐计划 512 输出上限，needle 64。两周期，每周期正序再逆序，N 臂每个负载共 4N 次独立会话。三深度检索另乘 3。修订后全套 14 项共 156 个样本。若版本或生成矩阵变化，先解释差异。
- 生产单元 CLEAN=1，实验单元默认 CLEAN=0，管理器可能把实验单元标为 production。以每臂实际生效环境为准。storage、storage-needle、host、topk 未显式指定 CLEAN，单列实验默认。不可跨计划拼成对照。不能把缺省 TOPK_MULTI 等同强制 1。2S/DXMMA 即使写 0 也会触发布局冲突。任何旧 QSA 只存在于受管冷启动对照臂，禁止与生产共享快照或写回为默认。
- 接受后保存完整 ID 和 stdout。断线先查 status、progress、results，不重提。等待平台通知或按管理器文档查状态。卡住时只对自己确认的 ID 使用 strata-lab cancel。不要自动 retry/resume。每批要求 outcome=success，events 最后一项为 PRODUCTION_READY，重新核对步骤 2 全部条件和会话恢复。出现未恢复、Xid、OOM、数据损坏、异常截断或检索失败时停止后续批次并报告。不要自行维修生产。

## 顺序与归因

| 文件名省略 .yaml | 对照和需要确认的证据 |
|---|---|
| mode8 | CLEAN=1，8 对 0。确认 LDS 与 clean 的真实选路，报告组合效应，不单独归功于 down。 |
| clean | mode 0 下 1/0/2，核对 staged/multi/direct。历史 12/14 不能替代当前 14/14。 |
| single-needle、single | 先检索后吞吐，KEYI8=2，Single 1/0。核对 2112 B tile、DX、TC、整窗日志和旧链。 |
| storage-needle、storage | 仅用名称以 -r2 结束的新计划。显式 Single=0 后测 KEYI8=2/0，报告存储与消费的联合效应。禁止 KEYI8=1。 |
| wc、hc、gdn | 每项单独提交。分别检查 INT8 KV 单查询、HC 对齐 T≥2、GDN 两个 Q8_0 投影 T=3。不要开会使 prof_on_ 为真的观测方式来证明 fixed-K。 |
| ple | 1/0/2/3，分别报整窗、gather、覆盖率和缺页。没有分项计数就明确写缺口。 |
| ready、host | 前者比较 CPU 就绪队列，后者固定队列开启，仅改调用线程参与。确认确有 CPU 专家工作。 |
| long、topk | 96K 单独分层。前者比较长短图，后者固定长图，比较强制多 CTA 与关闭。检查 pos0+T、scratch 和真实 kernel。 |

另做只读检查。运行仓库 benchmarks/v009/check_math.py，核对 math-results.json，记录紧凑网格、快照、PLE 和显存预算的边界。绝不在生产上关掉正确性保护。需要设备 parity、同权重固定一段投影或快照恢复而现有声明不支持时，列明缺少的受管基准、预期 SHA/源树与最小用例，不执行旧版同名程序来充数。

## 输出

每批把原始 results、compare、validate 保存在本机私有研究目录。每臂区分编入、主机选择、实际执行。可以读取该任务对应时间段的实验日志，过滤掉用户内容。图捕获不能证明回放，缺证据写“未证实命中”。禁止把未命中写成没有收益。

逐样本记录计划、任务 ID、摘要、实际环境、长度、深度、缓存、周期、位置、臂、状态、prefill_tps、decode_tps、TTFT、wall、峰值显存、草稿接受数/总数、finish 和质量。保留慢样本与无效原因。检索逐例检查 passed、needle_present、exact_answer、truncated=false。长解码允许 finish=length 且达到预算，只作吞吐用。输出内容只存哈希或必要布尔值。

同长度、深度、缓存和周期内，分别报 median(B)/median(A)，另有 C、D 时均除以 A。吞吐大为好，延迟小为好。两周期分别给出，不合池，不剔除慢值。缺样、形状未覆盖、工作量变化、结论冲突或质量退化都不要宣称获益。最终给出每项一行的中文表、原始证据相对路径、生产恢复记录、仍缺的证据和下一步建议。只提交给用户审阅，不推送或部署。
