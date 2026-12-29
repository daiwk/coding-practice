# GPU 四项实现与验证记录

## 环境、隔离与范围

- 仓库 `daiwk/coding-practice`，独立分支 `daiwk/gpu-examples-fsdp`；初始工作树干净，fetch后最新 `origin/main=9a3d375a8907f8a02f892f02a5178c4ca73aeaac`，本分支直接基于此提交。没有更改其他工作区、用户成果或 collections；实现验证阶段未执行推送/PR/合并/发布。
- 实际设备 **NVIDIA A800-SXM4-80GB**，SM80，80 GiB/卡。不是A100。Python3.12，PyTorch **2.9.1**（复用原CUDA安装）、CUDA13.1、NCCL2.27.5、驱动535.261.03；两卡分别绑定可见逻辑0/1。
- 单卡先用空闲卡0，双卡运行前重新检查0/1无计算进程；其余卡不启动作业。短测后无驻留torchrun子进程，显存归零（最终检查见下）。不使用强杀或警告过滤。
- 使用独立用户venv `coding-practice-gpu`，`--system-site-packages`复用已有torch原文件，新增包仅装venv：transformers4.57.6、peft0.18.1、accelerate1.12.0；构建工具Markdown3.8.2/Pygments2.19.2也只装该环境。未替换系统/共享torch，未读写凭据、下载模型或调用外部模型API；HF训练设置离线标记。
- 完整命令、输入输出/中间shape、预期值及边界在 [GPU_EXAMPLES.md](GPU_EXAMPLES.md)，源码内中文docstring同步。stdout/stderr、最小生命周期探针、模型及pip记录保留在本次私有证据目录，不纳入站点或Git。本文只列核实的指标。

## 四项真实 CUDA 结果

### 1. 原生 RoPE 与 long-rope CLI

```bash
CUDA_VISIBLE_DEVICES=0 python -m examples.foundations.attention --case rope --device cuda
CUDA_VISIBLE_DEVICES=0 python -m examples.foundations.attention --case long-rope --device cuda
```

均退出0。输入、位置、独立复数/旋转参考、输出设备四字段均为 `cuda:0`，FP64 `[1,1,1,4]`。RoPE位置3结果 `[-0.9899924966004454,0.1411200080598672,1.999100067497975,0.05999100040499132]`，平方范数5，相对点积 `4.952972446391183`；与复数参考在 `atol=1e-12,rtol=1e-10` 内一致。long-rope使用不同向量 `[1,0,1,0]`，旧缓存点积 **1.8595397475817048**，重建 **1.9689092967122725**；不是上轮外部探针 `[1,0,2,0]` 的点积，不能混用数值。默认CPU与原case保留，无卡CUDA请求失败而非回退。

### 2. 调度驱动真实小模型批推理 / CUDA量化

```bash
CUDA_VISIBLE_DEVICES=0 python -m examples.serving.scheduler --case batching --device cuda
CUDA_VISIBLE_DEVICES=0 python -m examples.serving.quantization --case weights --device cuda
CUDA_VISIBLE_DEVICES=0 python -m examples.serving.quantization --case kv --device cuda
```

均退出0，关键张量均断言CUDA。调度复用原 `simulate` 的分块/动态补位动作，但用真实TinyLM输出和GPU缓存；模型与logits设备 `cuda:0`，batch最大2，首批tokens `[2,2]`、KV `[2,1,2,16]`，之后cache增长，完成即释放请求缓存。逐动作完整前缀参考最大logit误差 **1.1920928955078125e-7**；逐条greedy完整输出一致：short `[43,102]`，long `[43,102,219,109,107,35]`，late `[142,64]`；`live_request_caches=0`。CPU到达/分桶/页账本与合成时间不算GPU执行或GPU计时。

INT4权重：CUDA量化/位打包/拆包/反量化/浮点矩乘；真实编码 `[16]` uint8、scale `[4]` FP64，payload **48 B**。编码每字节、scale和反量化与标准库独立CPU实现对拍。输出最大误差 **0.09692120660440012**，小于解析上界 **0.2930966876721427**。

KV：旧K沿时间axis0、旧V沿特征axis1，近期2 token精确保留，payload **608 B**（原FP64 2048 B）；CUDA attention输出最大误差 **0.006936598406864489 <0.01**。这只是PyTorch张量运算，不是融合低比特内核，不宣称吞吐加速。

### 3. 原生 HF tiny CUDA LoRA

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 \
  "$HOME/.venvs/coding-practice-gpu/bin/python" -m llm_lab.hf_sft \
  --tiny --device cuda --steps 2 --batch-size 2 --output outputs/gpu-hf-tiny
```

退出0，随机Qwen2无需下载，3584个可训练参数；输入 `[2,43]`、logits `[2,43,256]`，输入/输出/参数/有限梯度均CUDA。最大adapter梯度 **0.26392003893852234**，最大实际参数变化 **0.000400271121179685**；冻结参数无梯度，优化器仅持有adapter。验证NLL **5.579884719848633 → 5.576320362091065**，末训练loss **5.562501430511475**。adapter实际保存到磁盘、另命名载入同一冻结基座，logit最大误差 **0**。两步只证明接入/标签/更新/保存重载，不证明语言能力。

### 4. NCCL/FSDP：基线、定位、修复及异常清理

原生双卡训练共同参数：`--device cuda --backend nccl --strategy fsdp --precision bf16 --dim 32 --layers 1 --heads 2 --kv-heads 1 --hidden-dim 64 --seq-len 16 --batch-size 2 --steps 2 --warmup 0 --no-save`，由 `python -m torch.distributed.run --standalone --nproc-per-node=2 -m llm_lab.train` 启动。DDP改strategy；完整可复制命令见运行说明。

| 对照 | 结果 |
|---|---|
| main 9a3d375a 原生 FSDP、eager device_id | 退出0、训练正常；每rank退出时报communicator未销毁，共2条；默认组已有destroy，非新增回归 |
| eager NCCL + 普通all_reduce + destroy | 无communicator警告 |
| eager NCCL + 只构造FSDP + destroy | 无communicator警告 |
| eager NCCL + 首次FSDP forward + destroy | 每rank1条communicator警告；不需要backward |
| 上述路径先del模型/输出并gc | 警告仍在，故不是简单延迟Python模型析构即可解决 |
| 延迟建组 + 相同原生FSDP训练 | 退出0，communicator警告0条，结果同基线 |
| 延迟建组 + 原生DDP训练 | 退出0，stderr空，communicator警告0条 |
| 延迟建组 + DDP/FSDP真实首步更新后双rank同时故障 | 预期捕获指定异常，各rank均确认组未初始化，退出0，无communicator警告 |

可复现上游交互范围的探针：[probe_nccl_lifecycle.py](../scripts/probe_nccl_lifecycle.py)：

```bash
# 对比 --stage collective / wrap / forward / backward；加 --release-model 排除模型引用。
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  scripts/probe_nccl_lifecycle.py --stage forward --eager
# 同样命令去掉 --eager，走项目采用的延迟建组路径。
```

修复不用私有API/硬编码版本分支：保留每rank `set_device`，不在 `init_process_group` 传eager `device_id`；第一次CUDA collective再建立通信器。正常/异常finally统一幂等cleanup，不加异常barrier，不屏蔽stderr。**定位到eager建组+首次FSDP前向的上游生命周期交互，不声称已证明某个额外子组或完成C++根因修补**；延迟建组是经过真GPU对照的可用方案。FSDP上游TypedStorage弃用警告仍存在（正常训练每rank一条），明确保留；异步rank失联/硬崩溃、跨机以及FSDP完整checkpoint汇集不在此轮覆盖。

修复后DDP/FSDP均world2/backend nccl/25696参数、每rank两步，验证loss **5.541848182678223 → 5.35224723815918**。FSDP峰值allocated **0.0162949562 GiB**；短测吞吐约919 token/s，含启动/极小批规模，不作为性能结论或跨版本比较。

## CPU、目录与站点

- 初始实现验证：`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m unittest discover -v`：**238 tests / 20.184s / OK (skipped=1)**；唯一skip是明确需要CUDA的同路径测试。CPU执行新增量化/批推理、奇数尾和零组、无静默回退、延迟建组mock及幂等cleanup；其他所有既有case保持。PR 后续新增契约测试见下节。
- 知识点catalog保留原CPU/标准库argv，note新增可选GPU命令/实现定位；旧HF run面板与生成运行文档同步，站点从静态导入闭包包含真实GPU源码，新增中文说明与报告加入显式白名单。
- `python -m llm_lab.checks` 8 tests、interview foundations 27、post-training 12、systems 15，均OK；原生CPU/Gloo双rank DDP一步退出0，保留无GPU多卡教学兼容。`examples.serving.validate` 全部30条catalog通过。
- `python -S -m examples.serving.scheduler` 与 `python -S -m examples.serving.quantization` 均退出0，证明不加载site-packages也可继续运行原标准库入口；隐藏全部CUDA后显式请求四类CUDA原生命令都退出1，无静默CPU回退。
- 初始真CUDA `python -m unittest examples.serving.test_gpu -v` **6 tests / OK，无skip**，包括CPU与CUDA共享数值路径、奇数尾/零组打包；本阶段HF原生命令重跑结果同上。
- `generate_run_docs.py --check`通过；目录12 tests、站点14 tests通过（新增GPU源码AST定位/链接回归，不依赖ML import）。完整生成 **199 reviewed sources / 175 topic pages / 566 assets**；`check_site.py` 检查 **374 HTML页面**、本地链接/锚点、发布子路径与源码一致性通过。可选GPU实现按真实AST行号链接，不复制固定旧行号。
- 最终 `nvidia-smi`：8卡均 **0 MiB / 0%**，计算进程列表为空；未留下本轮torchrun/训练子进程，用户已有站点预览等非本轮作业未改动。

## PR 回归修正：可选设备契约与冷导入隔离

- 首轮站点 CI 的目录浏览器已通过 3243 项断言，但源码浏览器仍假定 `rope_demo` 无外部形参，与新增的 `device="cpu"` 不符。现在用标准库 AST 核对真实签名、默认 CPU 及返回字段，中文 docstring 明确显式 CUDA、不可用时报错、同设备位置/参考与 Python 返回值；保留三条原教学断言、形状、源码逐字符比较、复制、下载与真实行号跳转，并增加 long-rope 与 CUDA 指南链接覆盖。站点检查不导入 torch。
- 另在与 CPU CI 一致的独立 **Python 3.12.4 / torch 2.5.1+cpu / 未安装 NumPy** 环境中复现 `tests-serving`：`test_cold_imports_have_no_output_or_global_random_side_effect` 子进程因 `gpu.py` 顶层导入 torch，捕获到 `Failed to initialize NumPy: No module named 'numpy'` 警告而失败。本地 torch 2.9.1 且有 NumPy 的全量单测没有暴露此差异。
- 修正为调用张量函数时才加载 torch、模型与设备辅助模块，推理函数仍进入 `torch.inference_mode()`。原零输出/RNG 门禁不变，额外断言 serving 冷导入不能加载 torch；没有靠安装 NumPy、屏蔽警告或放宽门禁处理。`python -S -c 'import sys, examples.serving.gpu; assert "torch" not in sys.modules'` 通过。
- 同一 CPU CI 环境下，`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m unittest discover -s examples/serving -t . -p 'test_*.py' -v` 修正后 **67 tests / OK (skipped=1)**；实际 CUDA 重跑 `python -m unittest examples.serving.test_gpu -v` **7 tests / OK，无 skip**，新增测试核对省略设备等价显式 CPU、四项设备字符串、非 Tensor 返回值及原数值契约。
- 修正懒加载后的完整 CPU 单测在上述 torch 2.5.1 环境重跑 **239 tests / 15.928s / OK (skipped=1)**；目录 **12 tests**、站点 **14 tests** 及 catalog、旧运行文档、逐篇表、社招映射和兼容章节全部新鲜度门禁通过。
- 独立干净源码快照执行与 CPU CI 相同的 `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python scripts/verify_all.py --legacy --group-verifiers`，**197/197 条命令通过、0 失败**，包含此前失败的第 185 条 `tests-serving`、全部组验证器、旧文档命令和旧模块集成回归。197 是命令数量，不是独立实现数或 GPU 测试数。
- 复用已有独立 Playwright **1.56.1** 与 Chromium **141.0.7390.0**，在新建干净源码快照中真实运行完整 `node tests/source_browser.cjs`（**282 项断言**）与 `node tests/site_browser.cjs`（**3243 项断言**），全部通过，覆盖 1440/390/320 宽度；预览仅挂载生成站点的项目子路径，结束关闭服务与浏览器。构建与链接检查仍为 **199 sources / 175 topics / 374 HTML / 9469 links**。未修改共享浏览器环境，未跳过本地浏览器测试；GitHub Actions 使用其原有门禁单独验证。

### 明确剩余限制

上游2.9.1的TypedStorage弃用警告保留；eager NCCL/FSDP的C++通信器根因未在本仓库修补，但公开延迟初始化方案已通过基线/最小探针/原生双卡/故障注入对照。无大模型下载、完整FSDP权重汇集、跨机/硬故障恢复、自定义低比特内核或生产吞吐承诺；这不妨碍本次四项功能实现与小规模GPU正确性验收。
