# 四项 GPU 补齐：入口、张量契约与复现

这是 **可选 GPU 路径**，不替换原有 CPU / 标准库教学案例。必须先确认 GPU 获配且空闲，再设置 `CUDA_VISIBLE_DEVICES`；下面的 `0,1` 是可见逻辑卡示例，不是共享主机固定预约。全部从仓库根执行，不需要凭据，不下载模型。

## 1. 截图中的 RoPE / long RoPE

源码：[rope_demo / long_rope_demo](../examples/foundations/attention.py)，旋转核心：[rotate](../interview/foundations/attention_lab.py)。

```bash
python -m examples.foundations.attention --case rope                  # 原默认 CPU
python -m examples.foundations.attention --case rope --device cuda
python -m examples.foundations.attention --case long-rope --device cuda
```

`device='cpu'|'cuda'` 是函数的可选输入；输入/输出 `float64[B,H,T,D]=[1,1,1,4]`，位置为同设备 `[1]`。RoPE 的 `angle=[2]`、复数参考 `[1,1,1,2]`、还原 `[1,1,1,4]` 均在所选设备。结果 JSON 明列 `device/position_device/reference_device/output_device`；CUDA 应全为 `cuda:0`。`.tolist()` / `.item()` 仅在最终报告搬回主机，不是计算回退。

期望：位置3旋转 `[1,0,2,0]` 得约 `[-.9899925,.1411200,1.9991001,.0599910]`，平方范数5，相对点积 `4.9529724464`。long-rope 的 PI 位置 `8/4` 与位置2相同，旧缓存/重建点积约 `1.85954/1.96891`，两者相差 >0.1。这里只演示全频位置插值，不是完整 YaRN 或长文质量测试。其他 attention case 保留旧 CPU 默认，显式给未支持的 case 请求 CUDA 会报错；无 CUDA 时不会静默退回 CPU。

## 2. 原调度计划驱动真实 CUDA 批推理

源码：[scheduler.main](../examples/serving/scheduler.py)、[scheduled_demo](../examples/serving/gpu.py)、[TinyLM.forward](../llm_lab/model.py)。

```bash
python -m examples.serving.scheduler --case batching                 # 原标准库模拟
python -m examples.serving.scheduler --case batching --device cuda
python -m examples.serving.scheduler --case chunked --device cuda
```

显式设备选择同一固定 GPU 负载：`short/long/late` 三个请求，prompt 长4/4/6，output 长2/6/2；2槽、每轮4 token预算、每请求prefill块2。`late` 合成到达2ms，短请求完成后长请求仍活跃，等待者补入；预填充与解码复用真实 KV。

`simulate()` 原有 CPU 调度和 PagePool 仅给出 `(name,phase,n)` 计划，**不把合成 token 或成本当模型输出/硬件延迟**。按 `(旧缓存C,本轮N)` 分桶合批，`tokens=int64[B,N] -> logits=float32[B,N,256]`；模型1层、隐宽32、H=2/Hkv=1/Dh=16，KV各为 `[B,1,C+N,16]`。无padding，不同长度的请求可能分开调用，故不是任意ragged高效引擎。

参数、输入、logits、KV逐项断言设备。逐动作与无缓存单请求完整前缀 logits 对拍（`atol=2e-6, rtol=2e-4`），再逐请求独立完整生成核对全部 greedy token。期望 `tokens_identical=true`、`max_batch=2`、`live_request_caches=0`，trace给出每批名字/中间shape/设备。CPU仍负责到达、排序、分桶、准入、页账本和token `.item()` 同步；GPU缓存是普通张量，非分页内核，没有吞吐或延迟收益主张。

## 3. CUDA INT4 权重和 KV 量化

源码：[quantization.main](../examples/serving/quantization.py)、[tensor_int4 / quantized_demo](../examples/serving/gpu.py)。

```bash
python -m examples.serving.quantization --case weights                # 原标准库 bytes 实现
python -m examples.serving.quantization --case weights --device cuda
python -m examples.serving.quantization --case kv --device cuda
```

`tensor_int4(float64[R,C], axis, group_size=8)` 返回同设备 `uint8[ceil(R*C/2)]`、`float64[G]` scale、`float64[R,C]` 反量化。CPU构造坐标组；在CUDA执行 `amax/7 -> round/clamp[-7,7] -> +8 -> nibble位打包 -> 位拆包 -> 乘scale`。奇数尾高半字节0，全零组scale1；逐组检查误差≤scale/2+1e-12。**不是只把CPU算好的量化结果搬到GPU**。

- 权重 `W[4,8] @ x[8] -> y[4]`：编码16 B + scale32 B=48 B；原始FP64权重256 B。核对浮点原权重/反量化权重读出，输出误差不超过最大权重误差×sum(abs(x))。
- KV `K/V[16,8]`：旧14行INT4，最近2行保持FP64；K沿时间axis0（每通道2组），V沿特征axis1（每token1组），`Q[8]` 经分数 `[16]` / softmax 读出 `[8]`。实际payload 608 B（含scale和近期残差），原FP64 2048 B；attention最大误差<0.01。
- 独立 **CPU标准库参考** 额外核对每个编码字节、scale、反量化矩阵；该参考不计为GPU计算。主体量化和浮点GEMM/attention在CUDA，控制循环仍是Python，未实现AWQ/KIVI完整在线flush/融合W4A16内核，不声称INT4加速。

也可给 `--device cpu` 离线运行相同张量路径；省略设备仍是无torch依赖的旧标准库入口。

## 4. 独立用户环境运行原生 HF LoRA

本轮用户venv复用已有CUDA torch，不修改系统/共享包。请将路径替换为自己的**新**用户环境；先用CUDA torch解释器创建venv，切勿把CPU torch覆盖进来。

```bash
python -m venv --system-site-packages "$HOME/.venvs/coding-practice-gpu"
V="$HOME/.venvs/coding-practice-gpu/bin/python"
"$V" -m pip install transformers==4.57.6 peft==0.18.1 accelerate==1.12.0
"$V" -c 'import torch; print(torch.__version__, torch.__file__, torch.cuda.is_available())'
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 "$V" -m llm_lab.hf_sft \
  --tiny --device cuda --steps 2 --batch-size 2 --output outputs/gpu-hf-tiny
```

源码：[hf_sft.main](../llm_lab/hf_sft.py)。随机2层Qwen2，256词表、隐宽64、4查询头/2KV头，不下载tokenizer或权重。输入 `input_ids/labels/attention_mask=[B,T]`，本轮 `[2,43]`；logits `[2,43,256]`，loss标量，标签在prompt/padding处为-100，HF内部移位。LoRA rank8仅训q_proj/v_proj，3584参数；每步核对有限同设备梯度、冻结参数无梯度，训练前后adapter最大变化必须>0。

保存 `adapter/` 后在同一冻结基座另命名加载磁盘adapter，比较同批logits，报告 `adapter_reload_max_logit_error`。不以重新随机生成的基座伪造保存/加载测试。两步不保证验证损失下降；此路径不是大模型能力验收。返回JSON含设备、shape、梯度、参数更新、重载误差与NLL；输出目录务必换成未占用路径。

## 5. NCCL/FSDP 生命周期修复与故障测试

源码：[initialize / cleanup](../llm_lab/distributed.py)、[train.main finally](../llm_lab/train.py)、[故障注入](../scripts/check_distributed_cleanup.py)。

基线虽然调用 `destroy_process_group()`，当前PyTorch 2.9.1构建仍在FSDP退出时报警。最小对照：eager `init_process_group('nccl', device_id=...)` + 普通all_reduce正常；只构造FSDP正常；**首次FSDP forward后**在退出时每rank一条communicator警告，反向非必要；先del模型/gc也无效。移除eager `device_id`，保留 `torch.cuda.set_device(local_rank)`，让首个CUDA collective延迟建通信器，警告消失。不是已证实“用户没销毁组”或“FSDP额外组遗漏”，不修改上游私有API或强制终止。

项目使用公开的延迟建组路径，正常/异常都经幂等 `cleanup()` 销毁默认组和已注册子组。异常清理不加barrier，避免等待已失败rank。DDP保留，CPU/Gloo不受影响。

```bash
# 再次确认两张GPU空闲；输出目录请使用新的路径。
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2
for s in ddp fsdp; do
  python -m torch.distributed.run --standalone --nproc-per-node=2 -m llm_lab.train \
    --device cuda --backend nccl --strategy "$s" --precision bf16 \
    --dim 32 --layers 1 --heads 2 --kv-heads 1 --hidden-dim 64 \
    --seq-len 16 --batch-size 2 --steps 2 --warmup 0 --no-save --output "outputs/gpu-$s"
  python -m torch.distributed.run --standalone --nproc-per-node=2 scripts/check_distributed_cleanup.py \
    --device cuda --backend nccl --strategy "$s" --precision fp32 \
    --dim 32 --layers 1 --heads 2 --kv-heads 1 --hidden-dim 64 \
    --seq-len 16 --batch-size 2 --steps 2 --warmup 0 --no-save --output "outputs/gpu-fault-$s"
done
```

正常训练退出0，summary为world2/nccl/cuda；异常测试在**两rank真实第一步AdamW更新后**同时抛指定异常并预期捕获，每rank打印 `process_group_initialized=false` 后退出0。必须检查原始stderr没有communicator warning，并确认torchrun子进程退出和显存释放。TypedStorage弃用警告来自此版本上游FSDP，未屏蔽；保留为明确限制。该修复是可用的初始化生命周期兼容方案，不是对上游C++对象根因的完整修补；进程硬崩溃/失联不保证Python finally执行，也未覆盖异步rank故障恢复。

## 离线CPU与站点回归

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m unittest discover -v
python -m llm_lab.checks
python scripts/generate_run_docs.py --check
python scripts/test_topic_catalog.py
python scripts/test_site_build.py
python scripts/build_site.py
```

站点工具需 `requirements-site.txt`，建议同样放用户venv。build拒绝覆盖已有`_site`；只在确认没有该目录的新检出生成。新张量模块通过原目录CLI的静态导入闭包进入站点源码，原知识点目录仍用CPU命令供离线CI，note列出可选CUDA入口；本说明与实测报告由白名单纳入。实测设备/误差/警告对照见 [GPU_VALIDATION.md](GPU_VALIDATION.md)。
