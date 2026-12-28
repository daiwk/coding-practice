# ZIP迁移与单卡/多卡运行

> 本文保留原归档的独立 ZIP 迁移流程；本次仓库恢复已经移除包装目录，直接在仓库根运行，无需再次 unzip 或 cd coding-practice。以下安装脚本为原工程提供，恢复过程未执行它们；当前 CPU 练习可直接复用已安装的可信 PyTorch。

解压后进入 `coding-practice/`，所有命令均从这个目录执行。源码没有绑定 `<项目根目录>`；路径默认相对项目目录。运行脚本面向 Linux/WSL2 的 Bash 环境。

ZIP包含带注释的核心源码、24章笔记、配置、教学数据、安装/启动脚本和依赖声明。虚拟环境、`.git`、缓存、模型权重及历史 `outputs/` 不在ZIP里。`PACKAGE_MANIFEST.json`记录每个文件的字节数和SHA256。

## 最短启动

```bash
unzip coding-practice-portable.zip
cd coding-practice
bash scripts/setup.sh auto
bash scripts/launch.sh auto --config configs/smoke.json
```

`auto` 复用当前解释器已有的兼容PyTorch；没有PyTorch时安装CPU或CUDA构建。启动时按PyTorch的可见GPU数选择：0卡→CPU单进程，1卡→GPU单卡，多卡→DDP。新环境需要能下载依赖，或预先准备完整wheel目录。

## 安装模式

| 命令 | 行为 |
|---|---|
| `bash scripts/setup.sh auto` | 优先复用已有torch>=2.5,<3，否则检测NVIDIA GPU安装构建 |
| `bash scripts/setup.sh cpu` | 创建隔离环境并安装CPU PyTorch |
| `bash scripts/setup.sh cuda` | 创建隔离环境并安装CUDA PyTorch |
| `bash scripts/setup.sh reuse` | 只复用已有兼容PyTorch，适合容器/集群预装环境 |
| `bash scripts/setup_hf.sh auto` | 安装核心环境，并在同一`.venv`内增加HF/PEFT |

默认新装使用 PyTorch 2.5.1：CPU官方wheel或CUDA 12.1官方wheel，覆盖Python 3.10–3.12。已有兼容PyTorch无需改装。Python 3.13+、Blackwell GPU或特定驱动环境应显式选择官方支持的版本/构建，例如：

```bash
TORCH_VERSION=2.9.1 TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 \
  bash scripts/setup.sh cuda
```

上面的CUDA12.8构建需要匹配的NVIDIA驱动。请使用PyTorch官方安装矩阵选择构建，`nvidia-smi`显示的CUDA版本不是必须安装的本地Toolkit版本。默认CUDA12.1构建适合本项目原有Ampere学习场景；目标机器的GPU/驱动仍需实际检查。

解释器和虚拟环境目录可配置：

```bash
PYTHON_BIN=/path/to/python3.11 VENV_DIR=.venv-custom bash scripts/setup.sh auto
VENV_DIR=.venv-custom bash scripts/launch.sh auto --config configs/smoke.json
```

安装脚本沿用目标机器的pip配置。可用 `PIP_INDEX_URL` 指定你自己的公共或内部镜像；`TORCH_INDEX_URL`独立指定PyTorch构建仓库。本项目没有内置原机器的内部包仓库地址。

CPU/CUDA PyTorch wheel较大；官方下载速度不足时可使用包含对应构建的可信镜像，或选择预装环境的`reuse`模式。`PIP_TIMEOUT`与`PIP_RETRIES`可调整连接/读取超时与重试次数。

## CPU、单卡、多卡

```bash
# 无GPU，或只想练习CPU
bash scripts/launch.sh single --device cpu --config configs/smoke.json

# 只使用物理GPU3；CUDA_VISIBLE_DEVICES过滤后，程序看到的逻辑编号是0
CUDA_VISIBLE_DEVICES=3 bash scripts/launch.sh auto --config configs/smoke.json

# 指定2卡
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 bash scripts/launch.sh ddp \
  --config configs/smoke.json --output outputs/ddp2

# 使用全部可见GPU
bash scripts/launch.sh ddp --config configs/smoke.json

# FSDP完整分片，需要CUDA GPU
bash scripts/launch.sh fsdp --config configs/smoke.json

# 无GPU也能学习DDP集合通信：CPU + 2个Gloo进程
NPROC_PER_NODE=2 bash scripts/launch.sh ddp --device cpu \
  --config configs/smoke.json --output outputs/ddp-cpu
```

`NPROC_PER_NODE`必须为正整数；GPU进程数超过可见卡数会提前报错。`DEVICE=cpu`也可指定CPU；显式 `--device`优先。GPU不支持BF16时，训练与attention性能实验回退FP32，并报告实际精度。

DDP默认GPU使用NCCL、CPU使用Gloo；可通过 `--backend`显式设置。单卡模式无需初始化通信组。CPU运行FSDP会给出明确提示，模型分片实验在CUDA上执行。

全局batch = 每卡batch × 梯度累积 × 数据并行进程数。换卡数时应同时考虑全局batch变化；不同实验使用不同output目录。

## 核心实验与可选模型

```bash
source .venv/bin/activate
python -m llm_lab.checks
python -m llm_lab.attention --device cpu
bash scripts/smoke.sh cpu

# 可选HF模型；依赖也安装到同一个.venv
bash scripts/setup_hf.sh auto
.venv/bin/python -m llm_lab.hf_sft --tiny --steps 5
HF_HOME="$PWD/models/huggingface" .venv/bin/python -m llm_lab.hf_sft \
  --model Qwen/Qwen2.5-0.5B --steps 20
```

ZIP不携带预训练模型。核心TinyLM/检索/RL教学实验不下载模型；真实HF模型使用远端仓库或把`--model`换成完整的本地模型路径。

单卡/多卡统一入口是 `llm_lab.train`。SFT/DPO、PPO/GRPO、HF LoRA等教学实验保持单进程入口，可以在多卡机器上通过`CUDA_VISIBLE_DEVICES`选择一张卡。

## 直接使用torchrun与多机边界

单机启动脚本使用 `--standalone` 自动配置会合地址。已经使用集群启动器时，可以直接执行：

```bash
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m llm_lab.train --strategy ddp --config configs/smoke.json
```

训练代码读取 `RANK`、`LOCAL_RANK` 和 `WORLD_SIZE`，可以交给标准多机torchrun；本次实测覆盖CPU双进程及单机GPU多卡，多机网络没有实测。多机需要按集群规范设置节点数、节点编号、主节点地址/端口，并确保训练数据与rank0输出路径可访问。

## 离线依赖与重新打包

完全离线机器需在相同操作系统、架构和Python版本的联网机器上准备依赖wheel，包括对应CPU/CUDA PyTorch构建、pip/setuptools/wheel及可选HF依赖。安装时使用 `--no-index --find-links /path/to/wheelhouse`，再执行项目的editable安装。ZIP本身是源码包，不是完整容器镜像。

更新笔记或代码后可重新打包：

```bash
python3 scripts/package.py --output ../coding-practice-portable.zip
```

核心代码阅读顺序：`model.py` → `train.py` / `distributed.py` → `posttrain.py` → `serving.py` → `moe.py` / `retrieval.py`。注释重点解释张量布局、下一token标签、缓存位置、同步时机和损失口径。
