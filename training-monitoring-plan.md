# 训练实时监控方案

## 概述

本方案定义了一套**框架无关、最小侵入、性能无损**的训练实时监控体系，覆盖计算、网络通信、IO 等多个维度的实时性能指标，包含**数据采集、数据上报、数据维护、数据看板**四大模块。

适用场景：大模型分布式训练（LLM/Diffusion/多模态），支持 Torch DDP/FSDP、Megatron-LM、DeepSpeed、Horovod 等主流框架。

---

## 架构总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                       训练节点（每台 GPU 机器）                        │
│                                                                     │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌───────────────────┐   │
│  │ GPU 指标  │  │ 网络指标  │  │ 存储/IO  │  │ 训练框架事件      │   │
│  │ (DCGM/   │  │ (NCCL    │  │ (iostat/ │  │ (hook/callback)  │   │
│  │  nvml)   │  │  netstat)│  │  df)     │  │                   │   │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────────┬──────────┘   │
│       │              │              │                 │              │
│       └──────────────┴──────────────┴─────────────────┘              │
│                              │                                      │
│                    ┌─────────▼──────────┐                           │
│                    │  Node Exporter /    │                           │
│                    │  DCGM Exporter     │                           │
│                    │  (Prometheus 格式)  │                           │
│                    └─────────┬──────────┘                           │
└──────────────────────────────┼──────────────────────────────────────┘
                               │ pull (每 5-15s)
                               │
                    ┌──────────▼──────────┐
                    │   Prometheus Server    │
                    │   (指标存储 + 聚合)     │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │     Grafana          │
                    │  (仪表盘 + 告警)      │
                    └─────────────────────┘
```

---

## 模块一：数据采集

### 1.1 计算指标（GPU）

| 指标 | 来源 | 采集方式 | 说明 |
|------|------|----------|------|
| GPU 利用率 (%) | DCGM / nvml | dcgm-exporter | 流处理器占用率 |
| GPU 显存使用 (MB) | DCGM / nvml | dcgm-exporter | 已用/总量 |
| GPU 温度 (°C) | DCGM | dcgm-exporter | 核心温度 |
| GPU 功率 (W) | DCGM | dcgm-exporter | 实时功耗 |
| SM 利用率 | DCGM | dcgm-exporter | 更细粒度的计算单元使用 |
| Tensor Core 利用率 | DCGM | dcgm-exporter | AI 计算核心利用率 |
| GPU Memory Bandwidth 利用率 | DCGM | dcgm-exporter | 显存带宽利用率 |
| GPU PCIe RX/TX (MB/s) | DCGM | dcgm-exporter | GPU 卡间 PCIe 吞吐 |

### 1.2 网络通信指标

| 指标 | 来源 | 采集方式 | 说明 |
|------|------|----------|------|
| NVLink 带宽 (GB/s) | DCGM / nvidia-smi | dcgm-exporter | 卡间互联带宽利用率 |
| NCCL 通信耗时 (ms) | NCCL 日志 / 框架 hook | filebeat / 结构化日志 | allreduce/allgather 等耗时 |
| 网卡 RX/TX (Gbps) | prometheus/node_exporter | node_exporter netstat | RDMA/IB 网卡流量 |
| 网络重传率 | /proc/net/stat | node_exporter | TCP 重传比例，异常定位 |
| NCCL 内部缓冲区状态 | NCCL_DEBUG_FILE | 日志解析 | debug 模式下采集 |

### 1.3 存储/IO 指标

| 指标 | 来源 | 采集方式 | 说明 |
|------|------|----------|------|
| 磁盘 IOPS | /proc/diskstats | node_exporter | 读/写 IOPS |
| 磁盘吞吐 (MB/s) | /proc/diskstats | node_exporter | 读/写带宽 |
| IO 等待时间 (ms) | iostat | node_exporter | await, svctm |
| 文件系统使用率 | df | node_exporter | checkpoint 写入路径 |
| 读/写平均延迟 (ms) | bcc-tools / BPF | ebpf_exporter | 可选，深入定位 |
| Checkpoint 写入耗时 | 框架回调 / 文件监控 | 结构化日志记录 | 自定义采集 |

### 1.4 训练框架指标（最小侵入方案）

**核心思路：框架层采集通过注册回调（callback/hook）实现，不修改训练代码逻辑。**

#### PyTorch
```python
# 无侵入方案：通过 torch.profiler + tensorboard 回调
# 或使用 torch.distributed.monitor API

# 最小侵入方案（推荐）：注册自定义 callback
class MetricsCallback(Callback):
    def on_train_batch_end(self, batch, logs=None):
        # 记录 step 耗时、loss、lr 等
        record_metric("train/step_time", elapsed)
        record_metric("train/loss", logs.get("loss"))
        record_metric("train/lr", logs.get("lr"))
```

#### Megatron-LM
```python
# Megatron 内置 timing 机制
# 在 arguments.py 中启用 timer:
args.log_timers_to_tensorboard = True
args.timing_log_level = 0

# 自定义：通过 training.py 中的 training_log 回调注入
# 只需修改配置文件，零代码侵入
```

#### DeepSpeed
```python
# DeepSpeed 内置监控能力
# 配置文件中启用 monitor:
# "monitor": {
#   "tensorboard": {"enabled": true},
#   "wandb": {"enabled": true}
# }
#
# 自定义指标通过 deepspeed.comm 获取 rank/group 信息追加
```

#### 通用无侵入方案（推荐）
```
通过 LD_PRELOAD 或 Python import hook 拦截关键函数：
  - torch.cuda.synchronize() 前后耗时
  - 分布式通信调用（allreduce 等）
  - checkpoint 文件写入
  - DataLoader 迭代

该方案对训练代码零修改，仅在启动时注入监控环境变量。
```

### 1.5 采集 Agent 设计

在每个训练节点上部署一个**轻量 Agent**（Go 或 Rust 编写），负责：

```
Agent 职责：
1. 启动并管理 dcgm-exporter、node_exporter 子进程
2. 接收框架层通过共享内存 / Unix Socket 上报的自定义指标
3. 聚合本地指标并在内存中缓存（5-15s 窗口）
4. 对外暴露 /metrics 端点（Prometheus 格式）
5. 健康检查和自愈（进程挂了自动拉起）
6. 资源占用控制在：CPU < 1%, 内存 < 100MB, 网络 < 1Mbps
```

---

## 模块二：数据上报

### 2.1 上报架构

```
┌──────────┐     pull     ┌───────────┐     remote write    ┌─────────────┐
│ Node 1   │─────────────▶│           │────────────────────▶│  Thanos /    │
│ Agent    │              │           │                     │  Victoria    │
├──────────┤              │Prometheus │                     │  Metrics     │
│ Node 2   │─────────────▶│  Server   │                     │  (长期存储)   │
│ Agent    │              │           │                     └─────────────┘
├──────────┤              │ (本地存储  │
│ Node N   │─────────────▶│  15天)    │
└──────────┘              └───────────┘
```

### 2.2 上报协议

- **格式**：Prometheus Exposition Format（业界标准，工具链最丰富）
- **传输**：HTTP/2, gzip 压缩
- **频率**：5-15s 一个采集周期（可根据规模调整）
- **数据示例**：
```
# HELP gpu_utilization GPU utilization rate (0-100)
# TYPE gpu_utilization gauge
gpu_utilization{gpu_id="0",host="node-01",job="training"} 87.5
gpu_utilization{gpu_id="1",host="node-01",job="training"} 92.1

# HELP nvlink_tx_bytes NVLink TX bytes
# TYPE nvlink_tx_bytes counter
nvlink_tx_bytes{gpu_id="0",link="0",host="node-01"} 1.234e15

# HELP train_step_time_ms Training step time in milliseconds
# TYPE train_step_time_ms gauge
train_step_time_ms{model="llama-13b",host="node-01",rank="0"} 1245.3
```

### 2.3 指标标签规范

| 标签 | 含义 | 示例 |
|------|------|------|
| `job` | 训练任务名 | `llama-13b-pretrain` |
| `host` | 节点名 | `node-01` |
| `gpu_id` | GPU 索引 | `0` |
| `rank` | 分布式 rank | `3` |
| `model` | 模型标识 | `llama-13b` |
| `framework` | 训练框架 | `megatron`/`deepspeed` |

---

## 模块三：数据维护

### 3.1 存储策略

| 层级 | 存储引擎 | 保留周期 | 采样频率 | 用途 |
|------|----------|----------|----------|------|
| 热存储 | Prometheus TSDB | 7-15 天 | 原始精度 | 实时监控、最近调试 |
| 温存储 | Thanos / VictoriaMetrics | 30-90 天 | 降采样至 1min | 训练周期回顾、性能衰减分析 |
| 冷存储 | 对象存储 (S3/OSS) | 永久 | 降采样至 1h | 合规审计、长期趋势 |

### 3.2 降采样规则

```yaml
# Prometheus recording rules
groups:
  - name: training_downsample
    interval: 1m
    rules:
      - record: gpu_utilization:p50
        expr: quantile_over_time(0.5, gpu_utilization[1m])
      - record: gpu_utilization:p95
        expr: quantile_over_time(0.95, gpu_utilization[1m])
      - record: train_step_time_ms:avg_1h
        expr: avg_over_time(train_step_time_ms[1h])
```

### 3.3 数据清理与归档

- **Prometheus 自动过期**：配置 retention_time 自动清理
- **Thanos sidecar**：自动上传到对象存储，冷热分离
- **归档脚本**：每日将 24h+ 的原始指标以 Parquet 格式归档至对象存储，用于后续数据分析/报表

### 3.4 数据一致性

- 每个指标携带 `timestamp` 和 `host` 标签，支持多源去重
- 异常值处理：采集时过滤 NULL/NaN/Inf，上报失败重试（最多 3 次，指数退避）
- 采集丢失不超过 3 个周期时，Prometheus 自动补齐为 `stale` 标记

---

## 模块四：数据看板

### 4.1 Grafana Dashboard 设计

#### 总览页（Overview）

```
┌──────────────────────────────────────────────────┐
│  Top: 训练名称 | 当前步数 | 总步数 | 已用时间     │
├──────────────────────────────────────────────────┤
│  Row 1:                                           │
│  ┌──────────────┐ ┌──────────────┐ ┌────────────┐│
│  │  全局 TGS     │ │  全局 MFU     │ │  Loss 曲线 ││
│  │  (tokens/s)  │ │  (模型 FLOPS │ │            ││
│  │              │ │   利用率)    │ │            ││
│  └──────────────┘ └──────────────┘ └────────────┘│
├──────────────────────────────────────────────────┤
│  Row 2: 各节点 GPU 利用率热力图                     │
│  (x=gpu_id, y=host, color=util%)                  │
├──────────────────────────────────────────────────┤
│  Row 3: 时间线 (loss | lr | grad_norm | step_time)│
└──────────────────────────────────────────────────┘
```

#### 计算面板（Compute）

```
┌─────────────────────────────────────────────────────┐
│ Row 1: GPU 利用率 (按节点/GPU 分组)                   │
│   - 趋势图: 过去 1h                                    │
│   - Top K 异常 GPU                                    │
├─────────────────────────────────────────────────────┤
│ Row 2: 显存 + 功率                                      │
│   - 显存使用 vs 总量叠加图                              │
│   - 功率趋势 (对比 TDP 上限)                            │
├─────────────────────────────────────────────────────┤
│ Row 3: SM 利用率 + Tensor Core 利用率                  │
└─────────────────────────────────────────────────────┘
```

#### 网络面板（Network）

```
┌──────────────────────────────────────────────────────┐
│ Row 1: NVLink 总传输量 + 带宽利用率                    │
│ Row 2: 网卡 RX/TX (按 node 分组)                       │
│ Row 3: NCCL 通信耗时分布 (p50/p95/p99)               │
│ Row 4: 网络重传率 (异常告警)                           │
└──────────────────────────────────────────────────────┘
```

#### IO 面板（IO）

```
┌──────────────────────────────────────────────────────┐
│ Row 1: 磁盘 IOPS + 吞吐 (读/写分开展示)               │
│ Row 2: IO 等待时间分布                                 │
│ Row 3: Checkpoint 耗时变化趋势                         │
│ Row 4: 数据加载预取命中率 (DataLoader 效率)            │
└──────────────────────────────────────────────────────┘
```

#### 训练效率面板（Efficiency）

```
┌──────────────────────────────────────────────────────┐
│ Row 1: TGS (Tokens per Second per GPU)              │
│ Row 2: MFU (Model FLOPS Utilization)                │
│ Row 3: 计算/通信/IO 耗时分解 (Stacked Area Chart)    │
│ Row 4: Scaling Efficiency (weak/strong scaling)      │
└──────────────────────────────────────────────────────┘
```

### 4.2 告警规则（推荐）

| 告警项 | 条件 | 严重度 | 说明 |
|--------|------|--------|------|
| GPU 利用率低 | < 30% 持续 5min | Warning | 可能存在瓶颈或错误配置 |
| 显存 OOM 风险 | > 90% 持续 10min | Warning | 接近显存上限 |
| 网络带宽异常 | NVLink < 10% × 预期 持续 5min | Critical | 通信瓶颈 |
| 训练卡死 | step_time > 3× p99 持续 2min | Critical | 挂起或死锁 |
| Loss 发散 | loss > 3× rolling_avg 持续 3 step | Critical | 训练不稳定 |
| 节点宕机 | 指标消失 > 30s | Critical | 节点故障 |
| 磁盘空间不足 | < 10% 剩余 | Warning | checkpoint 可能失败 |

### 4.3 自定义看板（按角色）

- **研究员**：总览 + Training Efficiency 面板
- **SRE**：Compute + Network + IO 面板，告警实时推送
- **Manager**：训练任务成本面板（GPU 时数 × 单价）

---

## 实现路径（Phase Plan）

### Phase 1：基础设施搭建（1-2 天）
- [ ] 部署 Prometheus Server（单节点，本地存储）
- [ ] 部署 Grafana（导入预定义 Dashboard JSON）
- [ ] 所有节点启动 dcgm-exporter + node_exporter
- [ ] 验证基础 GPU/网络/IO 指标可见

### Phase 2：框架指标接入（2-3 天）
- [ ] 实现 MetricsCollector Python 包（无侵入模式）
- [ ] 配置训练启动脚本自动注入监控
- [ ] 将自定义指标暴露为 /metrics 端点
- [ ] 验证 Prometheus 能采集到 step_time / loss / lr 等

### Phase 3：告警与存储（1-2 天）
- [ ] 配置 Prometheus AlertManager
- [ ] 引入 Thanos 或 VictoriaMetrics 做长期存储
- [ ] 配置降采样 Recording Rules
- [ ] 配置飞书/钉钉/企业微信告警通知

### Phase 4：深度分析（3-5 天）
- [ ] 训练效率分析（计算/通信/IO 耗时分解）
- [ ] MFU 自动计算看板
- [ ] 历史训练任务对比分析
- [ ] 成本归属与分摊看板

---

## 技术选型对比

### 方案一：Prometheus + Grafana（推荐 ✅）

| 维度 | 评价 |
|------|------|
| 成熟度 | ⭐⭐⭐⭐⭐ 业界标准，社区生态丰富 |
| 工具链 | ⭐⭐⭐⭐⭐ dcgm-exporter、node_exporter 开箱即用 |
| 扩展性 | ⭐⭐⭐⭐ 支持 Federate + Thanos 横向扩展 |
| 框架无感 | ⭐⭐⭐⭐⭐ Prometheus client 接入，任何框架都可 |
| 性能开销 | ⭐⭐⭐⭐⭐ Agent < 1% CPU，对训练无影响 |
| 部署复杂度 | ⭐⭐⭐ Docker Compose 即可起步 |

### 方案二：OpenTelemetry（备选）

| 维度 | 评价 |
|------|------|
| 适合场景 | 已有 OTEL 基础设施的团队 |
| 优势 | Tracing + Metrics + Logs 三合一 |
| 劣势 | 生态成熟度不如 Prometheus，GPU 指标采集需额外开发 |
| 建议 | 可与 Prometheus 共存，但非必须 |

### 方案三：WandB / MLflow（补充）

| 维度 | 评价 |
|------|------|
| 定位 | 实验管理 + 训练指标追踪，而非实时系统监控 |
| 互补 | 与 Prometheus 配合使用：WandB 看 Loss/LR，Prometheus 看 GPU/网络/IO |
| 建议 | 保留作为训练指标实验追踪，系统监控走 Prometheus |

---

## 附录

### A. 部署快速启动

```yaml
# docker-compose.yml
version: '3.8'
services:
  prometheus:
    image: prom/prometheus:latest
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
      - prometheus_data:/prometheus
    ports:
      - "9090:9090"

  grafana:
    image: grafana/grafana:latest
    depends_on:
      - prometheus
    ports:
      - "3000:3000"

  dcgm-exporter:
    image: nvidia/dcgm-exporter:latest
    runtime: nvidia
    cap_add:
      - SYS_ADMIN
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
```

### B. 框架指标采集库设计

```python
# metrics_collector/__init__.py
# 最小侵入方案：通过环境变量注入，零代码修改

"""
使用方式：
  # 启动训练时：
  METRICS_PORT=9100 python train.py

框架会自动通过 import hook 注入监控：
  - 拦截 torch.cuda.synchronize()
  - 注册 torch.distributed.monitor
  - 暴露 /metrics 端口提供 Prometheus 格式数据
"""

# metrics_collector/metrics.py
from prometheus_client import start_http_server, Gauge, Counter, Histogram
import os

class TrainingMetrics:
    def __init__(self, port=9100):
        self.port = int(os.environ.get("METRICS_PORT", port))

        self.gpu_util = Gauge("gpu_utilization", "GPU util", ["gpu_id"])
        self.step_time = Gauge("train_step_time_ms", "Step time", ["rank"])
        self.loss = Gauge("train_loss", "Training loss", [])
        self.lr = Gauge("train_learning_rate", "Learning rate", [])
        self.tgs = Gauge("train_tokens_per_second", "TGS", [])
        self.mfu = Gauge("train_mfu", "Model FLOPS Utilization", [])

        start_http_server(self.port)
```

### C. 框架适配示例

#### Megatron-LM 配置

```bash
# 启动命令（无代码侵入）
export METRICS_PORT=9100
python -m metrics_collector.inject \
  torchrun --nproc_per_node=8 \
  pretrain_gpt.py \
  --tensor-model-parallel-size 4 \
  --pipeline-model-parallel-size 2 \
  --log-timers-to-tensorboard \
  --timing-log-level 0
```

#### DeepSpeed 配置

```json
// ds_config.json
{
  "monitor": {
    "tensorboard": {
      "enabled": true,
      "output_path": "logs/tensorboard",
      "job_name": "llama-13b"
    },
    "wandb": {
      "enabled": true,
      "project": "llama-training"
    }
  },
  "csv_monitor": {
    "enabled": true,
    "output_path": "logs/csv",
    "job_name": "llama-13b"
  }
}
```

#### PyTorch Lightning / HuggingFace Trainer

```python
# PyTorch Lightning Callback
from pytorch_lightning.callbacks import Callback

class MetricsExporterCallback(Callback):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        metrics_collector.record_step_time(
            trainer.accelerator.broadcast(float(outputs.get("step_time", 0)))
        )
```

### D. 参考项目

| 项目 | 用途 | 链接 |
|------|------|------|
| NVIDIA DCGM | GPU 指标采集 | https://developer.nvidia.com/dcgm |
| prometheus/node_exporter | 系统指标采集 | https://github.com/prometheus/node_exporter |
| NVIDIA/dcgm-exporter | DCGM → Prometheus 桥梁 | https://github.com/NVIDIA/dcgm-exporter |
| Grafana | 可视化仪表盘 | https://grafana.com |
| Thanos | Prometheus 长期存储 | https://thanos.io |
| VictoriaMetrics | Prometheus 兼容的时序数据库 | https://victoriametrics.com |
| wandb | 实验追踪 | https://wandb.ai |
