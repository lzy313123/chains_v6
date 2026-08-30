# Learning Production Functions for Supply Chain Networks with Graph Neural Networks

> **扩展版代码库** — 在原 AAAI 2025 论文代码基础上增加了 RoleMemory、真实世界数据集支持等新特性。

## 原论文

本仓库基于 AAAI 2025 (AI for Social Impact Track, oral) 论文 *"Learning Production Functions for Supply Chains with Graph Neural Networks"* (Chang et al., 2025)。原论文代码在此 [paper](https://arxiv.org/abs/2407.18772) 的基础上扩展了 [TGB](https://github.com/shenyangHuang/TGB) 和 [TGB_Baselines](https://github.com/fpour/TGB_Baselines) 仓库。

### 引用原论文
```bibtex
@inproceedings{chang2025supplychain,
  author  = {Serina Chang and Zhiyin Lin and Benjamin Yan and Swapnil Bembde and Qi Xiu and Chi Heem Wong and Yu Qin and Frank Kloster and Alex Luo and Raj Palleti and Jure Leskovec},
  title   = {Learning Production Functions for Supply Chains with Graph Neural Networks},
  booktitle = {Proceedings of the 39th Annual AAAI Conference on Artificial Intelligence},
  year    = {2025},
}
```

---

## 扩展功能

### 1. Role-aware Dual Memory (RoleMemory)

在 TGNPL 基础上增加角色感知的双记忆增强模块（位于 `TGB/modules/role_memory.py`），灵感来源于 TIGER 的双记忆思想，但适配到供应链超边链路预测场景。该模块**不替换**原有的 TGNPLMemory，而是维护一个辅助的角色感知记忆，记录以下历史供应链关系：

- (src, dst, prod)
- (src, dst)
- (src, prod)
- (dst, prod)

在 Decoder 前增强 z_src、z_dst、z_prod 的表示，仅影响链路预测。

支持的 decoder 架构：`mlp`（默认）、`role_aware`、`role_gated`。

### 2. ProductAware 消息函数

新增 `--message_name product_aware` 选项，使用产品感知的消息聚合函数（`TGB/modules/msg_func.py`），替代默认的 `tgnpl` 消息传递方式。

### 3. Inventory Module（原论文功能）

供应链库存模块，学习生产函数来约束注意力权重。支持参数：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--use_inventory` | 启用库存模块 | False |
| `--inv_loss_weight` | 库存损失权重 | 0.001 |
| `--debt_penalty` | 债务惩罚系数 | 5.0 |
| `--consumption_reward` | 消费奖励系数 | 4.0 |
| `--adjust_penalty` | 调整惩罚系数 | 4.0 |
| `--fix_inventory` | 固定库存模块不更新 | False |
| `--prod_graph` | 生产函数图路径 | None |

### 4. 完整新增 CLI 参数

```
# RoleMemory 参数
--use_role_memory          启用角色感知双记忆
--role_mem_dim             隐藏维度（默认=emb_dim）
--role_mem_alpha           EMA 更新因子（默认=0.9）
--role_mem_tau             指数衰减因子（默认=10.0）
--role_mem_dropout         丢弃率（默认=0.1）
--role_mem_scale           初始残差缩放（默认=0.1）
--decoder_name             decoder 架构（mlp/role_aware/role_gated）
--decoder_hidden_dim       decoder 隐藏维度
--decoder_dropout          decoder 丢弃率

# 消息函数
--message_name             消息函数（tgnpl / product_aware）

# 图混合器（GraphMixer）
--num_layers               层数（默认=2）
--dropout                  丢弃率（默认=0.1）
--time_gap                 时间间隔（默认=10）
--node_features_dim        节点特征维度（默认=10）
```

---

## 数据集

### 原论文数据集
- **SEM**: 半导体行业供应链数据（真实，未公开）
- **Tesla**: 特斯拉供应链数据（真实，未公开）
- **SS-std**: SupplySim 标准场景（合成，已发布）
- **SS-shocks**: 供应冲击场景（合成，已发布）
- **SS-missing**: 交易缺失场景（合成，已发布）

### 新增：ImportYeti 真实世界数据集

基于 ImportYeti（美国海关提单数据）构建的中国电池企业出口美国真实交易记录。

- **225 条真实交易**，5 家中国供应商 → 53 家美国采购商
- 产品：锂电池（HS 850760）、汽车零部件（HS 870899）、铅酸电池（HS 850710）
- 时间跨度：2016-11 ~ 2026-07
- 供应商：CATL（宁德时代）、BYD（比亚迪）、EVE Energy（亿纬锂能）、CALB（中创新航）、Camel Group（骆驼集团）
- 数据集名：`tgbl-hypergraph_importyeti`
- 位置：`TGB/tgb/datasets/tgbl_hypergraph_importyeti/`

---

## 安装

```bash
pip install -r requirements.txt
pip install -e ./TGB/
```

---

## 运行实验

### 基础 SC-TGN
```bash
cd TGB/examples/linkproppred/general/
python model_experiments.py \
  --dataset tgbl-hypergraph_synthetic_shocks \
  --model tgnpl --memory_name tgnpl --emb_name attn \
  --train_with_fixed_samples \
  --num_run 3 --num_epoch 100 --bs 100 --lr 1e-4
```

### 带库存模块的 SC-TGN（基线）
```bash
python model_experiments.py \
  --dataset tgbl-hypergraph_synthetic_shocks \
  --model tgnpl --memory_name tgnpl --emb_name attn \
  --use_inventory --train_with_fixed_samples \
  --debt_penalty 5 --consumption_reward 4 --adjust_penalty 4 \
  --num_run 3 --num_epoch 100 --bs 100 --lr 1e-4
```

### B+消息（ProductAware）
```bash
python model_experiments.py \
  --dataset tgbl-hypergraph_synthetic_shocks \
  --model tgnpl --memory_name tgnpl --emb_name attn \
  --message_name product_aware \
  --use_inventory --train_with_fixed_samples \
  --debt_penalty 5 --consumption_reward 4 --adjust_penalty 4 \
  --num_run 3 --num_epoch 100 --bs 100 --lr 1e-4
```

### B+消息+RoleMemory
```bash
python model_experiments.py \
  --dataset tgbl-hypergraph_synthetic_shocks \
  --model tgnpl --memory_name tgnpl --emb_name attn \
  --message_name product_aware \
  --use_role_memory --role_mem_alpha 0.9 --role_mem_tau 10.0 \
  --role_mem_dropout 0.1 --role_mem_scale 0.05 \
  --use_inventory --train_with_fixed_samples \
  --debt_penalty 5 --consumption_reward 4 --adjust_penalty 4 \
  --num_run 3 --num_epoch 100 --bs 100 --lr 1e-4
```

### 使用 ImportYeti 真实数据集
将上述命令中的 `--dataset` 改为 `tgbl-hypergraph_importyeti` 即可。

### SC-GraphMixer
```bash
python model_experiments.py \
  --dataset tgbl-hypergraph_synthetic_shocks \
  --model graphmixer --use_inventory \
  --num_neighbors 10 --time_gap 10 --num_layers 2 --dropout 0.1 \
  --train_with_fixed_samples \
  --num_run 3 --num_epoch 100 --bs 100 --lr 1e-4
```

### Edgebank 基线
```bash
python test_hyper_edgebank.py
```

---

## 实验记录

### 消融实验结果（Synthetic Shocks 数据集）

| 实验 | 配置 | dim | Mean MRR | vs B基线 |
|:----|:----|:--:|:-------:|:--------:|
| B_original | B(mlp+tgnpl) | 100 | 0.3412 | 基线 |
| B_corrected | B(mlp+tgnpl) | 500 | 0.4296 | +25.9% |
| old_msg | B+Msg(mlp+PA) | 500 | 0.4410 | +29.2% |
| old_role | B+Msg+RoleMem | 100 | 0.4488 | +31.5% |
| **v2_role** | **B+Msg+RoleMem** | **100** | **0.4993** | **+46.3%** |
| rolemem_only | B+RoleMem(only) | 100 | 0.4931 | +44.5% |

**关键发现**：
- RoleMemory 是核心提升来源（v2_role 0.4993 ≈ rolemem_only 0.4931 >> v2_msg 0.3134）
- v2_role 方差最小（std=0.0042），role_mem_scale=0.05 比 0.1 更稳定
- 消息模块（ProductAware）的贡献主要来自 adj=4（多邻居采样），而非消息函数本身

### 完整模型对比结果

| 实验 | shocks | missing | std |
|:---|---:|:---:|:---:|
| **SC-TGN + Inventory** (baseline) | 3 runs **0.430** | 3 runs **0.368** | 3 runs **0.382** |
| **SC-TGN + Inventory + RDM** | — | 4 runs **0.499** | 5 runs **0.541** 🏆 |
| **SC-TGN + Inventory + RDM + TSC** | 3 runs **0.504** | 3 runs **0.501** | 3 runs **0.536** |
| **SC-GraphMixer + Inventory** | 3 runs 0.346 | 3 runs 0.350 | 3 runs 0.384 |
| **Static Memory** | 3 runs 0.409 | 3 runs 0.442 | 3 runs 0.440 |

---

## 文件结构

```
supply-chains-tgb/
├── README.md                       # 本文件
├── requirements.txt
├── synthetic_data/                 # 合成数据集生成脚本
├── register_data/                  # 数据预处理 & 超图注册
│   ├── preprocess_tesla.py
│   ├── preprocess_sem.py
│   └── register_hypergraph.py      # 超图注册（已修复 Windows 多进程）
├── TGB/
│   ├── examples/linkproppred/general/
│   │   ├── model_experiments.py    # 主实验脚本（已扩展）
│   │   ├── test_hyper_edgebank.py  # Edgebank 基线
│   │   └── visualize_results.py    # 实验结果可视化
│   ├── modules/
│   │   ├── memory_module.py        # TGNPL 记忆模块
│   │   ├── role_memory.py          # ★ 新增：RoleMemory 增强模块
│   │   ├── msg_func.py             # ★ 扩展：消息函数（ProductAware）
│   │   ├── msg_agg.py              # 消息聚合
│   │   ├── decoder.py              # 解码器
│   │   ├── inventory_module.py     # 库存模块
│   │   ├── emb_module.py           # 嵌入模块
│   │   ├── graphmixer.py           # GraphMixer 模型
│   │   ├── neighbor_loader.py      # 邻居采样
│   │   ├── synthetic_data.py       # SupplySim 合成数据生成器
│   │   └── prod_learning.py        # 生产函数学习
│   └── tgb/datasets/
│       ├── tgbl_hypergraph_synthetic_shocks/   # 合成 shocks 数据集
│       ├── tgbl_hypergraph_synthetic_missing/  # 合成 missing 数据集
│       ├── tgbl_hypergraph_synthetic_std/      # 合成 std 数据集
│       └── tgbl_hypergraph_importyeti/         # ★ 新增：ImportYeti 真实数据集
├── 真实数据/                       # ★ 新增：ImportYeti 原始数据 & 构建脚本
│   ├── importyeti_transactions.csv
│   ├── importyeti_transactions_raw.csv
│   └── importyeti_data/bol_records.csv
└── experiment_viz/                 # ★ 新增：实验结果可视化图表
```

---

## 数据预处理流程

### 合成数据
SupplySim 在 `./TGB/modules/synthetic_data.py` 中实现，可生成静态图、外生供给/需求计划和时变交易。详见论文 Section 3.2 和 Appendix B.2。

### 真实数据（含 ImportYeti）
1. 将原始 CSV 文件放入 `./TGB/tgb/datasets/{DATASET_NAME}/`
2. 运行预处理脚本：`python ./register_data/preprocess_{DATASET_NAME}.py --ARGS`
3. 注册超图：`python ./register_data/register_hypergraph.py --ARGS`
4. 生成 edgelist、负采样 train/val/test 拆分和元数据

### ImportYeti 数据构建流程
```
ImportYeti搜索 → Playwright提取BOL → importyeti_transactions_raw.csv 
  → 预处理聚合 → importyeti_transactions.csv
  → register_hypergraph.py → TGB格式数据集
```

---

## 实验环境

实验在以下环境下运行：
- **服务器**: AutoDL (2×RTX3090)
- **实验期间**: 2026-07-14 ~ 2026-07-16
- 全部实验已完成并关机

---

## 注意事项
- `register_hypergraph.py` 在 Windows 上 multiprocessing 有问题，已修复为顺序处理
- 每个 ImportYeti 供应商只显示最近 ~50 条 BOL
- ImportYeti 数据仅包含美国进口海运数据，不包含中国出口数据
- 数据集规模较小（225 条交易，3 种产品），建议后续补充中国海关数据库（CCD/国贸通）或 GSCIP 项目数据
