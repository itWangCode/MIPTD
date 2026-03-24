# MIPTD – Multi-source Integrative Progressive Target Discovery Framework

> **版本**: 1.0 | **语言**: Python 3.10+ / R 4.3+ | **许可**: MIT

## 项目概述

MIPTD 是一套面向小分子化合物靶点发现的开源科研框架，也是反向靶点到化合物、疾病到靶点网络、ADMET过滤的架构。以单个化合物的 CAS 号为起点，整合八个外部靶点数据库、功能富集分析与图神经网络排序模型，构建出从"化合物身份解析 → 候选靶点收集 → 生物学解释 → 优先级排序"的完整分析链路。

```
CAS号
  │
  ▼
[Stage 1] 化合物身份解析
  PubChem PUG REST → CID / SMILES / InChIKey / 分子描述符
  UniChem → ChEMBL / DrugBank 交叉ID
  │
  ▼
[Stage 2] 多源靶点收集（8个数据库）
  SwissTargetPrediction | SEA | ChEMBL | PubChem BioAssay
  STITCH | BindingDB | PPB2 | DrugBank
  ↓ 每源独立断点续传
  合并 → 复合评分 composite_score
  │
  ▼
[Stage 3] 生物学解释
  3A. Venn / UpSet 交集可视化 (R/ggvenn)
  3B. GO富集 BP/MF/CC (R/clusterProfiler)
  3C. KEGG通路富集 (R/clusterProfiler)
  3D. 疾病关键词过滤
  │
  ▼
[Stage 4] Chemprop D-MPNN 深度学习排序
  ChEMBL训练数据 → 多任务D-MPNN → P(active|mol,target)
  final_score = 0.5·P_chemprop + 0.3·composite + 0.2·disease_relevance
  │
  ▼
[Stage 5] 结果输出
  ranked_targets.csv | run_report.md/html
  4张可视化图 (histogram / lollipop / network / radar)
```

---

## 文件结构

```
MIPTD/
├── config.py              # 全局配置、检查点管理器、HTTP工具
├── stage1_compound.py     # 化合物身份解析
├── stage2_targets.py      # 多源靶点收集（8个来源）
├── stage3_enrichment.py   # GO/KEGG富集 + 疾病过滤（调用R）
├── stage4_ranking.py      # Chemprop D-MPNN训练与预测
├── stage5_report.py       # 结果导出与可视化
├── main.py                # 主流程编排（CLI）
├── requirements.txt       # Python依赖
├── install_r_deps.R       # R包安装脚本
├── outputs/               # 每次运行的输出目录
├── checkpoints/           # 断点续传JSON文件
├── logs/                  # 日志文件
├── models/                # Chemprop模型权重
└── data/training/         # 训练数据CSV
```

---

## 快速开始

### 1. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

### 2. 安装 R 依赖（GO/KEGG分析必须）

```bash
Rscript install_r_deps.R
```

### 3. 运行分析

```bash
# 基本用法（咖啡因 CAS: 58-08-2）
python main.py --cas 58-08-2

# 指定疾病关键词
python main.py --cas 58-08-2 --disease cancer tumor inflammation

# 仅查询部分数据源（加速）
python main.py --cas 58-08-2 --sources chembl pubchem_bioassay stitch

# 断点续传（网络中断后继续）
python main.py --cas 58-08-2 --resume

# 重置某一阶段并续传
python main.py --cas 58-08-2 --resume --reset-stage stage4_model_trained

# 批量运行（代码调用）
from main import run_batch
run_batch(["58-08-2", "50-23-7", "439-14-5"])
```

## 算法细节

### Stage 1: 化合物身份解析

**PubChem PUG REST API** 两步策略：

1. `/compound/name/{CAS}/cids/JSON` → CID（名称查询）  
2. `/compound/xref/RN/{CAS}/cids/JSON` → CID（注册号精确查询）

**分子描述符**（单次API调用获取）：
- SMILES (isomeric / canonical)
- InChI / InChIKey
- MW, XLogP, HBD, HBA, TPSA, RotatableBonds

**Lipinski RO5 评估**：
- MW ≤ 500 Da
- XLogP ≤ 5
- HBD ≤ 5，HBA ≤ 10
- 最多允许1项违规（Lipinski original rule）

**UniChem 交叉引用**：通过 InChIKey 获取 ChEMBL ID / DrugBank ID 等。

### Stage 2: 多源靶点收集

| 来源 | 方法 | 输出 |
|------|------|------|
| **SwissTargetPrediction** | 2D+3D相似性机器学习 | 靶点概率 P∈[0,1] |
| **SEA** | ECFP Tanimoto相似性集合富集 | p值 |
| **ChEMBL** | 实验生物活性（pChEMBL≥6） | pChEMBL值 |
| **PubChem BioAssay** | HTS筛选活性记录 | Active/Inactive |
| **STITCH** | 化学-蛋白质相互作用网络 | 综合评分(0-1000) |
| **BindingDB** | 结合亲和力（Ki/IC50≤1μM） | 结合亲和力 |
| **PPB2** | 随机森林多靶点谱 | 概率 |
| **DrugBank** | 上市药物-靶点注释 | 二值 |

**合并策略（复合评分）**：

```
source_fraction = source_count / total_sources
composite_score = 0.5 × source_fraction + 0.5 × max_score
```

### Stage 3: 富集分析与疾病过滤

**GO富集**（R/clusterProfiler）：
- SYMBOL → ENTREZID（bitr转换）
- enrichGO: p < 0.05, q < 0.20, minGSSize=5
- 输出：dotplot, emapplot（语义相似性网络）

**KEGG通路富集**：
- enrichKEGG: organism="hsa"
- 输出：dotplot, cnetplot（基因-通路关联图）

**疾病关键词过滤**：
- 扫描GO/KEGG结果的 Description 字段
- 匹配任意关键词的term → 收集对应基因
- disease_relevance = 匹配term数量

### Stage 4: Chemprop D-MPNN

**D-MPNN 消息传递机制**：

```
原子特征 h_v^(0) ← atom_features (原子序数,电荷,芳香性,…)
键特征   h_vw    ← bond_features  (键类型,共轭,成环,…)

# depth D 次迭代：
m_vw^(t) = Σ_{u∈N(v)\{w}} h_uw^(t-1)   # 收集邻居消息（排除回路键）
h_vw^(t) = ReLU( W_m · [h_vw, m_vw^(t)] )  # 更新边嵌入

# Readout：
h_mol = mean( Σ_v ( h_v^(0) + Σ_w h_vw^(D) ) )

# 前馈网络输出：
ŷ_target = Sigmoid( FFN( h_mol ) )
```

**训练数据**：从 ChEMBL 按基因符号抓取实验活性数据
- 正样本(label=1): pChEMBL ≥ 6 (IC50 ≤ 1μM)
- 负样本(label=0): pChEMBL < 6

**多任务训练**：所有候选靶点共享同一个分子表征层，各靶点独立预测头（减少数据稀疏性影响）

**最终评分**：

```
final_score = 0.50 × P_chemprop    # D-MPNN预测概率
            + 0.30 × composite     # 多源整合评分
            + 0.20 × disease_norm  # 疾病相关性
```

## 断点续传机制

每个阶段完成后，结果写入 `checkpoints/<run_id>.json`：

```json
{
  "stage1_compound":        { "cas": "58-08-2", "cid": 2519, … },
  "stage2_swisstargetprediction": [ … ],
  "stage2_chembl":          [ … ],
  "stage2_merged":          [ … ],
  "stage3_enrichment":      { "go_csv": "…", … },
  "stage4_ranked":          [ … ],
  "_ts_stage1_compound":    "2025-01-01T12:00:00"
}
```

文件写入使用原子替换（write to `.tmp` → `rename`），防止断电损坏。

## 输出文件

| 文件 | 说明 |
|------|------|
| `ranked_targets.csv` | 最终排序靶点表（含所有评分维度） |
| `top_targets_summary.json` | Top-20靶点JSON摘要 |
| `run_report.md / .html` | 完整分析报告 |
| `score_distribution.png` | 评分分布直方图 |
| `lollipop_rank.png` | Top-30靶点棒棒糖图 |
| `network_plot.png` | 靶点-来源二分图网络 |
| `target_radar.png` | Top-10多维雷达图 |
| `venn_diagram.png` | 来源交集Venn图 |
| `upset_plot.png` | 来源交集UpSet图 |
| `go_enrichment.csv` | GO富集结果表 |
| `kegg_enrichment.csv` | KEGG通路结果表 |
| `go_dotplot.png` | GO富集点图 |
| `kegg_dotplot.png` | KEGG富集点图 |
| `source_heatmap.png` | 靶点×来源热图 |

## 注意事项

1. **网络**: 请在可访问国际学术数据库的网络环境下运行
2. **速率限制**: 已内置礼貌性暂停（1.5s/请求），无需额外配置
3. **Chemprop**: 若无GPU，训练时间约30-120分钟（取决于靶点数量）
4. **R依赖**: Stage 3 GO/KEGG分析需要R环境，跳过方法：`--skip-stage stage3`
5. **DrugBank**: 仅抓取公开可访问内容，完整数据需申请API密钥

## 引用

如果您在科研中使用 MIPTD，请引用：

```
MIPTD: Multi-source Integrative Progressive Target Discovery Framework
[Your Name et al., Year]
```

相关工具引用：
- Chemprop: Yang et al. (2019) J. Chem. Inf. Model.
- clusterProfiler: Wu et al. (2021) Innovation
- SwissTargetPrediction: Daina et al. (2019) Nucleic Acids Res.
- SEA: Keiser et al. (2007) Nature





## 项目结构（10个文件，模块化）

| 文件                   | 职责                         | 核心技术                                                     |
| ---------------------- | ---------------------------- | ------------------------------------------------------------ |
| `config.py`            | 全局配置、断点续传、HTTP工具 | `CheckpointManager`（原子写入）、`build_session`（指数退避） |
| `stage1_compound.py`   | CAS→化合物身份解析           | PubChem PUG REST 双策略 + UniChem 交叉引用 + Lipinski RO5    |
| `stage2_targets.py`    | 8源靶点收集 + 合并           | 8个独立函数、per-source断点、`composite_score`公式           |
| `stage3_enrichment.py` | GO/KEGG富集 + 疾病过滤       | R子进程调用 clusterProfiler、ggvenn、ComplexHeatmap          |
| `stage4_ranking.py`    | D-MPNN深度学习排序           | Chemprop多任务训练 + 三项加权 `final_score`                  |
| `stage5_report.py`     | 报告生成 + 4张图表           | matplotlib (直方图/棒棒糖/网络/雷达) + Markdown/HTML         |
| `main.py`              | 流程编排 + CLI               | argparse，5阶段串联，`--resume`/`--reset-stage`/`--skip-stage` |
| `requirements.txt`     | Python依赖                   | —                                                            |
| `install_r_deps.R`     | R包一键安装                  | CRAN + Bioconductor                                          |
| `README.md`            | 完整科研文档                 | 算法公式、使用说明、引用格式                                 |

## 三个关键设计

**断点续传**：每个数据源查询完成后立即写入 `checkpoints/<run_id>.json`，网络中断后 `--resume` 直接跳过已完成来源，Stage 2 的8个来源互相独立，任意一个失败不影响其他。

**D-MPNN 评分公式**：

```
final_score = 0.50 × P_chemprop   ← 分子图神经网络预测概率
            + 0.30 × composite    ← 多源整合（来源覆盖度 + 最高置信度）
            + 0.20 × disease_norm ← GO/KEGG疾病相关term数量归一化
```

Chemprop不可用时自动降级为 fallback_score（pChEMBL + composite + disease）。

**快速运行命令**：

```bash
pip install -r requirements.txt
Rscript install_r_deps.R
python main.py --cas 58-08-2 --disease cancer inflammation --resume
```

## 反向靶点到化合物、疾病到靶点网络、ADMET过滤。这是标准药物发现流程：

### `module_a_reverse.py` — 反向发现引擎

**靶点 → 化合物**（3源并联）

```
ChEMBL REST     : /activity?target_gene_symbol=EGFR  (全量翻页)
BindingDB REST  : /getLigandsByGene?gene=EGFR        (Ki/IC50 ≤ 10μM)
Open Targets GraphQL : Ensembl ID → known drugs
```

**疾病 → 核心靶点**（PageRank 算法）

```
Open Targets : disease search → EFO ID → association scores
DisGeNET REST : gene-disease evidence scores
↓ 合并去重
STRING PPI    : /network → 蛋白质相互作用网络
↓ PageRank (α=0.85, weighted edges)
final_score = 0.5 × disease_score_norm + 0.5 × pagerank_norm
→ Top-30 core targets
```

------

### `module_b_filter.py` — ADMET/QED/PAINS 过滤器（全部本地 RDKit）

| 过滤层             | 算法                            | 标准                          |
| ------------------ | ------------------------------- | ----------------------------- |
| **PAINS**          | RDKit FilterCatalog PAINS_A/B/C | ~480个泛筛干扰结构 → 硬拒     |
| **Brenk**          | RDKit FilterCatalog BRENK       | ~105不需要子结构 → 软标记     |
| **自定义活性基团** | 17条 SMARTS                     | 醛/环氧/叠氮/醌/硫醇等 → 硬拒 |
| **Lipinski RO5**   | MW≤500, logP≤5, HBD≤5, HBA≤10   | 最多1项违规                   |
| **Veber**          | RotBonds≤10, TPSA≤140 Å²        | 口服生物利用度                |
| **Pfizer 3/75**    | logP>3 AND TPSA<75              | hERG毒性风险标记              |
| **QED**            | Bickerton 2012                  | ≥0.40 通过（≥0.30 软通过）    |
| **ADMET 代理**     | 规则推断                        | 吸收/BBB/CYP3A4/肾排/致突变性 |

**化合物最终评分**：

```
final_score = 0.35×QED + 0.25×pChEMBL_norm + 0.20×(1-TPSA/140)
            + 0.10×FSp3 + 0.10×RO5_compliance
```

------

### `module_c_figures.py` — 8张出版级图表

全部使用 **Times New Roman**（服务器降级为 Liberation Serif）+ **Malacard 色系** + **Nature单/双栏**尺寸（88/180mm）

| 图   | 内容                                                         | 格式 |
| ---- | ------------------------------------------------------------ | ---- |
| C1   | 疾病-靶点网络（SpringLayout，节点大小=关联分，颜色=PageRank） | PDF  |
| C2   | ADMET 雷达图（Top-10化合物，8个轴）                          | PDF  |
| C3   | QED分布小提琴+散点图（按靶点分组）                           | PDF  |
| C4   | pChEMBL vs MW气泡图（气泡=QED，形状=ADMET pass/fail）        | PDF  |
| C5   | 过滤结果堆叠柱+饼图                                          | PDF  |
| C6   | ADMET属性热图（层次聚类，渐变色：深红→米白→森林绿）          | PDF  |
| C7   | 核心靶点双轴横条图（疾病分+PageRank）                        | PDF  |
| C8   | **Nature 2×2 综合摘要图**                                    | PDF  |

------

### `run.py` — 统一入口（3种模式）

```bash
# 模式1：CAS → 靶点（原始流程）
python run.py --mode cas --cas 58-08-2 --disease cancer

# 模式2：靶点 → 化合物 + ADMET + 图表
python run.py --mode target --gene EGFR --gene BRAF --disease cancer

# 模式3：疾病全自动（完整链路）
python run.py --mode disease --disease "breast cancer" --max-targets 30
```
