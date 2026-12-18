# Ye1 临床分析

[`0.2.3-python-dev`](skills/ye1-clinical-analysis-python/SKILL.md) · [`CC BY-NC 4.0`](LICENSING.md) · [源码](#source) · [更新](#changelog) · [反馈](https://github.com/Nzjye1/ye1-clinical-analysis-python/issues)

用本机 Python 读取 CSV 或 Excel，按研究设计完成统计分析。每次分析保留入组分母、缺失情况、模型参数、汇总结果和适用图件。可以从现有研究方案、工作表或返修提出的补分析开始。

[**安装**](#install) · [方法范围](#methods) · [结果文件](#results) · [相关 Skill](#related)

<a name="methods"></a>

## 内置分析方法

| 模块 | 方法和输出 |
| --- | --- |
| 描述与组间比较 | 总体和分组描述，双组 Welch t、Mann–Whitney，多组方差分析或 Kruskal–Wallis，分类变量卡方或 Fisher。报告每个变量的有效分母。 |
| 配对与重复测量 | 配对 t、Wilcoxon、Friedman。连续结局支持随机截距纵向模型，连续或二分类重复结局支持 GEE。 |
| 相关与诊断 | Pearson、Spearman、Shapiro 检验。二分类指标给出灵敏度、特异度和区间，连续评分支持 ROC、AUC 和按需 bootstrap。 |
| 回归与非线性 | 独立观察的 OLS 和二元 Logistic。支持预设调整变量、分类参照组和固定结点限制性立方样条（RCS）。 |
| 生存与竞争事件 | 右删失 Kaplan–Meier 和 Cox，按需执行比例风险检验。竞争事件可用 Aalen–Johansen 累积发生率或原因别 Cox，未内置 Fine–Gray。 |
| 倾向评分匹配 | 预设协变量和卡钳，按 1:1 不放回匹配。对照匹配前后标准化差异，按配对方式分析连续或二分类结局。 |
| 二分类预测 | L1、L2 或 Elastic Net Logistic，固定参数随机森林和直方图梯度提升。留出集评价包含 AUC、Brier、校准和可选决策曲线。 |
| 连续结局预测 | Ridge、Lasso、Elastic Net。留出集报告 RMSE、MAE 及适用的 R²。 |
| 中介与聚类 | 二元暴露、连续中介和连续结局的线性分解。探索性聚类支持 KMeans 和高斯混合模型。 |
| 样本量规划 | 根据给定假设估计均值或比例的精度，以及等组两均值或两比例比较所需的样本量。 |

更多参数见 [方法与估计条件](skills/ye1-clinical-analysis-python/references/methods.md) 和 [扩充方法的参数定义](skills/ye1-clinical-analysis-python/references/expanded.md)。Python 版和 [原版临床分析](https://github.com/Nzjye1/ye1-clinical-research-skill) 分别维护，方法范围有差异。

## 从研究表到模型

1. **明确分析单位**　核对患者与记录的关系、组别、参照组、结局编码、缺失规则及单位。生存分析还需确定随访起点、时间单位、事件与删失。
2. **建立工作副本**　保留原文件，移除指定身份列。`inspect` 读取列名和空白计数，特殊值是否代表缺失按实际字典确认。需删列的复杂工作簿含公式、合并单元格或图表时，先在本机整理成普通工作表。
3. **按预设方法计算**　Agent 在本地准备任务文件和参数，调用 `run` 执行。预测分析只在训练集拟合填补和标准化步骤，独立留出集用于内部评价。
4. **核对估计状态**　检查纳入人数、事件数和模型警告。完全分离、信息不足或不收敛导致模型无法估计时，保留已完成的描述结果并列出具体原因。

### 模型结果怎么复核

| 分析 | 复核依据 |
| --- | --- |
| [回归](skills/ye1-clinical-analysis-python/scripts/clinical_methods/association.py) | 对照参照组、完整病例数、结局事件和预设调整项，检查系数方向、区间和估计状态。 |
| [倾向评分匹配](skills/ye1-clinical-analysis-python/scripts/matching.py) | 在既定卡钳下进行不放回配对。匹配前后使用相同的标准化差异分母，比较协变量平衡，再按配对结构分析结局。 |
| [生存分析](skills/ye1-clinical-analysis-python/scripts/clinical_methods/survival.py) | 核对随访起点、风险集和事件定义。区分已执行的比例风险检验与残差趋势，标明竞争事件采用的估计方法。 |
| [预测模型](skills/ye1-clinical-analysis-python/scripts/clinical_methods/prediction.py) | 明确变量取得时间、训练集与留出集的用途，分别报告区分度与校准结果。留出集评价属于内部验证。 |

[方法说明](skills/ye1-clinical-analysis-python/references/methods.md) 列出适用数据、估计条件和限制。模型无法估计时保留能核实的描述结果及原因，避免用空白单元格表达无效应。

<a name="results"></a>

## 结果文件

| 文件 | 用途 |
| --- | --- |
| `results.xlsx` | 供研究者复核分母、分组、效应估计和区间的汇总表。 |
| `report.json` | 供后续程序读取本次分析的汇总和执行状态。 |
| `forest.png`、`survival.png`、`roc.png` | 对应方法产生有效结果时导出森林图、生存曲线或 ROC 图。 |
| `private/` | 保存匹配编号或本地模型等受限内容，仅留在数据所在电脑。 |

每次运行写入独立目录。复核时将任务参数、数据版本、实际依赖版本与输出一起保留。患者明细、身份对应表、逐人预测及私有日志不进入对话或远程服务。

<a name="install"></a>

## 安装

### 方式一 · 执行命令

```bash
npx skills add Nzjye1/ye1-clinical-analysis-python
```

### 方式二 · 直接交给 Agent

```text
请安装这个 Skill https://github.com/Nzjye1/ye1-clinical-analysis-python
```

命令行需要 [Node.js 22.20.0 或更高版本](https://github.com/vercel-labs/skills#readme)。交给 Agent 时，需要它能访问 GitHub 并导入 Skill。[指定 Agent](https://github.com/Nzjye1/ye1-clinical-article-assistant#agents) · [检查与更新](https://github.com/Nzjye1/ye1-clinical-article-assistant#manage)

<details>
<summary>手动导入</summary>

[下载通用 ZIP](https://raw.githubusercontent.com/Nzjye1/ye1-clinical-analysis-python/main/downloads/ye1-clinical-analysis-python-skill.zip)，解压后导入完整的 `ye1-clinical-analysis-python` 文件夹。

</details>

## 本地运行

Agent 需要在数据所在电脑执行 Python 并读写文件。优先使用 CPython 3.13，也可复用已验证兼容的 3.12 环境。仓库提供 [依赖清单](skills/ye1-clinical-analysis-python/requirements.txt)、[自检脚本](skills/ye1-clinical-analysis-python/scripts/selfcheck.py) 和 [本地任务格式](skills/ye1-clinical-analysis-python/references/execution.md)。

[主程序](skills/ye1-clinical-analysis-python/scripts/clinical.py) 提供 `doctor`、`prepare`、`inspect`、`run` 和 `plan`。Agent 负责准备本地参数，研究者只需提供数据位置、方案及已知字段含义。样本量规划可直接使用 `plan`，无需患者明细。

<a name="related"></a>

## 相关 Skill

| 项目 | 可接续的工作 |
| --- | --- |
| [Ye1 临床医学数据整理](https://github.com/Nzjye1/ye1-clinical-data-organizing) | 按分析单位和时间窗把多表资料整理为可用工作表。 |
| [Ye1 医学科研图片美化与组图](https://github.com/Nzjye1/ye1-medical-research-figure) | 读取汇总结果，生成或重新排版论文图件。 |
| [Ye1 医学论文写作](https://github.com/Nzjye1/ye1-paper-writing) | 依据本次实际方法、分析人群和汇总表撰写方法与结果。 |
| [Ye1 医学论文返修](https://github.com/Nzjye1/ye1-paper-revision) | 将新增计算、图表和限制带回对应的审稿意见。 |

[临床文章助手 · 全部 15 项](https://github.com/Nzjye1/ye1-clinical-article-assistant#tools) · [安装与更新](https://github.com/Nzjye1/ye1-clinical-article-assistant#install)

<a name="source"></a>

## 仓库目录

[指引与工具](https://github.com/Nzjye1/ye1-clinical-analysis-python/tree/main/skills/ye1-clinical-analysis-python)位于 `skills/ye1-clinical-analysis-python/`。

- [`SKILL.md`](skills/ye1-clinical-analysis-python/SKILL.md)　分析单位、方法适用性与结果解释。
- [`scripts/clinical.py`](skills/ye1-clinical-analysis-python/scripts/clinical.py)　运行环境检查、数据准备、字段检查、统计执行与样本量规划。
- [`scripts/local_data.py`](skills/ye1-clinical-analysis-python/scripts/local_data.py)　本机工作副本、字段与空白值检查。
- [`scripts/clinical_methods`](https://github.com/Nzjye1/ye1-clinical-analysis-python/tree/main/skills/ye1-clinical-analysis-python/scripts/clinical_methods)　回归、预测、生存及资源检查模块。
- [`scripts/output.py`](skills/ye1-clinical-analysis-python/scripts/output.py)　生成可供核对的汇总结果。
- [`references/execution.md`](skills/ye1-clinical-analysis-python/references/execution.md)　本地输入约定、任务参数和返回状态。

<a name="changelog"></a>

## 更新记录

- [2026-11-11](https://github.com/Nzjye1/ye1-clinical-analysis-python/commit/d6e2ed4938e7f8756f386144594fec89a9240609)　为 SkillHub 导入保留完整的许可文本。
- [2026-11-05](https://github.com/Nzjye1/ye1-clinical-analysis-python/commit/6245bee3421c01318505b7acb1c72f1923e27a68)　发布临床文章系列的独立 Skill。

[查看完整提交记录](https://github.com/Nzjye1/ye1-clinical-analysis-python/commits/main/)

## 许可

Ye1 有权授权的自有内容采用 [CC BY-NC 4.0](LICENSE)（署名、非商业性使用）。第三方材料保留原许可，历史 MIT 授权继续有效。详见[许可说明](LICENSING.md)。

反馈请附系统、Agent、版本和脱敏后的问题描述。请勿提交患者记录、未公开稿件、账号信息或原始日志。

[查看仓库](https://github.com/Nzjye1/ye1-clinical-analysis-python/tree/main) · [浏览 Issues](https://github.com/Nzjye1/ye1-clinical-analysis-python/issues) · [报告问题或建议功能](https://github.com/Nzjye1/ye1-clinical-analysis-python/issues/new) · [Ye1 主页](https://github.com/Nzjye1/Nzjye1)
