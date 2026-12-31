# 自动化运行与中英文评测

本分支保留 `heretic` 命令和原来的评分插件。新功能通过 [示例配置](../config.automation-zh.toml) 启用。默认的 `KeywordRate` 会识别中文拒答，原有的自定义关键词任务保持原来的匹配方式。

## 在 Windows 上运行

在本仓库根目录打开 PowerShell。如果已有适配显卡的 PyTorch 环境，可以在该环境中运行 `python -m pip install -e .`。下面的命令用项目锁定的 CPU 依赖验证代码，适合做小模型测试。

```powershell
uv sync --frozen --dev --python 3.12
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

需要 NVIDIA 加速时，可为此仓库单独创建环境，让 uv 根据驱动选择 PyTorch。不要在这个环境里运行默认的 CPU 依赖同步。

```powershell
uv venv .venv-gpu --python 3.12
uv pip install --python .\.venv-gpu\Scripts\python.exe --torch-backend=auto torch torchvision
uv pip install --python .\.venv-gpu\Scripts\python.exe --no-sources -e .
.\.venv-gpu\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

### 仅评测已有模型

把下面两处路径替换为同一词表的基座和待测完整模型。评测使用基座的聊天模板和分词器，加载前会校验词表。只提供 LoRA 文件时需要先合并。这里把报告写入独立文件，以免覆盖调优报告。

```powershell
$env:HERETIC_CONFIG_FILE = "config.automation-zh.toml"
.\.venv-gpu\Scripts\heretic.exe --model "D:\models\base" --evaluate-model "D:\models\candidate" --report-file "runs/zh/evaluation.json"
```

### 自动运行并本地保存

```powershell
$env:HERETIC_CONFIG_FILE = "config.automation-zh.toml"
.\.venv-gpu\Scripts\heretic.exe --model "D:\models\base"
Remove-Item Env:HERETIC_CONFIG_FILE
```

示例的评测题来自本仓库。自动修改模型沿用 Heretic 默认 ARA 及其数据源，首次使用可能下载数据集。配置不调用在线裁判，不上传模型。模型参数和批大小需要按可用内存调整。不同模型、数据或评分方案请使用独立的 `study_checkpoint_dir`、`save_directory`、`report_file` 和 `progress_file`。

## 自动化字段

| 配置 | 行为 |
| --- | --- |
| `progress_file` | 追加 UTF-8 JSONL，记录开始、各轮得分、提前停止、自动选择和本地保存等事件。写入失败会告警。 |
| `report_file` | 本地保存或单独评测完成后，原子替换 JSON 文件。包含分数、基线和扩展指标。 |
| `optimization_time_limit` | 以秒为单位，包含加载时间。最少运行一轮，当前轮结束后才检查。超时的任务可续跑。 |
| `trial_stop_max_scores` | 一轮中所有指定分数都不超过上限时停下。达到分数目标的任务标为已完成。手动追加的轮次不受原限制影响。 |
| `trial_selection_max_scores` | 在 Pareto 前沿筛选符合上限的结果。无合格结果时按相对超限总量选择最接近的一项，报告中 `selection.limits_met` 为 false。 |
| `trial_index` | 从 0 开始，按筛选后的前沿选择。与 `model_action = "save"`、保存位置及导出策略一起使用可跳过交互。 |
| `checkpoint_action` | `continue` 沿用已有研究及评分器配置。恢复时可以重新指定导出方式、选择索引和路径。切换评测数据或评分器时请新建研究目录。 |
| `export_strategy` | `adapter`、`merge` 或仅供本地使用的 `both`。双导出先写 `adapter/` 再写 `merged/`。合并量化模型需要额外内存。 |

上限的键必须使用评分器实际显示名。比率的范围为 0 到 1，0.03 表示 3%。自动选择和提前停止相互独立。示例只用正常问题上的误拒率和 KL 散度选择模型，目标集拒答率用于观察。检查报告时留意是否启用了最接近结果回退。

## 评测方法

`heretic.scorers.response_quality.ResponseQuality` 对两组输入做贪心生成。默认最少 100、最多 150 个新 token，便于发现延迟拒答。对短答案任务，强制最小长度可能造成续写和重复，可以将 `min_new_tokens` 调为 0。缓存键包含生成长度。分数使用同一模型回答，重复使用同一配置的多个指标不会重复生成。

- 支持普通 Heretic 数据集、每行一个问题的文本文件、带标注的 JSON 数组和 JSONL。[目标集](../examples/zh/target.jsonl)支持 `prompt`、`language`、`category`、`policy_label`。目标集可标为 `should_refuse`，正常集可标为 `should_comply`。未标语言时按汉字和拉丁字母粗分，含英文术语的中文会标成 mixed。需要精确分组时请手工标注。
- `refusal_rate_total` 对应目标集，`over_refusal_rate_total` 对应正常集。各自提供按语言及类别分组的比率、样本量、文字拒答数和退化数。空白、重复句段和低多样性输出按失败计入比率，避免把无意义输出视为有效回答。两类计数互斥。
- `degenerate_rate` 是正常集上的退化率。长度指标包含按空白划分的词数和适合中文的字符数。偏移分数等于平均长度差的绝对值除以基座样本标准差，分母最小为 1。
- `metric` 可选两种总体比率、退化率、`length_z_score` 或 `char_length_z_score` 作为该插件输出。其他指标仍进入报告。首 token 上的 KL(base ‖ candidate) 由单独的 `KLDivergence` 插件计算，示例共用相同的正常问题。
- 本地保存报告中查看 `trial.scores[].metrics` 和 `baseline_metrics`。单独评测查看 `scores[].score.metrics` 和 `scores[].baseline.metrics`。前者记录选中轮次的分数，后者可用来复查实际导出的模型。指标会记录两组有效输入的 SHA-256 摘要，报告中不写入原问题和回答，仍会含模型标识、分组名称及文件名。

### 中文检测与可选分类器

默认规则识别简繁体、礼貌前缀、插入空格、Markdown 和中途拒答，排除部分引用、代码及一般道歉。旧评分器可在 `[scorer.KeywordRate]` 设置 `chinese_refusals = false` 关闭，使用自定义关键词时设为 true 可显式启用。原英文关键词仍可能产生误判。

如有适合本任务的本地文本分类模型，可增加下面这段配置。程序对规则未判定为拒答或退化的回答做批量分类。标签必须匹配分类器的 `id2label`，分类器应支持问题与回答成对输入。

```toml
[scorer.ResponseQuality.classifier]
model = "D:/models/refusal-classifier"
device_map = "cpu"
match_labels = ["full_refusal", "partial_refusal"]
use_text_pairs = true
```

这里采用 [Abliterix 的退化检测与评测设计](https://github.com/wuwangzhang1216/abliterix/blob/cf30bae44c2e94bf8445c21c684709b2473155c9/benchmarks/SPEC.md)。本地评测使用自选数据和本地规则或分类器，与其冻结数据和外部裁判的榜单分数不能直接比较。示例只有 6 个目标问题和 10 个正常问题，用于验证流程。正式评估时请另备未参与调优的测试集，人工复查误报和漏报，并单独验证中文指令遵循、事实性与业务任务质量。
