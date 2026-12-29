# Codar-DNA-Bench 中文使用指南

本仓库提供 **Codar-DNA-Bench v1.1** 的官方任务规范、零依赖命令行检查工具、评分与统计检验代码以及论文全部图表的源数据表（`figure_data/*.csv`）。基准聚焦人类基因组中最易出错的**同源重复与串联重复区域**，包含 5 个主评测轨道（共 **555 道主测试题**，覆盖 119 个独立基因组位点）以及 **75 道同位点随机变侧翼对照题**（`T5-VF`）。

## 核心贡献与主要发现

- **把“认出序列相似”与“精确定位、拷贝特异变异识别”拆开测量**：涵盖旁系同源辨别与多家族聚类（`T1`，160 题）、多拷贝边界定位与 PSV 识别（`T2`，100 题）、同源介导结构重排（`T3`，120 题）、单倍型重组归因（`T4`，100 题）及致病位点串联重复解析（`T5`，75 题 + `T5-VF` 75 题对照）。
- **预训练 DNA 语言模型与专用序列算法的显著鸿沟**：固定解码器下，6 个 DNA 语言模型的 `Original All-5` 总分为 **9.41–42.42**，而任务专用序列算法达到 **82.52**。最优预训练 DNA 模型 `GENERator-3B` 能区分旁系同源序列与对照（`T1a` AUROC `0.853`），但所有受测 DNA 语言模型在 `100` 个多拷贝窗口中**没有一次**将窗口内全部拷贝起止边界精确到 `0 bp`（序列比对做到了 `81/100`）。
- **解码校准、参数规模与 PEFT LoRA 微调分离审计**：经训练集 11 参数解码校准后，`Evo 2 40B` 比 `Evo 2 7B` 低 **4.18 分**（95% CI `[-6.49, -1.82]`）；在 14,141 条严格去重叠的合成训练语料上进行标准 PEFT LoRA 微调（rank 16, alpha 32, 70 步），可将 `Evo 2 7B` 固定解码总分从 **41.49** 提升至 **46.88**。
- **方法学捷径与序列内生不可辨识性审计**：固定 `1,500 bp` 侧翼会让完全不看序列的长度规则在 `T5` 边界指标上拿到 `81.33%`，换成 `450–2,200 bp` 随机侧翼（`T5-VF`）后该捷径降至 `0.00%`；在 `T4` 的 100 个模拟子代中，有 **38 题**在加噪前就存在多条生成同一序列的等价重组历史。

## 无需下载数据即可本地验证

使用 Python 3.10+ 在仓库根目录执行以下命令（无需下载数据集、无需 GPU 或 API Key）：

```bash
python3 bench.py list
python3 bench.py show T2
python3 bench.py verify
python3 -m unittest discover -s tests -v
```

`verify` 会离线核验全部轨道规范哈希、18 项原子指标定义以及 33 张论文源数据表；单元测试使用内置模拟夹具检验盲测校验器、严格弃权归零计分（`All-Abstain = 0.00`）与统计检验边界。

## 下载数据集并评测新模型

本 Git 仓库中的 `data/` 仅保留空目录占位（`.gitkeep`）。完整冻结数据集、审计清单、历史模型逐题预测及 `Evo 2 7B` PEFT LoRA 适配器权重托管于 [Hugging Face](https://huggingface.co/datasets/SpeedAI-Lab/Codar-DNA-Bench) 与 [ModelScope（魔搭）](https://www.modelscope.cn/datasets/SpeedAI-Lab/Codar-DNA-Bench)。

1. 下载数据集快照至本地目录 `DATA_ROOT` 后，先在快照目录执行 `python3 verify.py` 校验全部文件的 SHA-256。
2. **严格盲测边界**：模型推理阶段**只允许**读取 `$DATA_ROOT/data/test/items_blind.jsonl` 与 `$DATA_ROOT/data/test/seqs_blind.fa`（题号为脱敏 `CDB-0001`..`CDB-0555`），严禁读取 `answers.jsonl`、`items.jsonl` 或 `blind_id_mapping.json`。
3. 冻结预测文件后，使用 `bench.py` 进行格式预检与严格评分（需安装 `pip install -r requirements.txt`）：

```bash
python3 bench.py check --submission runs/my_model_blind.jsonl --data-root "$DATA_ROOT"
python3 bench.py score --submission runs/my_model_blind.jsonl --data-root "$DATA_ROOT" --protocol strict --out runs/my_model_score.json
```

详见 [数据边界说明](data.md)、[运行与复现指南](running.md)、[评分与统计协议](evaluation.md) 及 [论文引用](../CITATION.bib)。
