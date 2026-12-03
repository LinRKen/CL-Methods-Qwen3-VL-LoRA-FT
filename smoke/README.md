# Smoke 测试

本目录管理训练、推理及辅助功能的快速验证代码、配置、少量固定样本和报告。当前包含 LoRA A/B 梯度记录、首次更新后/训练结束参数快照、梯度与参数差值 heatmap 的 CPU smoke 验证；报告和完整运行证据分别记录在仓库内及外部 results。

## 目录结构

```text
smoke/
├── README.md
├── .gitignore
├── scripts/       # smoke 测试代码
├── configs/       # 测试配置
├── fixtures/      # 少量固定样本及预期输出
├── reports/       # 需要纳入 Git 的验证报告
├── data           # 指向外部 data 目录的软链接
└── results        # 指向外部 results 目录的软链接
```

各子目录中的 `.gitkeep` 用于让 Git 保留空目录；添加实际文件后可按需移除。

## 外部数据与结果

外部存储根目录：

```text
/home/linruikang/data/smoke/CL/CL-Methods/Qwen3-VL/LoRA-FT
```

885 已建立以下两个软链接，用于访问外部目录：

| 仓库内入口 | 指向的外部目录 |
| --- | --- |
| `smoke/data` | `/home/linruikang/data/smoke/CL/CL-Methods/Qwen3-VL/LoRA-FT/data` |
| `smoke/results` | `/home/linruikang/data/smoke/CL/CL-Methods/Qwen3-VL/LoRA-FT/results` |

软链接指向既有外部目录，创建链接不修改目标目录中的内容。链接由本目录的 `.gitignore` 忽略；其他机器 clone 后，需自行准备外部目录及软链接。

## Git 管理范围

- 纳入 Git：本说明、`.gitignore`、测试代码、配置、少量固定样本及预期输出、选定的验证报告。
- 不纳入 Git：`data` 和 `results` 入口及其外部内容，包括大体积数据、完整日志、批量预测结果、临时产物和权重。
- `smoke/.gitignore` 使用 `/data` 和 `/results`，不加末尾斜杠，以便忽略软链接本身。Git 不会沿软链接跟踪外部文件。
- 报告只引用外部结果位置，不把完整运行产物复制进仓库；提交前确认不含密钥、令牌等敏感信息。

## 添加与运行测试

当前已提供 LoRA 梯度功能验证脚本，CPU 部分可直接复现：

~~~bash
cd /home/linruikang/CL/CL-Methods/Qwen3-VL/LoRA-FT
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/linruikang/data/envs/Qwen3VL-LoRA-FT/bin/python smoke/scripts/test_gradient_visualization.py
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/linruikang/data/envs/Qwen3VL-HiDe-LLaVA/bin/python smoke/scripts/test_lora_parameter_difference.py
~~~

参数差值测试覆盖同次 tune 的 step1/final 快照校验、原始 final − step1 计算、PEFT
快照配置与正式 adapter 一致性、三种显示模式、网页同源索引及旧梯度差值/跨源输入拒绝。
渲染和测试均为 CPU 操作，不启动训练。正式结果必须来自重新 tune 生成的同一份参数记录。

真实模型短训练由 smoke/scripts/run_qwen_gradient_smoke.py 启动；它检查调用方在 CUDA_VISIBLE_DEVICES 中指定的两张卡 UUID，不会自动挑选设备。该 smoke 仅使用 4 条样本和 2 个 optimizer steps。独立绘图测试由 smoke/scripts/test_gradient_render.py 执行，参数为 --record <记录目录> --output <新输出目录>；依赖见 scripts/visualization/requirements.txt，不导入 torch 或使用 GPU。

每项测试应说明：

1. 验证目标及通过条件。
2. 所需环境、依赖和输入；固定样本记录来源、样本 ID 及预期输出。
3. 完整执行命令、运行目录和主要参数。
4. 外部结果保存位置及对应的验证报告。

训练环境为 `/home/linruikang/data/envs/Qwen3VL-LoRA-FT`（`Qwen3VL-LoRA-FT`），infer/eval 环境为 `/home/linruikang/data/envs/Qwen3VL-vLLM`（`Qwen3VL-vLLM`）。pipeline 低级 worker 的解释器由 `scripts/experiments/configs/default.yaml` 中对应 stage 的 `run.python` 指定；smoke 测试应记录实际使用的环境。创建本目录不代表环境或功能验证通过。

## 验证报告

在 `reports/` 中按测试主题保存简洁报告，至少记录：

- 测试时间、目标和实际使用的代码提交；若有未提交改动，说明改动范围。
- 环境和关键依赖版本、命令、配置、样本范围。
- 预期行为、实际结果、退出码及通过或失败结论。
- 外部结果目录和关键证据文件位置。
- 已验证范围、失败项和仍未验证的限制。

不得将计划中的测试或尚未返回的运行写成已通过。LoRA 梯度记录与 heatmap 的本轮验证报告：smoke/reports/lora-gradient-visualization-20261201.md。

## GPU 使用约束

在 885 上运行 smoke 时，仍遵守该主机的本地规则：未经用户明确授权，不使用物理 GPU 0。此规则不属于共享代码的 GPU 选择策略。

所有 GPU 进程启动前，必须按实验配置显式选择物理 GPU 编号或 UUID，核实物理编号、UUID 与 PCI 身份，并确认启动器和子进程继承同一选择。应用代码不内置主机特定的 GPU 白名单或禁用编号，也不得默认枚举全部设备或静默回退。进程内逻辑 cuda:0 可能对应任一显式选择的物理 GPU，不能仅凭逻辑编号判断。

## 梯度多色标 CPU 验证

smoke/scripts/test_gradient_scales.py 验证符号、零点、共用范围、独立归一化、原始统计、不改源矩阵、全零与缺失区分、非法参数拒绝、三模式 PNG、旧版 manifest 兼容及图片路径约束。使用 --record 指向已存在的完整 toy 梯度记录，--output 指向全新的外部 smoke 输出目录；依赖与独立绘图相同，不导入 torch、不使用 GPU。报告见 smoke/reports/gradient-scales-20261203.md。
