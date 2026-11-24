# Smoke 测试

本目录用于管理快速验证训练、推理及辅助功能的测试代码、配置、少量固定样本和验证报告。当前已准备目录结构及外部数据、结果访问入口，尚未新增或运行任何测试。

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

目前尚无 smoke 脚本、测试配置或可执行的测试命令。后续每项测试应说明：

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

不得将计划中的测试或尚未返回的运行写成已通过。

## GPU 使用约束

在 885 上运行 smoke 时，仍遵守该主机的本地规则：未经用户明确授权，不使用物理 GPU 0。此规则不属于共享代码的 GPU 选择策略。

所有 GPU 进程启动前，必须按实验配置显式选择物理 GPU 编号或 UUID，核实物理编号、UUID 与 PCI 身份，并确认启动器和子进程继承同一选择。应用代码不内置主机特定的 GPU 白名单或禁用编号，也不得默认枚举全部设备或静默回退。进程内逻辑 cuda:0 可能对应任一显式选择的物理 GPU，不能仅凭逻辑编号判断。
