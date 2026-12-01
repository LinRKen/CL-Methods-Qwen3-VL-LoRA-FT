# LoRA A/B 梯度记录与 heatmap 验证

日期：2026-12-01（Asia/Shanghai）
分支：test/lora-gradient-visualization；最终回归基线：212bd70
真实训练/早期 CPU 与 ZeRO-3 基线：0580bd6（两者的梯度记录实现一致，差别为 COSINE 样本身份字段修复）。

外部证据根目录：

~~~text
/home/linruikang/data/smoke/CL/CL-Methods/Qwen3-VL/LoRA-FT/results/lora-gradient-20261201
~~~

实际物理路径为 /mnt/hdd3/linruikang/smoke/CL/CL-Methods/Qwen3-VL/LoRA-FT/results/lora-gradient-20261201。以下相对证据路径均基于该目录。

## 环境与执行入口

主机为 955（vl-a6000），训练解释器为 /home/linruikang/data/envs/Qwen3VL-LoRA-FT/bin/python，Python 3.11。记录的依赖为 PyTorch 2.6.0+cu124、Transformers 4.57.3、Accelerate 1.7.0、DeepSpeed 0.17.1、PEFT 0.17.1、safetensors 0.8.0、NumPy 1.26.4。CPU 绘图使用 matplotlib 3.10.8、python-dateutil 2.9.0.post0 及 requirements 所需依赖；这些依赖位于外部 plot-deps，未更改现有 Conda 环境。

在仓库根目录可运行以下 CPU 检查（使用新的输出目录以避免覆盖证据）：

~~~bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/linruikang/data/envs/Qwen3VL-LoRA-FT/bin/python smoke/scripts/test_gradient_visualization.py
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/linruikang/data/envs/Qwen3VL-LoRA-FT/bin/python smoke/scripts/gradient_toy_worker.py --output /绝对路径/新的-cpu-native --extra --dropout .25 --control
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/linruikang/data/envs/Qwen3VL-LoRA-FT/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 smoke/scripts/gradient_toy_worker.py --output /绝对路径/新的-cpu-ddp --size 8 --extra --dropout .25 --control
~~~

短尾用例使用 --size 1 --steps 1 --accumulation 2。真实模型 runner 为 smoke/scripts/run_qwen_gradient_smoke.py --output <新目录>，完整 argv 保存在 qwen4b/command.json。ZeRO-3 toy 配置为 smoke/configs/gradient_zero3.json。

本轮 GPU runner 显式使用物理 2、3 的 UUID：GPU-c38ae2c3-6115-9afa-9b94-07f171bce3fe、GPU-bb9e15d4-4e28-4f77-bc5f-07c1956f724a。CPU 测试禁用可见 GPU。未自动回退到其他设备。

## 验证结果

| 项目 | 实际结果 | 证据 |
| --- | --- | --- |
| CPU 单元回归 | 最终 14/14 通过 | cpu-unit-final/verification.json |
| CPU Trainer | 单 rank 两步，通过完整梯度 oracle 和状态审计；开关记录两次训练的最终权重精确相等 | cpu-native/verification.json |
| 短尾 effective batch | 1 个 micro-batch 的实际短窗口，两阶段记录与 oracle 一致，最终权重与无记录对照精确相等 | cpu-short-tail/verification.json |
| 双 rank CPU DDP | 每 rank 2 个 micro-batch，分布式平均梯度与 oracle 一致，状态恢复和无记录对照权重检查通过 | cpu-ddp/verification.json |
| 双卡 ZeRO-3 toy | 两步训练，A/B 完整梯度与独立 CPU oracle 一致，ZeRO buffer/计数和 RNG 恢复通过 | gpu-zero3-v3/verification.json |
| Qwen3-VL-4B 真实训练 | 双卡 BF16/ZeRO-3，两步训练退出 0；before/after 各 288 个矩阵，两个 rank 状态恢复通过 | qwen4b/verification.json、qwen4b/train.log、qwen4b/record/ |
| 独立绘图 | 不导入 torch；两次 render 各 4 图，色标与哈希正确，5 类非法配置按预期拒绝；真实 Qwen 另生成 288 图 | plots-final/verification.json、qwen4b/heatmaps/ |

CPU 单测覆盖双随机初始化及 RNG 隔离、已有 adapter 参数保留、输入缓存的完整保存和拒绝不完整窗口、RNG 往返、collator 保留来源、COSINE 嵌套 ID、复测模型 buffer/cache 恢复、配置到命令的参数绑定、完整记录校验及篡改/路径越界拒绝。CPU 原生/DDP 用例还覆盖 zero 与 missing 梯度的区别。

真实模型使用 motion/train 前 4 条样本，per-device batch=1、accumulation=2、world size=2，首个 effective batch 为 4。LoRA r=4、alpha=8、dropout=.05，learning_rate=5e-4，种子 init=42、train=42、data=74；视觉编码器冻结，gradient checkpointing 开启，保存中间 checkpoint 关闭。耗时约 140.3 秒，loss 记录为 9.8177、6.4819。before/after 各含 144 个 A 和 144 个 B，均为 present；每个参数生成一张包含前后两幅图的 heatmap，总计 288 张。已经目视检查 A/B 样例。

## 问题与处理

- 正式代码检查发现 COSINE ID 放在 _meta.id，原实现只读取顶层 id。修复提交为 7a5299a，回归用例在最终 14 项 CPU 测试中通过；旧真实训练证据保留，不把它记成修复后重新训练。
- 首轮 CPU fixture 缺少 tune 输入 manifest 的 kind，13 项中 1 项报 KeyError。补齐 fixture 后 13/13 通过，新增 ID 用例后 14/14 通过。
- ZeRO-3 toy 首次因为测试 reference 输入与线性层 dtype 不同而失败；修正后第二次因测试 harness 获取 ZeRO 参数的方式触发 gather 断言。只修 smoke fixture/harness，第三次通过，未因此改生产梯度实现。
- 两个项目 Conda 环境没有 matplotlib。最初绘图尝试及后续缺少 python-dateutil 的尝试失败；使用外部 plot-deps 补齐 requirements 及其依赖后，最终 CPU 独立绘图通过，未修改 Conda 环境。重复 ID、非法路径等 5 次拒绝是预期通过项。
- 运行日志保留了低版本内核及冻结视觉编码器 checkpoint 输入不需梯度的告警；真实训练退出 0，语言 LoRA 的 288 个 A/B 梯度均已记录。

初始失败证据 cpu-unit.json、cpu-unit.log、gpu-zero3.log、gpu-zero3-rerun.log、render.log 均保留。当前没有未处理的功能 smoke 失败。

## 验证边界

真实模型只覆盖 4B、两张物理卡、4 条单图样本、两步短训练。未做全数据/长训练、视频/多图采集、完整 pipeline 调度执行、恢复训练、新的多阶段继承实验或更多卡数；配置与低级命令贯通由 CPU 测试覆盖。COSINE ID 修复用 CPU 回归覆盖，真实训练源 commit 为 0580bd6，不能宣称该真实运行包含之后的 ID 修复。ZeRO-3 仅覆盖无 offload 的当前依赖组合；其他模式的限制见 scripts/visualization/README.md。

绘图在临时依赖目录验证通过，不代表现有 Conda 环境已安装绘图依赖。测试样本、完整梯度、adapter、图片、缓存和详细日志均位于外部目录，未纳入 Git。smoke/results 仍由 .gitignore 忽略；本轮未修改其布局或删除历史证据。
