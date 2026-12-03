# LoRA 梯度记录与 heatmap

本功能只在探索分支维护，记录和绘图独立。完整梯度、batch 和图片保存在外部目录，不进入 Git。

## 参数与初始化

参数位于 YAML 的 tune.params，支持默认配置、setting 和单 job 覆盖：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| lora_random_ab | true | 新建 A/B 均随机初始化 |
| lora_init_seed | 42 | 独立初始化随机种子 |
| data_seed | 42 | Trainer 数据 sampler 随机种子 |
| seed | 42 | 训练 RNG、dropout 等 |
| gradient_record | false | 显式开启记录和结束复测 |
| gradient_record_root | 下方记录根目录 | batch、梯度与记录 |
| gradient_heatmap_root | 下方图片根目录 | 独立绘图默认位置 |

A、B 分别按自身 fan-in 采用 U(-1/sqrt(fan_in), +1/sqrt(fan_in))，初始 BA
通常非零。已有 adapter 或 checkpoint 不重新初始化。旧冻结配置没有这些字段时，
执行器显式采用原 PEFT 初始化，避免改变历史实验。

初始化 RNG 与训练 RNG 隔离。data_seed 控制 Trainer sampler，不承诺原始加载器
所有预处理随机行为都由它控制。复现还依赖依赖版本、数据内容、处理参数和设备拓扑；
改变 world size、batch 或累积步数会改变 effective batch。

## 采集与复测

缓存真实训练第一次参数更新用到的所有 rank、全部累积 micro-batch，保存媒体处理后
张量、num_items、实际 source 身份和每次前向前 RNG。before 在归约完成、裁剪和
更新前采集；after 在本 task 全部训练更新结束后，用同一批缓存和原 RNG 重新计算。
复测不重新采样媒体。断点恢复时 before 对应恢复后的第一次实际更新。

保存所有 A/B 的完整带符号 FP32 矩阵。ZeRO-3 各 rank 协作还原 full grad，移除
loss scale，由 rank 0 写 safetensors。manifest 区分 present、zero 和 missing。

复测禁止 optimizer/engine step，恢复 RNG、训练模式、forward 缓存、梯度和 ZeRO
累积状态。逐 rank 核对参数（含冻结参数）、optimizer、scheduler、Trainer/DeepSpeed
步数及梯度 buffer 的摘要；状态改变即失败。此检查增加一次 effective batch 前后向、
状态哈希及 CPU 内存开销。

支持 Transformers 4.57.3、Accelerate 1.7.0，原生 Trainer/DDP 或 DeepSpeed
0.17.1 无 offload ZeRO-3，FP32/BF16。其他版本、FSDP、compile、FP16、ZeRO offload
暂不支持，明确报错。关闭记录的普通训练不受记录器版本检查限制。

## 使用

训练使用 Qwen3VL-LoRA-FT 环境。示例配置开启 singletask 六任务采集：

~~~bash
cd /home/linruikang/CL/CL-Methods/Qwen3-VL/LoRA-FT
/home/linruikang/data/envs/Qwen3VL-LoRA-FT/bin/python scripts/experiments/pipeline.py plan \
  --config scripts/experiments/configs/gradient_visualization.yaml
/home/linruikang/data/envs/Qwen3VL-LoRA-FT/bin/python scripts/experiments/run_tune.py \
  --config scripts/experiments/configs/gradient_visualization.yaml \
  --set 'tune.run.gpu_groups=[[2,3]]' \
  --set 'tune.params.lora_init_seed=42' \
  --set 'tune.params.data_seed=42' --set 'tune.params.seed=42'
~~~

GPU 按显式配置分配，不硬编码主机白名单。每个 job 有独立记录目录；执行器将完整
记录登记为 gradient-record role / gradient_record kind。adapter 仍是主训练产物，
infer/eval 无需加载梯度。其他 setting 同样可以启用。

## 外部目录

默认记录根目录：
/home/linruikang/data/results/CL-Methods/Qwen3-VL/LoRA-FT/visualization/gradient-records

默认图片根目录：
/home/linruikang/data/results/CL-Methods/Qwen3-VL/LoRA-FT/visualization/heatmaps

~~~text
gradient-records/<experiment>/<tune-run>/<job>/
  resolved_config.yaml
  manifest.json
  batch/rank-00000.pt
  before/gradients.safetensors
  before/manifest.json
  after/gradients.safetensors
  after/manifest.json
  after/state-rank-00000.json
heatmaps/<experiment>/<tune-run>/<job>/<render-id>/
  render_config.yaml
  manifest.json
  ...png
~~~

每个 rank 各保存一份 batch 和状态报告。manifest 绑定数据/源码 hash、Git 节点、
依赖、有效配置、矩阵形状及文件 SHA-256。已有记录拒绝覆盖；失败保留不完整证据。
新的 recovery run 使用新的记录目录。batch pickle 只供受信任环境复测和审计，
独立绘图不反序列化它。

## 独立 CPU 绘图

依赖见 requirements.txt。绘图只使用 NumPy、safetensors、PyYAML 和 matplotlib，
不导入 torch、不加载模型、不使用 GPU。可在已有训练环境执行：

~~~bash
CUDA_VISIBLE_DEVICES='' /home/linruikang/data/envs/Qwen3VL-LoRA-FT/bin/python \
  scripts/visualization/render_gradients.py \
  --record-dir '/绝对路径/gradient-records/<experiment>/<tune-run>/<job>'
~~~

可选 --output-root、--render-id、--name-contains、--dpi、--format=png/pdf/svg。
每个 A/B 生成 before/after 并排图，可用 --all-normalizations 一次生成三种显示模式，
或 --normalization 指定一个或多个模式；不指定时保留旧版 shared-linear 行为：

| 模式 | 用法与含义 |
| --- | --- |
| shared-symlog | 前后共用对称对数色标，保留正负号与零点，增强小梯度细节；色条仍为原始梯度单位 |
| independent-linear | 每张矩阵分别除以自身 max(abs(g))，映射到 [-1,1]；仅比较结构，不用颜色深浅比较绝对大小 |
| shared-linear | 前后共用原始梯度的对称线性色标，便于观察绝对量级差异 |

对称对数底数为 10，零附近使用线性映射。线性阈值为该参数前后共同最大绝对值乘以
--symlog-linthresh-ratio，默认 1e-4；全零对使用有限占位范围。刻度只显示零点与线性
阈值外的对数刻度，避免零点附近标签重叠。不同参数、任务不保证共用范围。

manifest 记录各模式文件、SHA-256、色标范围、阈值、独立归一化除数，以及每阶段的
原始 min/max、max_abs、mean、RMS、P50/P99 绝对值和零元素数。每张导出图注明原始
max_abs/RMS。统计均基于变换前的完整梯度；绘图不写回 safetensors，不裁去离群值。
missing 明确显示为缺失，全零矩阵保持为零。已有 render ID 拒绝覆盖，换 ID 即可重绘。
图片显示分辨率不改变原始矩阵完整性。

## 浏览器查看已有 heatmap

公网入口 https://vis-lora.linrken.top ，Cloudflare Tunnel 直连 127.0.0.1:18766，运维方法见 [web/README.md](web/README.md)。支持按 task、层、模块、A/B 筛选、搜索、分页、大图缩放及当前模式原图下载。多模式图片中默认显示 shared-symlog，可在列表和大图中切换并保存到 URL，旁边展示原始统计；旧版单线性色标 manifest 仍可浏览。网站只读取已有图片和 manifest，不触发训练或重新绘图。

在显示模式旁可独立选择 before/after 分开展示或 after − before 梯度差值，两种内容都支持三种色标，并在列表、大图及 URL 中同步。差值先基于原始梯度逐元素相减，再进行显示变换；可用 --view difference 在独立输出根目录补绘，通过服务的 --difference-run-dir 接入，现有对照图继续复用。
