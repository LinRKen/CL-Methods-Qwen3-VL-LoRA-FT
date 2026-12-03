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
每个 A/B 单独生成 before/after 并排图，共用对称零中心色标；不同参数可用不同范围。
全零矩阵使用占位范围 [-1,1] 并注明实际 max_abs=0；missing 明确显示为缺失。
图片显示分辨率不改变原始矩阵完整性。已有 render ID 拒绝覆盖，换 ID 即可重绘。

## 浏览器查看已有 heatmap

只读网站入口与 SSH 端口转发方法见 [web/README.md](web/README.md)。支持按 task、层、模块、A/B 筛选、搜索、分页、大图缩放及原图下载；只读取已有图片和 manifest，不触发训练或重新绘图。
