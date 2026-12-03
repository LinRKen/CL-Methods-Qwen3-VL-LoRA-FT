# 梯度多色标与网页验证（2026-12-03）

## 目标与代码

在 955 原仓库 /home/linruikang/CL/CL-Methods/Qwen3-VL/LoRA-FT 的 feat/gradient-heatmap-scales 实现三种显示方式，改善共享线性色标下小梯度接近白色的问题。验证时 HEAD 为 259cc66518bea162357c7d863410f48320f303f8，叠加本次 gradient_scales、renderer、gallery、文档和 smoke 未提交改动。没有启动训练、重算梯度、使用 GPU 或修改 Conda 环境。

- shared-symlog：before/after 共用对称对数色标，保留符号和零点，色条为原始数值。默认线性阈值 shared_max_abs × 1e-4，可通过 --symlog-linthresh-ratio 指定。
- independent-linear：各自除以自身 max(abs(g))，仅比较结构，界面明确提醒颜色不能比较绝对量级。
- shared-linear：保留原始共享线性显示方式。renderer 不指定模式时仍默认此模式；网站对三模式数据默认 shared-symlog。
- 统计均来自原始梯度：max(abs(g))、RMS、P99(abs(g)) 和 after/before RMS；色标切换不改变统计。

## 环境、输入和命令

绘图解释器 /home/linruikang/data/envs/Qwen3VL-LoRA-FT/bin/python：Python 3.11.6、numpy 1.26.4、matplotlib 3.10.8、safetensors 0.8.0、PyYAML 6.0.3。独立 plot-deps 沿用已有目录，没有安装依赖。网站后端使用 /usr/bin/python3 标准库；浏览器测试在本地使用已有 Playwright/Chromium。

在远端仓库根目录执行 CPU 测试的环境：

~~~bash
CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=/home/linruikang/data/smoke/CL/CL-Methods/Qwen3-VL/LoRA-FT/results/lora-gradient-20261201/plot-deps /home/linruikang/data/envs/Qwen3VL-LoRA-FT/bin/python -B smoke/scripts/test_gradient_scales.py --record /home/linruikang/data/smoke/CL/CL-Methods/Qwen3-VL/LoRA-FT/results/lora-gradient-20261201/cpu-native/record --output /home/linruikang/data/smoke/CL/CL-Methods/Qwen3-VL/LoRA-FT/results/gradient-scales-20261203/cpu-final -v
~~~

输出目录必须全新，复跑应换目录。旧单模式回归通过 smoke/scripts/test_gradient_render.py 完成，证据在下述 legacy-render/verification.json。

真实数据来自已完成的 lora-grad-20261202T081534Z-19389574 / tune-20261202T081534Z-efe87e78，六任务各 288 个参数、before/after 共 3,456 个完整 F32 矩阵。六个 CPU worker 各对一个 task 的 gradient-records 执行：

~~~bash
# TASK 依次为 motion hypo pattern nav view geo；仅绘图，不加载模型。
CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=/home/linruikang/data/smoke/CL/CL-Methods/Qwen3-VL/LoRA-FT/results/lora-gradient-20261201/plot-deps /home/linruikang/data/envs/Qwen3VL-LoRA-FT/bin/python -B scripts/visualization/render_gradients.py --record-dir /home/linruikang/data/results/CL-Methods/Qwen3-VL/LoRA-FT/visualization/gradient-records/lora-grad-20261202T081534Z-19389574/tune-20261202T081534Z-efe87e78/tune-$TASK --output-root /home/linruikang/data/results/CL-Methods/Qwen3-VL/LoRA-FT/visualization/heatmaps-gradient-scales-20261203T013629Z --render-id gradient-scales-20261203T013629Z --all-normalizations --dpi 160
~~~

## 结果

- 14 项 CPU 用例通过，0 failures、0 errors，未导入 torch。覆盖符号、零点、单调性、小值增强、共享范围、独立归一化、不改原数组、原始统计、全零/缺失、非法参数、PNG/manifest、旧版兼容与路径约束。
- 原 renderer 回归通过：两次各 4 个 toy 参数绘图、5 个预期拒绝场景、source_unchanged=true、torch_imported=false。
- 六任务绘图 09:36:29 开始、09:46:14 结束（北京时间），全部 returncode 0。共 1,728 个参数对 × 3 模式 = 5,184 张 1920×768 PNG，合计 2,467,573,704 字节。
- 独立审计逐张验证 5,184 PNG 存在、非空、尺寸和 SHA-256；六份 manifest complete、每 task 288 参数/864 图，参数名/形状与原始记录一致。12 份原始 safetensors 和原 1,728 张 PNG 均与已有 manifest 哈希一致。
- 完整网站 12 组 HTTP/浏览器检查通过：六任务三模式目录、所有参数统计、每 task/模式的 HTTP 图片哈希、非法路径 404、默认模式、模式与 URL/原始统计一致、大图/下载/缩放、键盘、刷新/跨任务筛选、空状态、手机布局和无 JS/console error。
- Windows curl.exe 从 http://localhost:18765/api/health 成功读取六任务、1,728 参数对、5,184 图与三种模式。
- 人工抽查 q_proj A/B 三模式图片，以及桌面、大图、手机截图；未声称逐张人工审阅全部图片。手机完整截图需等待所有图 decode 并滚动触发绘制，测试脚本已处理。
- Python AST 五文件、node --check 和 git diff --check 通过。

## 问题及修复

第一轮 CPU 绘图的 symlog 色条在近零区域刻度重叠。已停止该轮并明确标记 cancelled，仅保留部分输出作证据；修为只保留阈值外的十进位刻度和零点后，新建上述最终绘图 run。最终图片和网站不引用 cancelled 目录。此问题不涉及梯度采集或数据修改。

## 证据

远端 smoke 根目录：
/home/linruikang/data/smoke/CL/CL-Methods/Qwen3-VL/LoRA-FT/results/gradient-scales-20261203

- cpu-final/verification.json：14 项 CPU 结果。
- legacy-render/verification.json：原单模式回归。
- real-preview/：真实 q_proj A/B 小范围三模式预览。
- browser-final-verification.json：完整网站最终 12 组检查。

最终绘图控制目录：
/home/linruikang/data/results/CL-Methods/Qwen3-VL/LoRA-FT/visualization/launches/gradient-scales-20261203T013629Z

- launch.json、status.json、各 task log、artifact-audit.json。
- 最终输出在 visualization/heatmaps-gradient-scales-20261203T013629Z 下对应 experiment/tune/task/render。
- 网站控制与日志在 visualization/web/lora-grad-20261202T081534Z-19389574/server.json、server.log；仅监听 127.0.0.1:18766，沿用本地 18765 转发。

本地管理工作区 docs/generated/gradient-scales-20261203 保存审计 JSON、浏览器结果和截图。运行数据和图片不纳入 Git。

## 验证边界

显示归一化仅改变显示数组或色彩映射，不覆写原始梯度。共享范围仅在同一 before/after 参数对内适用，不保证不同参数/任务颜色可直接比较。独立归一化会隐藏绝对量级差异，须结合原始统计解释。没有重训或验证梯度采集算法，没有修改原始记录、checkpoint、基础模型、数据集、生产训练代码或 main。
