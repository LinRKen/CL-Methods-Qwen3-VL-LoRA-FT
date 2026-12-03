# LoRA 参数差值 CPU 验证（2026-12-03）

## 代码与范围

955 的 feat/lora-parameter-difference，基于 4aaace20549bf4338d1278f6385b264f2724e8f6
及本次未提交修改。保存首次成功 optimizer 更新后的 step1 和训练结束 final 完整 LoRA A/B；
计算原始 final − step1，再绘制三种色标。旧梯度对照继续保留。

两次参数必须来自同一次新 tune。checkpoint 恢复不允许补录 step1；正式 adapter 与
final 快照逐张量、逐配置核对。网页要求梯度与参数绘图具有相同 experiment/run、task、
参数名/形状与源 manifest SHA-256；旧梯度差值不能冒充参数差值。

## 已通过的验证

- test_gradient_visualization.py：14/14；包含配置到训练 CLI 的新开关绑定。
- test_lora_parameter_difference.py：7/7；覆盖参数快照与 PEFT 键名/配置、三种色标、
  原始 final − step1、来源/步数/哈希篡改拒绝、正式 adapter FP32/BF16 权重一致性和配置不一致拒绝。
- gradient_toy_worker.py：CPU 原生 Trainer，两步、accumulation=2、dropout=.2、
  额外 unused/zero 矩阵。step1 与独立一步普通 Trainer 精确相同，final 与训练模型
  精确相同；记录开关前后最终权重精确相等，RNG/模型与训练状态恢复核验通过。
- test_gradient_render.py：两份旧梯度对照各四图，missing/zero/present 语义保留；
  五类预期拒绝通过，源记录文件未变，renderer 不导入 torch。
- 本地 Playwright/Chromium：用远端本次代码和合成产物测试两种展示内容 × 三种色标，
  六组合均可显示；列表/大图、下载/manifest 链接、参数增减图例、URL 恢复通过，
  JavaScript 错误为零。临时本地服务已停止，未改公网服务。
- 改动的 Python 源码 compile、JS node --check 和 git diff --check 通过。

## 环境与证据

所有 CPU 进程均设置 CUDA_VISIBLE_DEVICES='' 和 PYTHONDONTWRITEBYTECODE=1。
梯度回归和 toy 使用 /home/linruikang/data/envs/Qwen3VL-LoRA-FT/bin/python；
参数/绘图回归使用已含 matplotlib 的 /home/linruikang/data/envs/Qwen3VL-HiDe-LLaVA/bin/python。
未安装依赖或修改环境。

远端证据位于 smoke/results/ 下：

- lora-parameter-difference-20261203-cpu/：toy 的 verification.json、record/ 和 oracle；
  legacy-render/verification.json 为旧绘图回归。
- lora-parameter-difference-20261203-gallery/：合成记录、三色标梯度/参数图和 catalog；
  browser-verification.json、test_browser.py 与截图来自本地浏览器验证。

首次测试中的输出目录互含、safetensors 关闭接口及浏览器驱动的相对 URL/折叠区文字读取/
CSP 等问题已分别修正源码或临时测试夹具后复测；不把失败尝试计为通过。
此前 PEFT 配置验证还发现 snapshot 需复制配置并按 save_pretrained 使用 inference_mode=True，
现已修复并回归验证，未修改训练中的 live PEFT 配置。

## 边界

本轮没有启动正式 tune、真实 Qwen 模型或 GPU 任务。新增参数快照的双卡 ZeRO-3
路径未在 GPU 上重跑，CPU 证据不替代该验证。现有六任务旧实验缺少 step1 参数快照，
不能据此生成真实参数差值；必须重新 tune 并保留同次 step1/final。未复用新旧权重、
重启公网服务、修改 main 或推送。预存 cpython-311 缓存保留，本任务 cpython-38 缓存清理。

## 最后兼容性复核

CPU 复现发现 NumPy 不能直接读取 BF16 safetensors。最终 adapter 核对改用 CPU
PyTorch 读取后转为 FP32 比较，单独绘图的路径仍不导入 torch；新增 BF16 adapter
一致和不一致两类回归，并复跑参数差值回归。该修正仅影响训练产物核对。
