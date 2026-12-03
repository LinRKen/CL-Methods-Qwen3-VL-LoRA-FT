# LoRA 梯度差值展示验证（2026-12-03）

分支：feat/gradient-difference-view；基点 a6cd64e179a8f31f47394b3065b80c14489c6178。
本轮新增展示内容 comparison / difference，与原三种色标独立组合。默认仍为 comparison。

## 实现

- 原始完整矩阵先逐元素计算 G_after - G_before，再应用对称对数、差值最大绝对值归一化或对称线性色标。
- 保留 before/after 分开展示；列表和大图均有两个并列选择器，URL、筛选、下载、原图链接随选择同步。
- 差值图由独立 CPU renderer 补绘；通过 --difference-run-dir 载入，不重新生成既有对照图。支持旧版不带差值目录的网站。
- 启动时核对 experiment/run、任务、参数名、形状、状态及梯度来源 manifest 哈希，拒绝错误来源；missing 保持缺失，zero 保持全零。
- 页面展示 before/after/差值的原始 max_abs、RMS、P99。差值色标在单个参数/任务内确定；正负表示带符号梯度值增减。
- 现有公网站点继续绑定 IPv4 127.0.0.1:18766，前端同源路径、CSP、application/json 保持；公开 PNG Cache-Control 改为 public, max-age=86400。

## 验证

- 8 项新增 CPU 检查通过：原始相减与先归一化相减的区别、方向、零、缺失、非有限/形状拒绝、三色标、来源绑定、旧站兼容和源文件不变。无 torch 导入。
- 原 14 项色标/renderer/gallery CPU 回归通过。
- 原 comparison 站点 12 项浏览器回归通过；补齐差值后的六任务真实站点 14 组检查通过，覆盖六种组合、并列布局、大图同步、当前图片下载、URL/刷新、筛选/空状态、键盘、手机无水平溢出、非法 URL 恢复及无 JS/console error。
- 预览夹具另有 4 组检查通过，包含零/缺失梯度及公开图片缓存响应头。
- 六任务各 288 参数 × 3 色标，新增 5,184 张 1920×768 PNG，2,128,095,164 字节。全部新图和复用的 5,184 张旧图 SHA-256/尺寸正确；1,728 份差值原始统计与独立重读原始 safetensors 相减结果完全一致。12 个原始梯度文件与记录哈希一致。
- 五个 Python 文件 AST、JS 语法与 git diff --check 通过。人工查看桌面差值样例；未逐张人工检查。

外部验证目录：/home/linruikang/data/smoke/CL/CL-Methods/Qwen3-VL/LoRA-FT/results/gradient-difference-20261203。
绘图控制和完整审计：/home/linruikang/data/results/CL-Methods/Qwen3-VL/LoRA-FT/visualization/launches/gradient-difference-20261203T082041Z。
差值图片根：/home/linruikang/data/results/CL-Methods/Qwen3-VL/LoRA-FT/visualization/heatmaps-gradient-difference-20261203T082041Z/lora-grad-20261202T081534Z-19389574/tune-20261202T081534Z-efe87e78。
浏览器证据保存在本地管理工作区 docs/generated/gradient-difference-20261203/browser-real-csp/。

## 过程记录与边界

首次 CPU 命令误指向不存在的夹具路径，修正后发现 toy 的 job 名不符合 gallery 的 tune-* 布局，仅修测试夹具后最终 8 项全过。首轮外部绘图启动漏传已有 plot-deps 的 PYTHONPATH，六进程均在 import matplotlib 时立即退出，未生成图；新控制目录携带原依赖路径后全部成功，未安装/修改环境。首次真实浏览器命令因临时 SSH 转发退出而连接失败；恢复专用预览转发后，新增 wait_for_function 字符串触发 CSP 的 unsafe-eval 拒绝，改为 Playwright 函数回调后 14 组全过，未放宽生产 CSP。

无训练、梯度复测、模型加载或 GPU 使用；未改原始权重、数据或训练逻辑。代码只合回可视化分支，未合 main、未 push。运行 PID、端口及公网发布核验见外部 server.json/发布记录。
