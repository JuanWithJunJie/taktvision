# TaktVision

**面向制造业工位的实时 AI SOP 合规检测、节拍（Takt Time）分析与 Web 工业看板系统**

[English README](README.md)

**TaktVision** 是一套完全解耦的工业视觉与工位节拍遥测系统：核心采用**手腕相对归一化 + 时序速度运动学特征（252 维）**、轻量级**膨胀残差一维时序卷积网络（`ActionTCN`）+ ONNX 边缘部署**、零前端依赖的**动态 N 步 SOP 状态机**、基于 **FastAPI + WebSocket** 的现代工业 Web 控制看板，并内置 **xAI Grok（`grok-4.7`）** 产线瓶颈与精益改善诊断。

---

## 核心特性

- **10 秒零硬件启动体验**：无需 GPU 和工业相机，运行 `taktvision serve --demo` 即可在浏览器体验双手工位模拟、动态工序推进、节拍折线、瓶颈耗时与智能诊断全流程。
- **252 维手部相对运动学特征**：以手腕（Landmark 0）为原点并用掌长归一化，同时拼接相邻帧速度差分，显著提升不同机位、距离与操作员身高的泛化能力。
- **ActionTCN + ONNX 边缘推理**：膨胀残差 1D 卷积 + 时序注意力池化，支持 `taktvision export-onnx` 导出 ONNX，在工业现场脱离 PyTorch 轻量化部署。
- **动态 N 步 SOP 工序配置**：在 `config.yaml` 或 Web 界面弹窗中随时增删改工位信息、Takt 节拍目标与任意数量 SOP 步骤，实时热生效。
- **产线工程化闭环**：
  - 支持本地视频上传、USB 摄像头、RTSP 实时流断线自动重连与推理看门狗心跳
  - 精确统计每步耗时、Cycle Time（CT）、Takt 达标率、跨周期偏慢告警与超时跳过
  - 超时自动沉淀困难样本 + Web 端一键「标记样本」，配合 `taktvision ingest` 快速回灌重训
  - MES HTTP JSON 上报与纯离线 HTML+SVG 多工位对比生产报表
- **Grok 产线精益诊断**：配置 `XAI_API_KEY` 后调用 xAI Grok API（默认 `grok-4.7`）对工位节拍、超时和偏慢数据输出改善建议；无外网/未配 Key 时自动回退至本地精益规则引擎。

---

## 快速开始

### 1. 安装基础环境与 Web 看板

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e .
```

### 2. 启动内置模拟工位看板

```bash
taktvision serve --demo
```

浏览器打开 **http://127.0.0.1:8000** 即可查看实时看板、动态 SOP 卡片、CT 折线、HTML 报表与 Grok 诊断。

### 3. 安装真实视频 / 摄像头 / 训练依赖（可选）

```bash
pip install -e ".[vision]"
```

将训练视频放入 `data/videos/`，在 `data/sample_timeline.csv` 标注起止时间后依次执行：

```bash
taktvision extract              # 提取 252 维手部运动学特征 (.npy)
taktvision train --epochs 60    # 训练 ActionTCN 模型
taktvision export-onnx          # 导出 ONNX 边缘部署模型
taktvision serve                # 启动 Web 看板并接入摄像头 / RTSP / 上传视频
```

---

## 常用 CLI 命令

| 命令 | 说明 |
|---|---|
| `taktvision serve [--demo] [--port 8000]` | 启动 FastAPI Web 监控看板 |
| `taktvision extract` | 从视频批量提取 252 维特征 |
| `taktvision train --epochs 60` | 训练膨胀残差 1D-TCN 模型 |
| `taktvision export-onnx` | 导出 ONNX 推理模型 |
| `taktvision ingest [--clean]` | 将困难样本回灌到训练集与标注文件 |
| `taktvision report --output production_report.html` | 生成离线 HTML+SVG 多工位生产报表 |
| `taktvision diagnose` | 对历史运行执行 Grok / 本地精益瓶颈诊断 |

---

## 开启 xAI Grok 云端诊断

```powershell
$env:XAI_API_KEY="xai-..."
taktvision serve --demo
```

也可直接在 Web 看板的「Grok 产线智能诊断」输入框中填写本次会话的 `XAI_API_KEY`（不会写入配置文件）。

---

## 测试

```bash
pip install -e ".[dev]"
pytest -v
ruff check src tests
```

---

## 开源协议

基于 [MIT License](LICENSE) 开源。
