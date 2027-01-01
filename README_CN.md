<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/art/midnight.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/art/sunset.svg" />
  <img src="docs/art/sunset.svg" width="100%" alt="TaktVision · 夜班里的屏幕检测工位" />
</picture>

[English](README.md) · **[演示](#快速上手)** · [报表](#找出慢工序) · [摄像头](#接入真实视频)

**TaktVision** 跟踪双手动作，把一个装配周期拆成取料、撕膜、检测和放料四段。即使整件产品赶上了 12 秒的节拍，你也能从报表里看出，哪件产品在外观检测上多花了时间。

## 快速上手

先跑一台模拟工位。需要 Python 3.10 及以上版本，推荐 3.11。无需摄像头、GPU 或 API 密钥。Windows 用户在 PowerShell 里把 `source` 那一行换成 `.\.venv\Scripts\Activate.ps1`。

```bash
git clone https://github.com/JuanWithJunJie/taktvision.git
cd taktvision
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
taktvision serve --demo
```

等工位跑完几轮，打开[节拍报表](http://127.0.0.1:8000/api/report)，刷新即可查看新结果。在[当前工位状态](http://127.0.0.1:8000/api/state)里找到 `is_demo: true` 和 `backend: "demo-simulator"`，就说明模拟器已启动。

> [!NOTE]
> 当前仓库缺少看板首页文件 `src/taktvision/web/static/index.html`，直接访问 `/` 会返回 HTTP 500。可以直接打开上面的报表、工位状态或[交互式 API 文档](http://127.0.0.1:8000/docs)。

## 找出慢工序

按[默认配置](config.yaml)，工位每 12 秒要完成一件，外观检测分到 3.5 秒。[模拟器](src/taktvision/perception/video_source.py)每逢第三个周期就会拉长检测动作。对照状态里的 `recent_events` 和 `summary.cycle_times_sec`，看看第三件发生了什么。

| 一次模拟实测 | 第 1 件 | 第 2 件 | 第 3 件 | 第 4 件 |
| --- | ---: | ---: | ---: | ---: |
| OP3 外观检测（秒） | 2.93 | 3.20 | **4.59** | 2.88 |
| 整个周期（秒） | 8.55 | 8.63 | **11.12** | 8.50 |

四件都赶上了节拍。只看总数，很容易漏掉第三件的检测比第二件多花了 **1.39 秒**。

- **节拍达成率** `takt_adherence_pct` 表示已完成的周期中，有多少在目标时间内结束。
- **步骤通过率** `pass_rate_pct` 按确认完成和超时的步骤数计算，不能用来判断屏幕良率。
- **模拟器** 提供动作标签，每次计时会略有差异。评估识别准确度需要另备标注视频。

在另一个终端进入同一目录，激活虚拟环境，就能导出带图表的 HTML 报告或运行诊断。加上 `--run-dir runs/<run_id>` 可只看某次运行。

```bash
taktvision report --output station.html
taktvision diagnose
```

## 接入真实视频

准备自己的训练视频和标注。视频放入 `data/videos/`，在 [CSV 样例](data/sample_timeline.csv) 中按动作填写时间段。`step_code` 和 `label` 应与 [config.yaml](config.yaml) 里的步骤一致。

```csv
video_name,step_code,label,start_sec,end_sec
sample.mp4,OP1,pick_unit,0.0,2.5
sample.mp4,OP2,peel_film,2.5,5.3
```

按 Ctrl+C 停掉演示。将配置里的 `model.backend` 指定为 `onnx`，避免默认的 `auto` 在缺少模型文件时回退到模拟器。

```bash
python -m pip install -e ".[vision]"
taktvision extract
taktvision train --epochs 60
python -m pip install onnx onnxscript
taktvision export-onnx
taktvision serve
```

在 [API 文档](http://127.0.0.1:8000/docs)中展开 `POST /api/control/start`，请求体填写 `{"source":"0"}` 以使用第一台 USB 摄像头，也可以换成本地视频路径或 RTSP 地址。检查 `/api/state` 中的后端是否为 `onnxruntime-tcn`。

使用 PyTorch 时，保留 `artifacts/tcn_sop.pt`，后端选 `pytorch`，跳过 ONNX 的安装和导出。两种方式都需要 `artifacts/model_meta.json`。

## 工作原理

1. **提取动作。** MediaPipe 每只手跟踪 21 个关键点。以手腕为原点，按手掌尺度归一化，双手坐标加上帧间速度共 252 维。
2. **识别工序。** [ActionTCN](src/taktvision/modeling/tcn.py) 读取连续多帧的特征，[预测器](src/taktvision/modeling/predictor.py)对各动作的分数做平滑处理。
3. **记录用时。** SOP 状态机检查置信度、连续命中帧数、冷却和超时条件。步骤数量和顺序都可调整，也可用 `PUT /api/config` 提交完整配置。
4. **复盘异常。** 通过 `/ws/telemetry` 订阅实时数据，通过 `/stream/video` 查看真实视频。调用 `POST /api/control/mark-sample` 标记样本，核对标签后运行 `taktvision ingest` 回灌。

### 数据去向

建议只在本机开放 API。未设置 `XAI_API_KEY` 时，诊断使用本地规则。若启用 Grok 并设置该密钥，发起诊断时会将工位指标和近期事件发送给 xAI。MES 回调默认关闭，开启后会向指定地址发送完工数据。请勿提交密钥和产线数据。

### 常用命令

| 命令 | 用途 |
| --- | --- |
| `taktvision --config station.yaml serve --demo` | 用指定配置启动模拟工位 |
| `taktvision extract --video FILE` | 提取指定视频的动作特征 |
| `taktvision train --epochs 60` | 训练时序模型 |
| `taktvision export-onnx` | 导出 ONNX 模型 |
| `taktvision ingest` | 回灌待处理样本 |
| `taktvision report --output station.html` | 导出离线报表 |
| `taktvision diagnose` | 运行瓶颈诊断 |

### 开发与测试

```bash
python -m pip install -e ".[dev]"
python -m pytest -v
ruff check src tests
```

---

[Jero](https://github.com/JuanWithJunJie) · [MIT 许可](LICENSE) · 想了解工厂里的 AI 术语，可以从 [30 天 AI 术语科普营](https://github.com/JuanWithJunJie/30-AI-) 开始。
