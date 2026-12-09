# 履约有期：跨境包裹时效承诺预测与风险校准

**JASMINE · SHEIN AI 创新挑战赛 F4「包裹何时到」**

[方案报告（PDF，前两页为官方作品说明单）](docs/report.pdf) · [填好的官方 Word 原表](docs/work-description.docx) · [本地验证结果与文件校验值](docs/results.json) · [消融与置信区间](docs/ablation.json)

包裹入仓时，系统预测从支付到签收的总时长。六类模型先估计时效分布，再按服务商校准承诺。在同一批 2,600,288 个本地验证包裹上，校准将严格版 A 从 190.39 降至 109.10，严重超时罚分从 106.27 降至 44.32。

| 指标 | 六模型融合，直接取分位数 | 六模型融合，按服务商校准 |
|---|---:|---:|
| 严格版 A（越低越好） | 190.39 | **109.10** |
| 均值误差 | 54.45 | 62.26 |
| 准时罚分 | 29.67 | 2.51 |
| 严重超时罚分 | 106.27 | 44.32 |

## 复现（Windows PowerShell）

1. 从[比赛官网](https://careers.shein.cn/AI-Challenge?topic=F4)取得有权使用的 F4 题包。克隆代码，将原始 `F4.zip` 放入仓库根目录。公开仓库只提供代码、报告和汇总指标，不分发题包或逐包裹预测。

```powershell
git clone https://github.com/Guo-chunyu/JASMINE-F4-Parcel-ETA.git
cd JASMINE-F4-Parcel-ETA
py -3.13 -m venv .venv
$python = (Resolve-Path .venv/Scripts/python.exe).Path
& $python -m pip install -r requirements-lock-windows-py313.txt
& $python -m pip install --no-deps -e .
$env:F4_ROOT_DIR = (Get-Location).Path
$env:F4_PRIMARY_PYTHON = $python
$env:PYTHONPATH = $env:F4_ROOT_DIR
```

2. 比赛运行使用主环境 Python 3.13.1，加一个 Python 3.12 的 CUDA 工作环境。使用兼容显卡和驱动时：

```powershell
py -3.12 -m venv .venv-gpu
$gpu = (Resolve-Path .venv-gpu/Scripts/python.exe).Path
& $gpu -m pip install -r requirements-lock-gpu-windows-py312.txt
$env:F4_GPU_PYTHON = $gpu
```

3. 从仓库根目录执行。随机种子为 42；本次三折验证用时约 16 小时，最终训练与预测约 6 小时。确认工作盘至少有 20 GiB 可用空间。

```powershell
& $python -m src.data_prep
& $python scripts/run_pipeline.py --stage all --no-cache
& $python scripts/run_v5_ablation_and_ci.py --n-bootstrap 1000
& $python report/generate_report.py
```

没有可用 GPU 时可省略步骤 2，在训练命令末尾追加 `--skip-gpu`。这会走 CPU 路径，不保证与比赛运行逐位相同。

| 运行产物 | 用途 |
|---|---|
| `outputs/submission.csv` | 911,415 行，列为 `pkg_no,pred_hours` |
| `experiments/artifacts/final_calibrated_oof.csv` | 用题包内官方评分脚本复核本地验证成绩 |
| `experiments/artifacts/v5_ablation_ci.json` | 20 组对照与 1,000 次重采样区间 |
| `report/F4_solution_report.pdf` | 由本次运行生成的技术报告；参赛定稿在 [docs/report.pdf](docs/report.pdf) |

## 测试

无需题包即可运行以下两组回归测试：

```powershell
& $python -m pytest tests/test_repair_archive.py tests/test_repair_temporal.py -q
```

完成题包准备、训练及报告生成后，可运行完整测试：

```powershell
& $python -m pytest tests -q
& $python tests_e2e/run_e2e.py --mode full
```

团队分工：一名成员负责全部技术工作；另一名成员负责报告撰写与数据调研。
