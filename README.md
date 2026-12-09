# 非凸保边图像去噪项目

本项目比较平滑 TV 凸模型与对数梯度非凸模型，并研究非凸模型的初值敏感性、凸热启动和多阶段延续策略。当前实现限定为灰度图像、加性高斯噪声、已知干净参考图像和光滑无约束优化。

## 项目结构

```text
project/
├─ configs/                 # 可复现实验配置
├─ data/raw/validation/     # 仅用于选择参数的干净图像
├─ data/raw/test/           # 仅用于最终评价的干净图像
├─ data/processed/          # 预留的固定预处理数据目录
├─ experiments/             # 导数检查与 A/B/C 三组实验
├─ results/dev/             # smoke 配置产生的开发结果
├─ results/final/           # final 配置产生的正式结果
├─ src/                     # 模型、算子、求解器与评价指标
└─ tests/                   # 核心单元测试
```

`data/raw/` 为空时，实验自动使用代码生成的分块常值图和渐变阶跃图，因此可以先验证程序，再加入 BSDS500 等自然图像。

## 环境

建议使用 Python 3.10–3.12：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

当前代码不依赖 notebook，所有正式结果均由命令行脚本生成。

## 推荐运行顺序

从项目根目录执行：

```powershell
python -m unittest discover -s tests -v
python -m experiments.check_derivatives --config configs/smoke.json
python -m experiments.run_smoke --config configs/smoke.json
python -m experiments.tune_parameters --config configs/smoke.json
```

确认以上命令通过后，再运行：

```powershell
python -m experiments.tune_parameters --config configs/final_experiment.json
python -m experiments.exp_a_models --config configs/final_experiment.json
python -m experiments.exp_b_initialization --config configs/final_experiment.json
python -m experiments.exp_c_continuation --config configs/final_experiment.json
```

也可以按依赖顺序一键运行：

```powershell
python -m experiments.run_final --config configs/final_experiment.json
```

如果已经完成调参且 `results/final/raw/selected_parameters.json` 存在，可复用参数：

```powershell
python -m experiments.run_final --config configs/final_experiment.json --skip-tuning
```

正式配置默认规模较大。第一次运行前，建议先把 `final_experiment.json` 中的 `max_images`、`repeats` 和 `max_iter` 调小，确认预计耗时后再恢复。

## 数据放置

将验证图像放入 `data/raw/validation/`，测试图像放入 `data/raw/test/`。程序会：

1. 转成灰度；
2. 缩放到配置中的正方形尺寸；
3. 归一化至 `[0,1]`；
4. 根据固定种子添加不截断的高斯噪声。

正式文件清单保存在 `configs/data_split.json`。参数选择只使用其中3张 validation 图，不使用合成图；实验 A 使用2张合成图和6张 test 图；实验 B/C 使用清单中固定的1张合成图和3张代表性 test 图。不要在看到结果后替换测试图像。

`tune_parameters.py` 生成的 `results/final/raw/selected_parameters.json` 会被后续正式脚本自动读取，因此不需要手工复制参数。

## 模型与边界条件

- `SmoothTVModel`：平滑各向同性 TV 凸基准；
- `LogGradientModel`：对数梯度非凸主模型；
- `InterpolatedModel`：`(1-t) F_C + t F_N` 延续模型；
- 差分使用前向差分，最后一行和最后一列的外法向差分为零；
- 梯度和 Hessian–向量积严格使用同一差分算子及其伴随。

`modified_newton` 会显式构造稠密 Hessian，仅用于 16×16 或 32×32 小图机制实验，不应直接用于 128×128 正式全量实验。

## 主要输出

- `results/dev/`：`smoke.json` 产生的导数检查、调试表格、图片和运行摘要；
- `results/final/`：`final_experiment.json` 产生的参数选择与 A/B/C 正式结果；
- 两套配置通过 `output_dir` 自动隔离，不应手动混合结果。

图像显示时会截断到 `[0,1]`，但优化、目标值、梯度和默认质量指标均使用未截断的原始优化变量。

