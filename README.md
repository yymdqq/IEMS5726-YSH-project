# 英文垃圾短信识别与误拦截控制：离线后端

适配 Python 3.11 / Windows PowerShell。当前只包含后端，没有前端。
数据从本地读取，不调用付费 API，不下载预训练语言模型，不会修改原数据。

## 1. 本版本包括什么

- 自动识别 UCI 原始 `SMSSpamCollection` 文件、解压后的目录、ZIP，或常见 spam.csv。
- Unicode 规范化、重复短信去重、冲突标签组剔除。
- 固定随机种子的分层划分，约 65% 训练 / 10% 验证 / 10% 阈值选择 / 15% 测试。
- TF-IDF + Logistic Regression 基线，以及随机初始化的小型 TextCNN。
- TextCNN 实时批次进度、轮次指标、早停、最佳模型保存。
- 根据独立阈值选择集，在经验误拦截率约束下尽量提高垃圾短信召回率。
- 最终测试集评估、错误案例、模型比较、训练曲线、混淆矩阵、PR 曲线。
- 单条、交互式、CSV 批量预测，以及后续 Streamlit 可直接调用的 Python API。

`ham` = 正常短信，`spam` = 垃圾短信。正类是 spam。

## 2. 文件放在哪里

将压缩包解压到一个文件夹，例如：

`C:\Users\于沈豪\Desktop\SMS_Spam_Backend`

确认这个文件夹直接包含 `requirements.txt`、`source_code`、`application`。
你的数据仍放在：

`C:\Users\于沈豪\Desktop\sms+spam+collection`

该目录通常包含没有扩展名的 `SMSSpamCollection` 和说明文件 `readme`。
不要把 `readme` 当训练数据，也不需要给 `SMSSpamCollection` 改扩展名。

## 3. 创建独立 Python 3.11 环境，只需做一次

打开 PowerShell，依次执行：

```powershell
cd "C:\Users\于沈豪\Desktop\SMS_Spam_Backend"
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "torch>=2.5,<3" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe --version
```

这里先安装 CPU 版 PyTorch，普通电脑也可完整运行。
不需要激活虚拟环境，因此不需要修改 PowerShell 的脚本执行策略。
如果电脑没有 `py` 命令，但 `python --version` 确实是 3.11，则把创建环境命令改为：

```powershell
python -m venv .venv
```

之后仍然使用 `.\.venv\Scripts\python.exe`，避免调用到原来 WLASL 项目的环境。
安装 PyTorch 时下载较大的安装包是正常现象；数据本身已经在本地。

## 4. 正式训练两个模型

在上述项目目录中执行：

```powershell
.\.venv\Scripts\python.exe .\source_code\train.py --data-dir "C:\Users\于沈豪\Desktop\sms+spam+collection" --models both --epochs 15 --batch-size 64 --device cpu --target-fpr 0.01
```

默认数据路径已经与你提供的路径相同；也可以直接：

```powershell
.\.venv\Scripts\python.exe .\source_code\train.py
```

建议第一次使用完整命令，便于确认参数。

训练过程：读取数据 -> 去重及划分 -> 基线训练 -> CNN 训练 -> 阈值选择 -> 最终测试。
基线模型通常拟合很快，显示三阶段进度；CNN 显示每一轮中的批次进度条。

进度条字段：

- `epoch 1/15`：当前第 1 轮，最多训练 15 轮。
- `batch`：小批次，不是单条短信。
- `loss`：截至当前批次的平均加权损失，越低通常越好。
- `acc`：当前轮训练过程中的累计准确率。
- `val_AP`：验证集 Average Precision，用于选最佳轮次和推荐模型。
- `val_F1`：0.5 阈值下的垃圾短信 F1。
- `val_recall`：0.5 阈值下的垃圾短信召回率。
- `val_ham_FPR`：0.5 阈值下，正常短信被误判为垃圾短信的比例。
- `best checkpoint saved`：本轮验证表现更好，已保存模型。

连续 4 轮没有改进时早停，可能不到 15 轮就完成。这是正常行为。
训练准确率是带 Dropout 的在线统计，验证准确率是固定模型的推理统计，两者不宜逐点机械比较。
终端显示 `COMPLETED`，并生成 `status.json` 中 `status=completed`，表示整条流程完成。

## 5. 先检查能否跑通，可选

如果先想快速检查环境和整个流程，可只训练一轮：

```powershell
.\.venv\Scripts\python.exe .\source_code\train.py --data-dir "C:\Users\于沈豪\Desktop\sms+spam+collection" --epochs 1 --device cpu
```

这是功能检查，不应把一轮结果当最终实验。正式实验重新执行第 4 步即可。
每次训练创建新的独立运行目录，不会覆盖旧结果。

如果目前只想检查数据和传统模型：

```powershell
.\.venv\Scripts\python.exe .\source_code\train.py --models baseline
```

## 6. 结果在哪里

每次运行生成 `outputs\run_日期_时间_编号\`。

| 文件/目录 | 内容 |
| --- | --- |
| `training.log` | 各阶段和各轮日志；批次进度显示在终端，不逐批次重复写入日志 |
| `status.json` | running / completed / interrupted / failed |
| `config.json` | 参数、Python 和依赖版本 |
| `manifest.json` | 推荐模型、相对文件路径、控制阈值和选择依据 |
| `data\train.csv` | 训练短信 |
| `data\validation.csv` | 最佳 CNN 轮次和模型选择使用的短信 |
| `data\calibration.csv` | 仅用于选择判定阈值的短信 |
| `data\test.csv` | 最终测试短信 |
| `models\baseline\model.joblib` | TF-IDF 和逻辑回归模型 |
| `models\cnn\best.pt` | 验证表现最好的 TextCNN |
| `models\cnn\vocabulary.json` | 仅用训练集建立的 CNN 词表 |
| `reports\data_quality.json` | 原始数量、去重、冲突、各划分样本数和源文件 SHA256 |
| `reports\summary.csv` | 两个模型、两种阈值策略的最终测试结果 |
| `reports\cnn_history.csv` | 每轮真实训练与验证指标 |
| `reports\cnn_learning_curves.png` | 学习曲线 |
| `reports\*_threshold_selection.json` | 阈值选择依据、经验约束和校验指标 |
| `reports\*_calibration_threshold_curve.csv` | 阈值选择集上的全部可达操作点 |
| `reports\*_test_predictions.csv` | 每条测试短信的真实标签、预测分数和分类结果 |
| `reports\*_errors.csv` | 误拦正常短信 FP、漏掉垃圾短信 FN 的具体案例 |
| `reports\*.png` | 数据分布、混淆矩阵、PR 曲线和阈值权衡图 |
| `outputs\latest.json` | 最新一次完整成功运行的位置 |

使用记事本查看 JSON/日志，Excel 查看 CSV，图片查看器打开 PNG。
CSV 以 UTF-8 BOM 保存，方便 Windows Excel 打开。

## 7. 如何理解误拦截控制

**误拦截率 FPR = 正常短信被判为 spam 的数量 / 所有正常短信数量。**

`--target-fpr 0.01` 表示：在独立阈值选择集上，要求经验误拦截率不超过 1%，
在满足此约束的阈值中，选择垃圾短信召回率最高的点。
若结果并列，先选更少误拦截，再选更高阈值。判定规则始终是 `score > threshold`。

默认策略：阈值 0.5。控制策略：数据选择出来的阈值。
控制策略不一定提高阈值；默认策略如果本来非常保守，控制策略也可能略微增加误拦截来提高召回。
更严格的目标可以使用 `--target-fpr 0.005`，即 0.5%，或 `--target-fpr 0`。
不要观察测试结果后再反复改目标并挑最好的测试成绩；应事先确定实验设置。

**这不是对未来数据的 1% 保证。** 阈值选择集只有几百条正常短信，最终测试集 FPR 可能超过目标，
需要原样报告。目标 0 也只意味着在阈值选择集上零误拦，不意味着未来永远不会误拦。
`spam_score` 是模型分数，未进行概率校准，不代表真实诈骗概率。
这里的 calibration 指阈值选择，不是概率校准；不是金融或诈骗真实性鉴定系统。

四个划分互不重叠。完全一致的规范化短信已去重，但近似模板短信仍可能残留。
测试集只在模型及阈值确定后评估，不用于训练、早停、推荐模型或选阈值。
推荐模型按验证集 AP 选；不是强行推荐 CNN。传统模型成绩更好是合理结果。

## 8. 训练结束后，输入短信测试

交互式输入，会自动载入最新一次成功运行：

```powershell
.\.venv\Scripts\python.exe .\source_code\predict.py --interactive
```

在 `SMS>` 后输入英文短信，回车。输入 `/quit` 退出。

单条预测：

```powershell
.\.venv\Scripts\python.exe .\source_code\predict.py --text "Can we meet at the library tomorrow?"
.\.venv\Scripts\python.exe .\source_code\predict.py --text "Congratulations! Claim your free prize now!"
```

示例只用于展示输入方式，模型可能预测错误，不能以少数手写例子代替正式评估。

指定 CNN，或使用默认阈值：

```powershell
.\.venv\Scripts\python.exe .\source_code\predict.py --model cnn --interactive
.\.venv\Scripts\python.exe .\source_code\predict.py --model baseline --policy default --interactive
```

指定某个历史运行时，复制终端显示的实际运行目录，不要把下面的占位名称原样执行：

```powershell
.\.venv\Scripts\python.exe .\source_code\predict.py --run-dir ".\outputs\实际运行目录" --interactive
```

CSV 批量检测：

```powershell
.\.venv\Scripts\python.exe .\source_code\predict.py --csv .\sample_data\messages.csv --output .\batch_predictions.csv
```

自己的 CSV 需含 `text`、`message` 或 `v2` 列；也可用 `--text-column` 指定其他列名。
空短信会报错，请先补充或删除空行。训练数据默认自动处理常见编码；预测 CSV 使用 UTF-8。

## 9. 常见问题

- **找不到路径**：确认数据文件夹直接或在子目录中包含 `SMSSpamCollection`。
  也可以把 `--data-dir` 后的值改为该文件的完整路径；含中文和加号均可，用双引号包住。
- **找不到模块**：确认执行的是本项目 `.venv\Scripts\python.exe`，并安装了 requirements。
- **没有 NVIDIA GPU**：无需 GPU，保持 `--device cpu`。
- **训练时电脑卡顿**：加上 `--threads 2 --batch-size 32`。
- **15 轮之前停止**：验证表现触发了早停，正常；终端会显示原因。
- **按 Ctrl+C 中断**：已写完的轮次日志、CSV和最佳模型会保留，状态为 interrupted。
  这个版本不提供断点续训；重新运行会创建新目录。只有完整成功运行才更新 latest。
- **不显示进度条**：直接在 PowerShell 中运行，不要重定向终端输出；若使用编辑器，在其终端运行。
- **CNN 没有超过逻辑回归**：小数据集上很正常，应如实比较，不通过测试集反复调参。
- **中文或新式诈骗短信效果差**：训练数据是较早期的英文 SMS，分布不同，不能保证泛化。
- **搬到另一台电脑加载模型失败**：优先使用训练时相同依赖版本；每次运行 config.json 有版本记录。

## 10. 代码自检

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

检查去重/冲突处理、跨集合无重复、阈值边界与并列分数、约束和召回最优性、中文路径、保存后预测一致性。

## 11. 后续 Streamlit / 课程提交

Streamlit 适合单条检测、批量检测、阈值滑块、模型比较和错误案例展示。
当前先确认本后端能在你的电脑训练和预测，再写前端；接口见 `application/README.md`。

代码按课程要求分为 `source_code` 和 `application`。
训练模型、数据和结果会在运行后生成，没有打包进本代码压缩包。
正式提交前，按教师要求单独提供训练模型下载链接；不要直接把整个 outputs 连同模型压缩提交。
项目仍需完成前端、报告、架构图、视频与 VeriGuide 等课程交付，本代码不等于最终全部交付。

## 数据及方法来源

- Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection. UCI Machine Learning Repository.
  https://archive.ics.uci.edu/dataset/228/sms+spam+collection
  DOI: https://doi.org/10.24432/C5CC84 ; CC BY 4.0。
- PyTorch: https://pytorch.org/
- scikit-learn: https://scikit-learn.org/
- TextCNN inspired by Kim (2014), Convolutional Neural Networks for Sentence Classification:
  https://aclanthology.org/D14-1181/ 。本项目是轻量实现，不声称复现论文结果。
