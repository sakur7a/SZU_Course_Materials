# 整页手写作业识别与数据闭环

[项目主页](https://sakur7a.github.io/SZU_Course_Materials/ai-practicum/lab/final/) · [45 秒演示视频](https://sakur7a.github.io/SZU_Course_Materials/ai-practicum/lab/final/#loop-video) · [交互审校台](https://sakur7a.github.io/SZU_Course_Materials/ai-practicum/lab/final/demo.html#workbench) · [模型与实验包](https://github.com/sakur7a/SZU_Course_Materials/releases/tag/ai-practicum-final-20261215) · [实验数据](results/)

**YOLO26n** 在整页手写作业上定位算式，**PP-OCRv5 Server** 逐题转写，输出位置（bbox）、文字和置信度。用户点选错读的题目并提交修订建议。经 **Label Studio** 整页审校后，位置和文字标签分别用于训练两个模型。

在[一张含字母的样页](samples/03_含字母_普通.jpg)中，模型把 `D=2k+b` 读成了 `0=2k+b`，识别置信度却达到 **94.0%**。只复查低置信度结果会漏掉这道题。怎样把用户的纠错转成可靠的训练数据？如果每轮只能再标注 6 页，应该优先选哪些作业？

![整页作业识别与数据闭环。用户纠错经审校生成训练标签，反馈分布指导下一轮选页，验证通过后更新模型。](demo/media/loop.png)

## 快速开始

| 目标 | 入口 | 环境 |
| --- | --- | --- |
| 模拟纠错 | [打开示例 A](https://sakur7a.github.io/SZU_Course_Materials/ai-practicum/lab/final/demo.html?box=5#workbench)，点「填入 D=2k+b」并提交 | 浏览器 |
| 本地识别 | [模型包](https://github.com/sakur7a/SZU_Course_Materials/releases/download/ai-practicum-final-20261215/worksheet_final.zip)（755 MiB） | Linux 或 WSL，Python 3.10，CPU |
| 复算实验 | [实验包](https://github.com/sakur7a/SZU_Course_Materials/releases/download/ai-practicum-final-20261215/worksheet_evidence.zip)（73 MiB） | Python 3.10 或 3.11，NumPy，CPU |

在线审校台使用已保存的预测，在浏览器内模拟反馈入队和去重。要运行真实推理，请下载模型包。仓库里的 [code/inference/](code/inference/) 提供源码，模型权重 `assets/` 和固定版本依赖 `pinned/` 随模型包分发。

### 本地识别

下载 `worksheet_final.zip` 后，在 Linux 或 WSL 终端进入下载目录。首次安装依赖需要联网，之后可以离线识别。两个压缩包的校验值见 [SHA256SUMS.txt](SHA256SUMS.txt)。

```bash
unzip worksheet_final.zip -d worksheet_final
cd worksheet_final
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 在同一张作业上检查四个模型版本
python run.py --check

# 用发布版识别一张图片，可将路径替换为自己的作业
python run.py --image state/candidate.jpg --version live-462cfb5ebd3b
```

`--check` 使用 [state/numbers.png](code/inference/state/numbers.png)。每个版本输出一条 JSON，包含版本名 `version`、预测区域数 `count` 和逐题结果 `regions`。以下是发布版对该样页左列第二题的实测输出节选，分数保留四位小数。

```json
{
  "xyxy": [101, 269, 332, 335],
  "score": 0.7478,
  "raw_text": "10-(-25)=35",
  "text": "10-(-25)=35",
  "ocr_score": 0.9205
}
```

`xyxy` 为原图上的左上角和右下角像素坐标。`score` 表示检测置信度，`ocr_score` 表示文字识别置信度。`raw_text` 保留原始转写，`text` 统一空格和运算符。任务目标是按原样转录笔迹，不判断算式是否成立。

| `--version` | 模型来源 | bbox 数 | 同一道题的转写 |
| --- | --- | ---: | --- |
| `r0` | 30 页冷启动 | 10 | 两次都读成 `10-1-251=35` |
| `r3-feedback` | 高错页优先，第三轮 | 8 | 读对了括号，仍重复检测 |
| `r3-quota` | 反馈配额，第三轮 | 9 | 两个 bbox，一次读对、一次读错 |
| `live-462cfb5ebd3b` | 保留配额版检测器，去重并更新识别器 | 7 | 只保留一次 `10-(-25)=35` |

样页共有 8 道题。重复检测会多出 bbox，漏检会减少 bbox，因此 `count` 不能当作正确题数。[查看四版逐题对比](https://sakur7a.github.io/SZU_Course_Materials/ai-practicum/lab/final/demo.html#compare)

<details>
<summary>连接本地 Label Studio，提交真实审校任务（可选）</summary>

1. 启动 Label Studio，创建独立项目，使用 [label-config.xml](code/inference/label-config.xml) 配置标注界面。
2. 在模型包的运行环境中设置 `LABEL_STUDIO_PROJECT` 和 `LABEL_STUDIO_TOKEN`。默认地址是 `http://127.0.0.1:18191`，可通过 `LABEL_STUDIO_URL` 修改。
3. 在模型包根目录运行 `python run.py`，访问 [本地审校台](http://127.0.0.1:18320/)。确保标注服务能够访问该地址。

本地审校台支持前三个版本，发布版用命令行测试。请使用获准处理的脱敏作业，将令牌和原始反馈保留在本地。详见[推理与审校说明](code/inference/README.md)。

</details>

## 识别与反馈流程

![YOLO26n 定位整页算式，按 bbox 裁剪后交给 PP-OCRv5 Server 转写，再将文字关联回原图。](demo/media/architecture.png)

1. **整页识别。** 检测器处理 768 × 768 输入。系统将每个 bbox 向外扩展 2 像素，从原图裁出单题，缩放补边至 48 × 320 像素。识别器提取视觉特征，经 SVTR 编码和 CTC 解码得到文字。
2. **反馈入队。** 纠错建议绑定原图摘要、预测编号、模型版本和预测快照。同一事件重复提交会去重，同页多条报错合并为一个待办。投递失败可以重试。
3. **审校与导出。** 审校人员核对整页，补齐漏检、删除重复 bbox、修正转写。系统把已确认的 bbox 和文字导出为带版本号的数据快照，保留对应的训练清单。
4. **增量训练与发布。** 每轮保留旧样本，加入新标注，从上一版权重继续训练。系统比较不同组件组合，验证通过后整体切换检测器、识别器和阈值，支持回滚。

[视频](demo/media/loop.mp4)中的任务 75 展示纠错入队。另一次[平台回放](results/审校回放.csv)分三轮导出 18 页、144 题，修订内容由公开参考标注模拟。接口调用、训练与验证均实际执行，几段记录来自不同批次。

## 有限标注预算下的选样实验

冷启动模型用 **30 页、240 道不含字母的算式**微调。后续每轮提供 50 页新候选，普通版式和方格版式各 25 页。每种版式含 20 张数字页和 5 张含字母页，各选 3 页。三轮累计新增 18 页、144 题。

### 反馈怎样影响选页

每页的错误数等于漏检、误检和整题错读次数之和。以某种版式为例，如果上一版模型出错最多的 3 页里有 2 张含字母页和 1 张数字页，反馈配额就从这两类候选中分别随机抽 2 张和 1 张。下一轮由本组新模型重新计算名额。

| 策略 | 选页规则 | 要检验的问题 |
| --- | --- | --- |
| 同池随机 | 只按版式分层，每种版式均匀随机选 3 页 | 同样的数据量和训练计划能带来多少收益？ |
| 高错页优先 | 每种版式直接选择错误数最高的 3 页 | 最难的页面是否最值得标注？ |
| 反馈配额 | 按高错页的题型分配名额，再在类内随机选页 | 能否根据错误分布补足薄弱题型？ |
| 固定均分 | 不看报错，每轮固定选 3 张数字页和 3 张含字母页 | 已知两类同等重要时，是否还需要动态反馈？ |

[报告中的三种选样思路](demo/media/sampling-design.png)对应前三行。早期纯数字实验中，高错页优先相对随机的末轮差值为 +1.28 个百分点，95% 配对区间为 [−0.29, +2.93]。因此独立确认阶段用固定均分替换高错页优先，检验动态配额相对固定均分的价值。[早期对照记录](results/配对检验.csv)

### 独立测试结果

三组共享起点，每轮新增 6 页、48 题，检测器训练 16 遍，识别器训练 6 遍。第三轮累计训练 48 页。**另留 48 页、384 题用于测试**，数字页和含字母页各半。测试页不参与选样、调参或发布决策。

| 整页端到端 F1 | 冷启动 | 第一轮 | 第二轮 | 第三轮 |
| --- | ---: | ---: | ---: | ---: |
| 同池随机 | 18.61% | 31.33% | 34.54% | 36.74% |
| 反馈配额 | 18.61% | **36.30%** | **39.78%** | 41.96% |
| 固定均分 | 18.61% | 34.57% | 39.15% | **42.45%** |

- **选样收益。** 反馈配额在 16 对种子中有 14 对胜过同池随机，末轮平均领先 **5.22 个百分点**，95% 配对区间为 [+2.46, +8.18]。与固定均分相比，差值为 −0.50 个百分点，区间为 [−2.44, +1.50]。结果支持补足薄弱题型，尚未证明动态配额优于固定均分。
- **题型差异。** 相比同池随机，含字母页提高 13.98 个百分点，数字页下降 3.55 个百分点。将同一批预测按候选池的数字页与含字母页比例 4∶1 加权后，末轮差值为 −0.04 个百分点。
- **组件贡献。** 在同一种子内交叉替换检测输出与识别器，对两种替换顺序取平均。均衡测试集上的 5.22 个百分点中，识别端贡献 4.81，检测端贡献 0.41。[查看四种组合](https://sakur7a.github.io/SZU_Course_Materials/ai-practicum/lab/final/#attribution)

<details>
<summary>计分方法、置信区间与实验表格</summary>

按检测分数从高到低，将预测 bbox 与尚未配对的参考 bbox 做最大 IoU 匹配，阈值为 0.5。只有位置匹配且规范化后的整串文字完全一致才算命中。

- 整页 F1 = 2 × 命中题数 ÷（预测 bbox 数 + 参考题数）。
- 文字准确率 = 命中题数 ÷ 成功匹配的题数。检测 mAP@0.5 只评估定位。
- 每个种子先汇总全部测试页的计数再计算 F1，最后对种子取平均。对配对种子和按版式、题型分层的测试页共同做 10,000 次 Bootstrap 重采样。差值按未舍入的分数计算。

[逐轮结果](results/独立确认_进化账本.csv) · [逐种子差值](results/独立确认_逐种子差值.csv) · [配对区间](results/独立确认_配对区间.csv) · [三轮稳健性](results/独立确认_三轮稳健性.csv) · [组件互换](results/组件交叉.csv) · [边际贡献](results/组件边际贡献.csv) · [补充对照](results/同种子同预算比较.csv)

</details>

## 工程验证

| 验证任务 | 数据与环境 | 结果 |
| --- | --- | --- |
| [增量训练与发布](demo/media/validation.csv) | 在配额版基础上新增 48 页，累计训练 96 页。A100 上用 30 页验证 | 保留原检测器、过滤重复 bbox 并更新识别器，整页 F1 从 54.43% 提高到 58.50% |
| [发布后组件拆解](results/发布后48页效果.csv) | 同一发布版本，复用 48 页测试样本 | 发布前 41.98%，仅去重 44.22%，再更新识别器 48.55% |
| [早期模型轻量化](results/轻量化_CPU.csv) | 一次 Kaggle CPU 会话，60 页测试 | 移除 OCR 训练辅助头，权重用 FP16 保存、FP32 计算。两模型合计从 209.82 MiB 降到 57.69 MiB，整页 F1 均为 85.45% |

自动发布要求同一验证集上的检测 mAP@0.5 和文字准确率均不下降、整页 F1 严格提高、P95 推理时延不超过当前版本的 1.2 倍，并通过权重校验和样页试识别。上述工程记录使用的模型、数据和用途不同，不能与选样实验的多种子均值直接比较。

## 复算实验与重绘图表

### 从预测复算，无需 GPU

在新终端进入 `worksheet_evidence.zip` 所在目录，与模型包分开解压。以下使用 Python 3.10。请保留 Python 断言，复算脚本会检查数据分区、选样记录和模型版本关系。

```bash
unzip worksheet_evidence.zip -d worksheet_evidence
cd worksheet_evidence
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4
cd a100/pages_v2
python -X utf8 scorelib.py
python -X utf8 analyze.py repeat
python -X utf8 analyze.py shift
python -X utf8 confirm_score.py
python -X utf8 bridge_verify.py
python -X utf8 public_tables.py
python -X utf8 confirm_tables.py
python -X utf8 robustness.py
```

结果写入当前目录下的 `evidence/`。其中 `repeat` 对应 8 对纯数字复验，`shift` 对应 12 对新题型探索，`confirm` 对应 16 对独立确认。核对主结果时，查看 `独立确认_配对区间.csv` 中“独立48页 / 完整测试集 / 第三轮 / 自主反馈配额 / 同池随机”这一行。

### 从仓库重绘网页图表

回到本 README 所在的 `major-courses/ai-practicum/lab/final/` 目录。安装思源宋体 CN 或 SC 的常规与粗体字形。若字体未注册，可将 `SOURCE_HAN_SERIF_DIR` 指向字体文件目录。

```bash
python -m pip install matplotlib==3.9.2 SciencePlots==2.2.2
python figures/plot_project.py
python figures/plot_components.py
python figures/plot_questions.py
```

[补充对照图](figures/plot_questions.py) 展示题型配平、随机序列和稀疏反馈实验。脚本读取 [results/](results/)，更新 [demo/media/](demo/media/) 中的图表和 [study.js](demo/study.js)。组件脚本用四种组合复算平均贡献，置信区间取自已保存的配对统计表。

## 代码索引

| 入口 | 职责 |
| --- | --- |
| [run.py](code/inference/run.py) · [detector.py](code/inference/detector.py) · [cpu.py](code/inference/cpu.py) | 选择模型版本、过滤重复 bbox、裁剪与转写 |
| [service.py](code/inference/loop/service.py) · [labelstudio.py](code/inference/loop/labelstudio.py) · [assets.py](code/inference/loop/assets.py) | 反馈队列、Label Studio 接口、审校快照 |
| [make_data.py](code/a100/pages_v2/make_data.py) · [confirm.py](code/a100/pages_v2/confirm.py) · [trial.py](code/a100/server/code/trial.py) | 合成作业、分配题型名额、训练检测器与识别器 |
| [scorelib.py](code/a100/pages_v2/scorelib.py) · [confirm_score.py](code/a100/pages_v2/confirm_score.py) | bbox 匹配、整页计分、配对重采样 |
| [train_live.py](code/a100/pages_v2/desk/online/train_live.py) · [control.py](code/a100/pages_v2/desk/online/control.py) | 服务器续训、验证和版本切换 |
| [demo/](demo/) · [samples/](samples/) · [figures/](figures/) | 静态主页、交互示例、手写样页与绘图脚本 |

## 数据来源与适用范围

作业页由 [HME100K](https://www.kaggle.com/datasets/cutedeadu/hme100k) 公开手写样本合成，反馈实验依据参考标注模拟报错。数据在图片和规范化算式层面去重，未按学校或书写者隔离。真实课堂的拍摄条件、漏报和误报可能改变结果。

公开包支持本地推理与统计复算。完整复训需另备原始数据、初始权重和训练环境，并调整服务器路径与设备配置。第三方软件、模型和数据沿用各自许可。

<details>
<summary>离线浏览与课堂演示</summary>

保留完整的 [demo/](demo/) 目录，直接打开 `index.html` 即可离线浏览。需要按讲解顺序展示时，使用[答辩入口](https://sakur7a.github.io/SZU_Course_Materials/ai-practicum/lab/final/?talk=1#home)，按左右方向键切换，视频处点击播放或按空格键，Home 回封面。独立的[交互演示](https://sakur7a.github.io/SZU_Course_Materials/ai-practicum/lab/final/demo.html)支持按 A 自动导览、F 全屏、? 查看快捷键。网页使用思源宋体 CN 的本地子集，见[字体许可](demo/fonts/OFL.txt)。

</details>
