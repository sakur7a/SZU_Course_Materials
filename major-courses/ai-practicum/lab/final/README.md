# 课程大作业 · 整页作业识别与数据闭环

**[项目主页](https://sakur7a.github.io/SZU_Course_Materials/ai-practicum/lab/final/)** · [交互演示](https://sakur7a.github.io/SZU_Course_Materials/ai-practicum/lab/final/demo.html) · [网页源码](demo/) · [增量训练验证记录](demo/media/validation.csv)

[数据闭环视频](https://sakur7a.github.io/SZU_Course_Materials/ai-practicum/lab/final/#loop-video) 位于闭环主图下方，点击播放。45 秒无声字幕版使用任务 75 的预测和纠错快照、独立选样记录、另一批审校截图与工程验收日志。任务 75 只用于演示反馈入队。

[按主页顺序答辩](https://sakur7a.github.io/SZU_Course_Materials/ai-practicum/lab/final/?talk=1#home) 时，按左右方向键在讲解位置之间切换，视频处可点击播放或按空格键，Home 回到封面。普通主页的键盘操作保持不变。

项目主页按摘要、数据闭环、模型架构、模型训练、评测指标、选样消融、组件贡献、轻量化和发布回滚展开。可点选手写算式核对预测，切换四种测试口径，对照三种采样策略。离线时保留整个 `demo/` 文件夹，直接打开 `index.html`。

进入「交互演示」后可在审校台模拟纠错、切换选样轮次、比较模型版本和测试权重。点击「全屏答辩演示」开始自动导览，左右方向键切换章节，按 F 切换全屏，按 A 播放或停止，按 ? 查看快捷键。

网页用实测截图和预测记录展示流程，无需启动模型或标注服务。任务 #75 展示反馈入队，审校回放与增量训练来自不同批次，均使用公开参考标注模拟修订。发布环节的 30 页验证集用于工程验收，选样对照实验另用 48 页独立测试集。

从 30 页、240 题冷启动。YOLO26n 定位算式，PP-OCRv5 Server 转写，Label Studio 接收异常页面并导出修订。每轮分别训练两个模型，工程验收时比较多种组件组合，通过验证后成对切换版本。

安装 Matplotlib、SciencePlots 和思源宋体 CN 后，运行 [三轮结果脚本](figures/plot_project.py) 和 [组件分析脚本](figures/plot_components.py)。后者用交叉组合复算两种替换顺序的平均贡献，读取实验保存的配对区间，生成四张图与供离线演示使用的 `study.js`。网页字体是思源宋体 CN 的本地子集，见 [字体许可](demo/fonts/OFL.txt)。

~~~bash
python figures/plot_project.py
python figures/plot_components.py
~~~

选样分析使用 [组件交叉](results/组件交叉.csv)、[边际贡献](results/组件边际贡献.csv) 与 [补充对照](results/同种子同预算比较.csv)。[发布后复测](results/发布后48页效果.csv) 中的 48 页复用了测试页，只用于拆解单次发布效果。[早期轻量化](results/轻量化_CPU.csv) 使用同一次 Kaggle CPU 会话的 60 页测试，FP16 只用于存储。[训练策略对比图](demo/media/sampling-design.png) 取自课程报告图 4，比较分层随机、高错页优先与反馈配额。独立确认阶段将高错页优先换为固定均分。

[推理入口](code/inference/run.py) · [训练与选样](code/a100/pages_v2/) · [发布与回滚](code/a100/pages_v2/desk/online/) · [实验账本](results/) · [演示样页](samples/) · [图表](figures/) · [SHA-256 校验](SHA256SUMS.txt)

## 下载与运行

- **[最终代码与四版模型](https://github.com/sakur7a/SZU_Course_Materials/releases/download/ai-practicum-final-20261215/worksheet_final.zip)**（约 755 MiB）。含推理、审校与训练源码、检测和识别权重、配置及示例页。只运行识别时下载这一个包即可。
- [实验复现包](https://github.com/sakur7a/SZU_Course_Materials/releases/download/ai-practicum-final-20261215/worksheet_evidence.zip)（约 73 MiB）。含逐页预测、实验配置、版本记录、标注回流证据及原实验的统计复算脚本。请与模型包分目录解压。

完整解压模型包后，在解压根目录使用 Linux 或 WSL 的 Python 3.10 独立环境。仓库中的 [推理源码](code/inference/) 便于浏览，运行所需的 `assets/` 和 `pinned/` 随模型包提供。

~~~bash
python -m pip install -r requirements.txt
python run.py --check
python run.py --image state/candidate.jpg --version live-462cfb5ebd3b
~~~

自检依次打印四个版本的预测框、转写和置信度。检测框数不等于答对题数。单图测试可替换为自己的整页图片。

| 版本 | 用途 |
| --- | --- |
| `r0` | 30 页冷启动 |
| `r3-feedback` | 高错页优先，第三轮 |
| `r3-quota` | 反馈配额，第三轮，现场识别示例使用此版 |
| `live-462cfb5ebd3b` | 最终发布版，复用反馈配额版检测器，增加重复框过滤并更新识别器 |

离线推理无需标注平台账号。网页审校需独立配置 Label Studio，详见[运行说明](code/inference/README.md)。网页比较前三个版本，最终发布版使用上面的单图命令。训练和现场演示源码依赖额外的数据、服务与运行环境。

## 复核实验

在实验复现包根目录运行下列命令。只需 CPU 和 NumPy，保留 Python 断言。

~~~bash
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
~~~

输出在 evidence/ 下。建议先看[三轮稳健性](results/独立确认_三轮稳健性.csv)、[进化账本](results/独立确认_进化账本.csv)和[审校回放](results/审校回放.csv)。

样页由 [HME100K](https://www.kaggle.com/datasets/cutedeadu/hme100k) 公开手写图合成，公开参考标注用于模拟报错。数字与含字母作业各半时，独立 48 页、16 对种子的末轮整页 F1 为 41.96% 对 36.74%。按候选池 4∶1 加权时，优势消失。训练环境路径已脱敏，完整原始数据和全部中间检查点未分发。第三方软件与数据沿用各自许可。
