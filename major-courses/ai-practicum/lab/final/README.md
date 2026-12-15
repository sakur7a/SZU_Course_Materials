# 课程大作业 · 整页作业识别与数据闭环

从 30 页、240 题冷启动。YOLO26n 定位算式，PP-OCRv5 Server 转写，Label Studio 接收异常页面并导出修订。每轮更新两个模型，通过验证后成对切换版本。

[核心源码](code/a100/pages_v2/) · [训练入口](code/a100/server/code/trial.py) · [实验账本](results/) · [演示样页](samples/) · [实验图表](figures/) · [文件校验](SHA256SUMS.txt)

| 下载 | 内容 |
| --- | --- |
| [实验复现包](https://github.com/sakur7a/SZU_Course_Materials/releases/download/ai-practicum-final-20261215/worksheet_experiments.zip) | 训练和评估源码、配置、逐页预测、版本记录、标注回流证据与统计图表 |
| [离线模型包](https://github.com/sakur7a/SZU_Course_Materials/releases/download/ai-practicum-final-20261215/worksheet_models.zip) | 冷启动、直接挑错与反馈配额三套模型，CPU 推理、审校网页与标注配置 |

## 快速运行

将两个压缩包分别解压到独立目录。仓库内展示源码和结果，完整的预测文件和模型权重在上方下载包中。

在模型包中使用 Linux 或 WSL 的独立 Python 3.10 环境。已有 Torch 或 Paddle 环境时先核对依赖版本。

~~~bash
python -m pip install -r native-requirements.txt
python native.py --check
~~~

命令会依次打印三个版本的预测框、转写与分数。要演示反馈回流，请按模型包内的使用说明配置独立的本机 Label Studio 项目。用第 3 张样页识别时，可以检查字母 D 是否被读成数字 0。请按实际输出选择错误类型。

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
