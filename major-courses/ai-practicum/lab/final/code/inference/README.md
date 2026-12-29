# 整页作业识别与数据闭环

## 快速验证

完整解压后，在解压目录打开终端。推荐使用 Linux 或 WSL 的 Python 3.10 独立环境。首次安装依赖需要联网，权重和示例已包含在包内。CPU 识别无需远程训练服务器和标注平台账号。

```bash
python -m pip install -r requirements.txt
python run.py --check
```

程序依次用 r0、r3-feedback、r3-quota 和 live-462cfb5ebd3b 处理 state/numbers.png。每个版本输出一行 JSON，包含模型版本、检测框数量及逐框识别结果。模型加载可能需要数分钟。检测框数不代表正确题数。

## 识别单张作业

```bash
python run.py --image state/candidate.jpg --version live-462cfb5ebd3b
```

可将示例路径替换为本地整页图片。r3-quota 是第三轮反馈配额模型，live-462cfb5ebd3b 是加入预测框去重并更新识别器后的发布版本。

## 可选的网页审校

另行启动本地 Label Studio，使用 label-config.xml 配置独立项目。在运行环境中设置 LABEL_STUDIO_PROJECT 和 LABEL_STUDIO_TOKEN，LABEL_STUDIO_URL 默认指向 http://127.0.0.1:18191 。在相同环境执行 python run.py 后访问 http://127.0.0.1:18320/ 。标注服务须能访问该地址。网页比较前三个版本，发布版可通过上述命令行测试。包内不提供账号和令牌。

## 文件说明

- run.py、cpu.py、detector.py 和 loop/ 提供推理及审校服务。
- assets/ 和 state/models/ 存放权重和模型清单。发布版复用 r3-quota 检测器。
- state/ 提供演示样页和隔离校验数据。
- training/ 收录训练、选样和实验源码。复训需另备数据、训练环境并配置路径。training/pages_v2/defense/ 是现场演示源码，依赖原工作区，请从根目录 run.py 运行本包。
