# 粤海漫游 · 深圳大学

[打开交互式作品展示](https://sakur7a.github.io/SZU_Course_Materials/computer-graphics/final/) · [桌面程序](code/main.cpp) · [素材与署名](code/assets/CREDITS.txt)

从天人广场的浑天仪出发，在文山湖看夜间倒影，沿南区校道走到致理楼和致远门。模型依据校园底图与照片估计，建筑尺寸、植被位置和光照均为教学近似。

## 在线体验

[《桌上的荔园》](https://sakur7a.github.io/SZU_Course_Materials/computer-graphics/final/#film)用一分钟从微缩沙盘飞入校园。可按六个章节跳转，或查看[新版桌面程序的交互画面与加载实测](https://sakur7a.github.io/SZU_Course_Materials/computer-graphics/final/#studio)。此处源码对应公开基础版。

左右拖动分界线，对照天人广场的夕照和夜景，以及纹理、环境反射、阴影和湖面镜像的作用。拖动致远门时间轴或播放序列，可观察 17:00 至 21:00 的 25 个实机采样。安装 Pillow 后，可用 `python export_figures.py build/szu-campus.exe` 重新导出对照画面。

[独立全景页](https://sakur7a.github.io/SZU_Course_Materials/computer-graphics/final/panorama.html)提供五处机位，拖动环视，滚轮或双指缩放，点罗盘复位。天人广场提供夕照与夜景，其余四处提供日间与夜景。全景页内的南区短片为 18 秒 OpenGL 实机漫游。

浏览器用 WebGL 对六个方向的实机画面重新投影，支持在固定位置环视。为减小下载量，网页按机位载入图像。人物移动、碰撞、实时水波和连续时间轴在原生程序中运行。不同方向独立渲染，反光与动态物体在拼接处可能有轻微差异。

## 获取项目

在安装 Git 的终端运行以下命令，只检出本项目。

```sh
git clone --filter=blob:none --sparse https://github.com/sakur7a/SZU_Course_Materials.git
cd SZU_Course_Materials
git sparse-checkout set major-courses/computer-graphics/final
cd major-courses/computer-graphics/final
```

## Windows 桌面程序

需要 Python 3.10 及以上、CMake、Ninja、支持 C++17 的编译器和 OpenGL 3.3。主程序使用 C++11，资源打包工具使用 C++17。以下示例使用 MinGW-w64 和 vcpkg，请先设置 VCPKG_ROOT 并将匹配的编译器加入 PATH。

```powershell
python restore.py
vcpkg install glad glfw3 glm --triplet x64-mingw-static
cmake -S code -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-mingw-static
cmake --build build --parallel 6
ctest --test-dir build --output-on-failure
.\build\szu-campus.exe
```

六个 ZIP 分别存储不同的模型和纹理。恢复脚本只依赖 Python 标准库，校验 SHA-256 并跳过内容一致的文件，遇到本地修改会停止。预留约 3 GB 空间。原始手绘导览图未分发，程序使用自绘校园地图。移动可执行文件时请一并保留同目录的 assets 和 shaders。

| 操作 | 功能 |
| --- | --- |
| M 或点击右上角轮盘 | 打开校园地图，搜索地名或拼音首字母 |
| 左键拖动、WASD | 调整方向、移动 |
| Ctrl+T、Shift、空格 | 第三人称、奔跑、跳跃 |
| 左上角时钟 | 切换时间、播放昼夜循环 |
| T、Tab、R | 切换阴影、净屏、恢复机位 |

## 代码与素材

- [场景与通行](code/scene/)组织地形、建筑、道路、树木、人物和碰撞面。
- [绘制通道](code/render/)和 [GLSL](code/shaders/)处理材质、局部光源、阴影和水面反射。
- [南区生成器](code/south-source/)使用 NumPy 和 Shapely，角色建模与动作见 [Blender 脚本](code/avatar-source/)。
- [网页](demo/)为静态文件。可运行 `python -m http.server 8080 --directory demo --bind 127.0.0.1` 后访问 http://127.0.0.1:8080/ 。安装 Pillow 后，可用 `python export_views.py build/szu-campus.exe` 从桌面程序重新导出全景。
- 原创程序代码采用 [MIT 许可](LICENSE)。课程框架、第三方依赖、地图数据、纹理和图形标识保留各自的权利与许可。地图数据 © OpenStreetMap contributors，[ODbL](https://www.openstreetmap.org/copyright)。参见[数据来源](code/data/SOURCES.md)与 [Zstandard 许可](code/vendor/zstd/LICENSE)。
