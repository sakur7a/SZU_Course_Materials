# Zstandard 1.5.7

内置静态压缩库供校园资源打包器和加载器使用。采用随附的 [BSD 许可](LICENSE)。文件包含上游自带的 xxHash，原始声明保留在合并源码中。运行时不需要安装 DLL 或访问网络。

源码来自 [facebook/zstd v1.5.7](https://github.com/facebook/zstd/archive/v1.5.7.tar.gz)，下载归档的 SHA-256 为 `37d7284556b20954e56e1ca85b80226768902e2edabd3b649e9e72c0c9012ee3`。在上游 `build/single_file_libs` 目录生成本文件。
 
```
python combine.py -r ../../lib -x legacy/zstd_legacy.h -o zstd.c zstd-in.c
```
