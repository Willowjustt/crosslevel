# CrossLevel 黄瓜病害识别

用一张黄瓜或叶片照片进行八分类。仓库保留了训练和验证脚本、预训练权重、训练好的模型、本地演示和三张样例图。使用样例时无需下载训练集。

## 启动本地演示

在仓库根目录打开终端，使用 Python 3.11 环境。依赖清单中的 PyTorch 和 torchvision 使用 CPU 版本。

```shell
python -m pip install -r requirements.txt
python program/demo_server.py
```

打开 [本地演示页](http://127.0.0.1:8766)，选择样例或上传图片查看分类概率。按 Ctrl+C 停止服务。

## 验证与训练

完整原始图像需另行准备。按[数据划分清单](data/split_manifest.csv)中的 `file` 路径放置图片，在数据集目录下保留 `train`、`val` 和 `test` 三个子目录。

```shell
python source/validate.py --data "数据集目录"
python source/train_cucumber_crosslevel.py --data "数据集目录"
```

第一条命令验证仓库中的 [best.pt](model/best.pt)。第二条命令从预训练权重开始训练，将新结果写入 `source/runs/`。

原项目的[模型记录](model/model_info.json)显示，保留权重的验证集准确率为 94.27%（181/192），历史测试集准确率为 92.15%（176/191）。更多环境和复现细节见[原始说明](README.txt)。
