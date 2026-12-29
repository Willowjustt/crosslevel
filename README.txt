CrossLevel 黄瓜八分类 - 精简提交版

一、目录
source/cucumber_crosslevel_modules.py  模型分类头
source/train_cucumber_crosslevel.py    训练入口
source/train_config.yaml               固定训练配置
source/validate.py                     正式验证集评估入口
source/inputs/yolo11n-cls.pt            初始预训练权重
model/best.pt                          提交的保留权重
model/model_info.json                  类别、模型指标与权重标识
program/                              本机演示页面与服务
program/assets/                       3张已有验证样例
requirements.txt                      已核对的依赖版本
数据划分清单位于data/split_manifest.csv。

二、环境
使用Windows、Python 3.11.16及requirements.txt中的版本。
在对应环境安装依赖：python -m pip install -r requirements.txt
若默认包索引没有+cpu版本，请使用PyTorch提供对应版本的CPU轮子。
Python、依赖安装包及完整1,275张原始图片不包含在本包中。
原始图片需按data/split_manifest.csv准备，保留原划分，不重新随机分组。
数据集目录下应有train、val、test，各自包含八个类别目录。

三、训练（在本包目录执行）
python source/train_cucumber_crosslevel.py --data "数据集目录"
直接开始训练，不再需要--train开关。
480输入、seed44、batch16、最多60轮、patience15、4计算线程、workers=0。
日志、最佳权重和末轮权重由Ultralytics正常保存到source/runs/。
重复运行会使用新目录，保留模型model/best.pt不会被覆盖。
按Ctrl+C终止训练；本版无STOP文件管理、自动续跑和自动温控。
该命令从预训练权重开始新训练，不是严格断点续训。

四、验证提交权重
python source/validate.py --data "数据集目录"
默认只评估val，不训练，不评估测试集。已实际运行得到94.27%。
验证新训练权重：
python source/validate.py --data "数据集目录" --weights "新权重路径"
固定同一数据、环境与配置有助于复现；重训仍可能受硬件和数值计算影响。
历史日志最高94.79%，保留权重复测94.27%，既有测试集92.15%，不得混用。

五、演示
python program/demo_server.py
浏览器打开http://127.0.0.1:8766；在终端按Ctrl+C停止服务。
Windows也可双击program/start_demo.cmd；要求python指向准备好的环境。
可设置CUCUMBER_PYTHON指定解释器，CUCUMBER_PORT修改服务端口。
推理仅在本机进行，不会向外部服务发送图片；不保存日常推理调试记录。
演示界面只提供整图分类与概率，不提供病斑框或实时热力图。

六、提交说明
本包只含训练、正式验证及演示所需内容，不包含我们的日常测试脚本、
实验监督程序、旧代码副本、暂停控制、FP32逐轮核查文件或实验历史日志。
模型结构、损失、分类头初始化和训练配置保持不变。
PyTorch、Ultralytics为第三方依赖，应遵守其许可，不作为自研模块申报。
