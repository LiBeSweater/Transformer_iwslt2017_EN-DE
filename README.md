# 手工实现 Transformer：IWSLT-2017 英德翻译任务

## 项目简介

本项目基于 PyTorch手工实现了经典 Transformer 模型（参考论文《Attention Is All You Need》），并以相对小的模型架构在 **IWSLT-2017 English-German (en-de)** 翻译数据集上完成训练与消融验证。项目结构简洁清晰，用户仅需完成数据解压和一键运行脚本，即可启动训练流程，适合学习 Transformer 底层原理或复现基础翻译任务。

### 核心特性

* ✅ 纯手工实现 Transformer 核心模块（多头注意力、位置编码、FeedForward、编码器 / 解码器堆叠等）

* ✅ 适配 IWSLT-2017 en-de 数据集

* ✅ 一键式训练脚本，无需复杂配置

* ✅ 完整的数据预处理流程（分词、词汇表构建、序列 padding 等）

* ✅ 包含AMP，数据最优初始化，标签平滑，梯度裁剪等训练技巧。

## 环境准备

### 1. 依赖环境要求

* Python 3.9
* 其他具体请见requirements.txt

### 2. 环境配置步骤

#### 方式 1：使用 Anaconda（推荐）



```
\# 1. 创建并激活conda环境

conda create -n transformer-translate python=3.9

conda activate transformer-translate

\# 2. 安装PyTorch（以CUDA 12.6为例，根据自身GPU调整）

pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126

\# 3. 安装其他依赖

pip install -r requirements.txt
```

#### 方式 2：使用 pip 直接安装



```
\# 确保Python 3.9已安装

pip install -r requirements.txt
```

> 注：
>
> `requirements.txt`
>
> 已精简核心依赖，仅包含训练必需的包，内容如下：



```
torch==2.8.0
datasets=4.3.0
tqdm=4.67.1
numpy==2.0.2
sentencepiece==0.2.1
matplotlib==3.9.4
transformers==4.57.1
nltk==3.9.2
```

## 数据准备

### 1. 数据集说明

使用 **IWSLT-2017 en-de** 数据集（International Workshop on Spoken Language Translation），包含英德双语平行语料，适合轻量级 Transformer 训练：

* 训练集：约 20 万对英德句子
* 验证集：约 8.8k对句子
* 测试集：约 800对句子

## 训练流程

### 1. 一键启动训练

在项目根目录下，直接运行以下命令，脚本会自动完成预处理、模型训练、验证全流程：

```
bash scripts/run.sh
```

### 2. 脚本执行逻辑说明

`scripts/run.sh` 脚本包含以下核心步骤（无需用户干预）：

1. 解压数据：自动解压`data/iwslt2017-en-de.tar.gz`到`data/`目录

2. 数据预处理：分词、构建词汇表（英文 / 德文各一个）、序列编码与 padding

3. 模型初始化：加载手工实现的 Transformer 模型，设置超参数

4. 训练配置：设置优化器、学习率调度（Transformer 专用 warmup 调度）、损失函数（交叉熵）

5. 训练执行：迭代训练，每轮结束后在验证集评估 BLEU 分数

6. 模型保存：自动保存最优模型（验证集 BLEU 最高）到`results/`目录

## 项目结构说明

```
project/
├── data/                  # 数据目录
│   ├── iwslt2017-en-de.tar.gz  # 数据集压缩包
│── results/				# 训练结果目录
├── scripts/               # 脚本目录
│   └── run.sh             # 一键训练脚本
├── src/                   # 核心代码目录
│   ├── opus-mt-en-de/     # 分词模型
│   ├── data.py            # 数据预处理逻辑
│   ├── model.py           # Transformer模型实现
│   ├── train.py           # 训练主函数
│   └── utils.py           # 工具函数
├── README.md              # 项目说明文档（本文档）
└── requirements.txt       # 依赖包列表
```

## 训练结果说明

### 1. 输出文件

训练完成后，会在以下目录生成关键文件：

* `results/run_base/best_model.pth`：验证集 BLEU 分数最高的模型权重
* `results/run_base/results.json`：包含每轮训练的参数信息以及训练过程信息
* `results/run_base/training_curve.png`：包含训练曲线

### 2. 预期效果

* 训练时间：单 GPU（RTX 4090）约 1小时

## 常见问题解决

### 1. 数据解压失败

* 检查`data/`文件夹下的压缩包名称是否为`iwslt2017-en-de.tar.gz`（需与脚本中的文件名一致）

* 若压缩包损坏，重新下载数据集

### 2. 显存不足

* 降低`batch_size`（如从 64 改为 32 或 16）
* 减小`d_model`

### 3. 依赖包安装失败

* 确保 Anaconda 环境已激活

* 若 PyTorch 安装失败，根据自身 GPU 型号调整安装命令（参考[PyTorch 官方文档]https://pytorch.org/get-started/locally/）

  

## 引用与参考

1. 论文：《Attention Is All You Need》(Vaswani et al., 2017)

2. 数据集：IWSLT-2017 English-German Parallel Corpus 

3. 评估指标：BLEU ，CHRF

4. 框架文档：PyTorch 官方文档 ([https://pytorch.org/docs/stable/index.html](https://pytorch.org/docs/stable/index.html))
