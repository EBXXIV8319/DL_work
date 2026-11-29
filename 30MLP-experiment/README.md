# 30MLP 优化器、初始化与激活函数实验

## 运行项目

在装有 PyTorch 和 torchvision 的环境中，进入本目录后运行以下命令。

```bash
python ./train.py && python ./test.py
```

`train.py` 默认依次训练四组，保存各组最后一轮的权重和完整训练集准确率。若某组已有 `net.pt`，则加载该权重并评测训练集。训练配置、批次进度和每轮平均 loss 会追加到该组的 `train.log`。

`test.py` 加载对应权重，在 MNIST 的 10,000 张测试图上评测。测试配置、逐类准确率和总准确率会追加到该组的 `test.log`。每组生成 `result.json`。已有四组的配置、完整日志和分析见 [实验记录](实验记录.md)。

可以用 `--run` 指定一组。

```bash
python ./train.py --run adam_kaiming_relu && python ./test.py --run adam_kaiming_relu
```

## 实验设置

| 实验 | 优化器 | 权重初始化 | 激活函数 | 相对基线的改动 |
| --- | --- | --- | --- | --- |
| `adam_kaiming_relu` | Adam | Kaiming uniform | ReLU | 基线 |
| `sgd_kaiming_relu` | SGD（动量 0.9） | Kaiming uniform | ReLU | 优化器 |
| `adam_xavier_relu` | Adam | Xavier uniform（gain 1） | ReLU | 初始化 |
| `adam_kaiming_gelu` | Adam | Kaiming uniform | GELU | 激活函数 |

各组使用同一个 32 层残差 MLP，隐藏宽度为 128，残差分支缩放系数为 0.1。学习率统一为 `0.001`，偏置初始化为零，损失函数为交叉熵。各组使用种子 42 初始化权重，并用独立的同种子生成器得到相同的批次顺序。用 MNIST 的 60,000 张训练图训练 10 轮，batch size 为 128。优先复用 `../8MLP/data` 中的 MNIST 缓存。

激活函数对照组将输入投影后及残差块内的 ReLU 换成 GELU，沿用基线的 Kaiming 初始化增益。每组使用最后一轮权重评测。

## 历史参考

已有的 `30MLP-mnist` 使用同一模型架构、Adam、Kaiming uniform、ReLU 和学习率 0.001，训练集准确率为 **99.68%**，测试集准确率为 **98.07%**。这是原项目的实测数据。

## 项目结构

```text
30MLP-experiment/
    evaluate.py     # 评测函数
    experiment.py   # 实验配置、日志和结果文件保存
    grad_check.py   # 自定义线性层梯度检查（单独运行）
    linear.py       # 自定义线性层与 32 层残差 MLP
    mnist.py        # 数据集与 DataLoader
    test.py         # 测试入口
    train.py        # 训练入口
    README.md       # 说明文件
    实验记录.md     # 已完成实验的超参数、日志和分析
    results/        # 运行后生成
        <实验名>/   # 含 net.pt、train.log、test.log、result.json
```
