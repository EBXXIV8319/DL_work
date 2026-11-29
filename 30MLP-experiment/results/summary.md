# 30MLP 优化器、初始化与激活函数实验结果

学习率统一为 0.001。每组采用最后一轮的权重，loss 为按样本数加权的训练均值。

| 实验 | 优化器 | 初始化 | 激活函数 | 第 10 轮 loss | 训练集准确率 | 测试集准确率 | 训练−测试差 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| adam_kaiming_relu | Adam | kaiming_uniform | RELU | 0.018199 | 99.48% | 97.93% | 1.55 个百分点 |
| sgd_kaiming_relu | SGD（动量 0.9） | kaiming_uniform | RELU | 0.257544 | 92.90% | 93.01% | -0.11 个百分点 |
| adam_xavier_relu | Adam | xavier_uniform | RELU | 0.019920 | 99.52% | 98.06% | 1.46 个百分点 |
| adam_kaiming_gelu | Adam | kaiming_uniform | GELU | 0.016942 | 99.69% | 98.17% | 1.52 个百分点 |

## 对照结果

差值为实验组测试准确率减去基线组测试准确率，单位为百分点。

| 对照 | 实验组 | 基线组 | 差值 |
| --- | --- | --- | ---: |
| 优化器（Adam → SGD） | `sgd_kaiming_relu` | `adam_kaiming_relu` | -4.92 |
| 初始化（Kaiming → Xavier） | `adam_xavier_relu` | `adam_kaiming_relu` | +0.13 |
| 激活函数（ReLU → GELU） | `adam_kaiming_gelu` | `adam_kaiming_relu` | +0.24 |

这组比较使用固定的随机种子和训练预算，表中差异反映本次运行。
