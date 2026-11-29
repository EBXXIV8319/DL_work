# 30MLP

## 运行项目

在装有 PyTorch 和 torchvision 的环境中，进入本目录后依次执行。

```bash
python ./train.py
python ./test.py
```

- `train.py` 训练模型并用完整训练集评测，训练集准确率严格大于 80% 后保存 `net.pt`。若已有本项目的 `net.pt`，则直接进行训练集评测。训练配置、批次进度、每轮平均 loss 和评测结果会追加到 `train.log`。
- `test.py` 加载本项目的 `net.pt`，用独立的 MNIST 测试集评测，把测试配置、逐类准确率和总准确率追加到 `test.log`。测试集准确率必须严格大于 80%。
- 两个入口都会在终端输出日志。若 `../8MLP/data` 有完整的 MNIST 缓存，直接复用。否则使用本目录的 `data/`，缺少数据时自动下载。
- 可以单独运行 `python ./grad_check.py`，检查自定义线性层的反向传播。

## 模型

模型共 32 个自定义线性层，包括 1 个输入投影层、15 个各含 2 个线性层的残差块，以及 1 个输出层。输入展开为 784 维，隐藏宽度为 128，输出为 10 个 logits。所有线性层都使用本项目的自定义实现，前向直接计算 `x @ weight.T + bias`，反向显式计算输入、权重和偏置的梯度。

每个残差块用 `x + 0.1 * fc2(ReLU(fc1(x)))` 保留恒等路径。采用 Kaiming 均匀初始化和零偏置，无归一化层。默认使用 Adam，学习率为 0.001，batch size 为 128，训练 10 轮，随机种子为 42。

## 项目结构

```text
30MLP/
    evaluate.py     # 评测函数和准确率检查
    grad_check.py   # 自定义线性层梯度检查（单独运行）
    linear.py       # 自定义线性层、残差块和网络
    mnist.py        # MNIST 数据和 DataLoader
    test.py         # 测试入口
    train.py        # 训练入口
    net.pt          # 训练达标后生成的模型权重
    train.log       # 训练配置与日志
    test.log        # 测试配置与日志
    README.md       # 说明文件
```
