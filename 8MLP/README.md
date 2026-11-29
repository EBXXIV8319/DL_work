# 运行项目
在本目录下运行`python ./train.py`来进行训练以及在训练集上评测，若已有`net.pt`则直接评测，日志追加到'train.log'

在本目录下运行`python ./test.py`来导入`net.pt`并在测试集上评测，日志追加到'test.log'
# 项目结构
```
8MLP
    evaluate.py     #评测函数
    grad_check.py   #梯度检查(单独运行)
    linear.py       #线性层
    test.py         #测试脚本
    train.py        #训练脚本
    net.pt          #模型权重
    README.md       #说明文件
    *.log           #训练与测试超参数与日志

```