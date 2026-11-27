import torch
from linear import Net #网络
from evaluate import evaluate
import torch.optim as optim #优化器
from torchvision import datasets #数据集
from torchvision.transforms import v2 #数据集预处理变换
from pathlib import Path

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    transform = v2.Compose(
        [v2.ToImage(),v2.ToDtype(torch.float32,scale=True)]
    )
    batch_size = 4

    print("Downloading/Loading dataset")
    trainset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )
    trainloader = torch.utils.data.DataLoader(trainset,batch_size=batch_size,shuffle=True,num_workers=8)

    PATH = "./net.pt"
    p = Path(PATH)
    if p.exists():
        print("Weight exists,eval")
        net = Net()
        net.load_state_dict(torch.load(PATH, weights_only=True))
        net = net.to(device)
        evaluate(net,trainloader,device)
    else:
        print("Weight doesn't exists,train and eval")
        train(trainloader,device)

def train(trainloader,device):
    net = Net()
    net = net.to(device)

    criterion = torch.nn.CrossEntropyLoss() #交叉熵损失
    optimizer = optim.SGD(net.parameters(),lr=0.001,momentum=0.9)

    for epoch in range(10):
        running_loss = 0.0
        for i,data in enumerate(trainloader,0):
            inputs,labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = net(inputs)

            loss = criterion(outputs,labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if i % 2000 == 1999:
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}')
                running_loss = 0.0

    print('Finished Training')
    PATH = './net.pt'
    torch.save(net.state_dict(),PATH)

    evaluate(net,trainloader,device)

if __name__ == "__main__":
    main()