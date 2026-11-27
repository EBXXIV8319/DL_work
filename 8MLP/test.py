import torch
from linear import Net
from evaluate import evaluate
from torchvision import datasets
from torchvision.transforms import v2

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    transform = v2.Compose(
        [v2.ToImage(),v2.ToDtype(torch.float32,scale=True)]
    )
    batch_size = 4

    print("Loading dataset")
    PATH = './net.pt'
    net = Net()
    net.load_state_dict(torch.load(PATH, weights_only=True))
    net = net.to(device)

    testset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    testloader = torch.utils.data.DataLoader(testset,batch_size=batch_size,shuffle=False,num_workers=8)

    print("Eval")
    evaluate(net,testloader,device)

if __name__ == "__main__":
    main()