import torch
import pandas as pd
import copy
import time
from torch import nn
from torchvision import datasets, transforms
from torchvision.datasets import FashionMNIST
import torch.utils.data as data
from Model import LeNet
import numpy as np
import matplotlib.pyplot as plt
import os



def train_val_data_process():
    train_data = FashionMNIST(root="./data",
                              train=True,
                              transform=transforms.Compose([transforms.Resize(size=28), transforms.ToTensor()]),
                              download=True)

    train_data , val_data = data.random_split(train_data, [round(0.8*len(train_data)),round(0.2*len(train_data))])
    train_dataloader = data.DataLoader(dataset=train_data,
                                   batch_size=128,
                                   shuffle=True,
                                   num_workers=1)
    val_dataloader = data.DataLoader(dataset=val_data,
                                       batch_size=128,
                                       shuffle=True,
                                       num_workers=1)
    return train_dataloader, val_dataloader

def train_model_process(model, train_dataloader, val_dataloader, num_epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    #最优参数
    best_model_wts = copy.deepcopy(model.state_dict())
    #最优精度
    best_acc = 0.0
    #训练集损失
    train_loss_all = []
    #验证集损失
    val_loss_all = []
    #训练集精度
    train_acc_all = []
    #验证集精度
    val_acc_all = []
    since = time.time()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(num_epochs):
        print("Epoch {}/{}".format(epoch + 1, num_epochs))
        print("-" * 10)
        #初始化参数
        train_loss = 0.0
        val_loss = 0.0
        train_acc = 0.0
        val_acc = 0.0
        #训练集，验证样本数
        train_num = 0
        val_num = 0
        model.train()


        for step, (b_x, b_y) in enumerate(train_dataloader):
            b_x, b_y = b_x.to(device), b_y.to(device)
            model.train()
            output = model(b_x)
            pre_lab = torch.argmax(output, dim=1)
            loss = criterion(output, b_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * b_x.size(0)
            train_acc += torch.sum(pre_lab == b_y.data)
            train_num += b_x.size(0)


        for step, (b_x, b_y) in enumerate(val_dataloader):
            b_x, b_y = b_x.to(device), b_y.to(device)
            model.eval()
            with torch.no_grad():
                output = model(b_x)
                pre_lab = torch.argmax(output, dim=1)
                loss = criterion(output, b_y)
                val_loss += loss.item() * b_x.size(0)
                val_acc += torch.sum(pre_lab == b_y.data)
                val_num += b_x.size(0)

        epoch_train_loss = train_loss / train_num
        epoch_val_loss = val_loss / val_num

        epoch_train_acc = train_acc.float().cpu().item() / train_num
        epoch_val_acc = val_acc.float().cpu().item() / val_num

        train_loss_all.append(epoch_train_loss)
        val_loss_all.append(epoch_val_loss)
        train_acc_all.append(epoch_train_acc)
        val_acc_all.append(epoch_val_acc)


        print('TrainEpoch [{}], Train Loss: {:.4f}, Train Acc: {:.4f}'.format(
            epoch + 1, train_loss_all[-1],  train_acc_all[-1]
        ))
        print('ValEpoch [{}], Val Loss: {:.4f}, Val Acc: {:.4f}'.format(
            epoch + 1, val_loss_all[-1], val_acc_all[-1]
        ))
        if val_acc_all[-1] > best_acc:
            best_acc = val_acc_all[-1]
            best_model_wts = copy.deepcopy(model.state_dict())
        time_elapsed = time.time() - since
        print("Training complete in {:.0f}m {:.0f}s".format(time_elapsed // 60, time_elapsed % 60))

    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), "D:\pycode\Pytorchtest\pytorchstudy\LeNet\LeNet_FashionMNIST.pth")
    train_process = pd.DataFrame(data={
        "epoch": np.arange(1, num_epochs + 1),
        "train_loss": train_loss_all,
        "val_loss": val_loss_all,
        "train_acc": train_acc_all,
        "val_acc": val_acc_all
    })
    return train_process


def malplot(train_process):
    # 绘制损失曲线
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_process['epoch'], train_process['train_loss'], 'ro-',label='Train Loss')
    plt.plot(train_process['epoch'], train_process['val_loss'], 'bs-',label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()

    # 绘制精度曲线
    plt.subplot(1, 2, 2)
    plt.plot(train_process['epoch'], train_process['train_acc'], 'ro-',label='Train Accuracy')
    plt.plot(train_process['epoch'], train_process['val_acc'], 'bs-',label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    #模型实例化
    model = LeNet()
    #数据处理
    train_dataloader, val_dataloader = train_val_data_process()
    num_epochs = 20
    train_process = train_model_process(model, train_dataloader, val_dataloader, num_epochs)
    malplot(train_process)
