import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class IMTImageCNN(nn.Module):
    def __init__(self):
        super(IMTImageCNN, self).__init__()
        # Sử dụng ResNet18 đã được pre-trained
        self.resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        # Thay thế lớp phân loại cuối cùng (đầu ra 1 node cho phân loại nhị phân)
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_ftrs, 1)

    def forward(self, x):
        return self.resnet(x)
