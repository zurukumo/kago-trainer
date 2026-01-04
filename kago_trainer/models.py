import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding="same")
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding="same")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.conv1(x))
        out = self.conv2(out)
        return F.relu(out + residual)


class MyModel(nn.Module):
    def __init__(self, n_channel: int, n_output: int):
        super(MyModel, self).__init__()
        self.conv1 = nn.Conv1d(n_channel, 128, kernel_size=3, padding="same")
        self.conv2 = nn.Conv1d(128, 256, kernel_size=3, padding="same")
        self.conv3 = nn.Conv1d(256, 512, kernel_size=3, padding="same")
        self.conv4 = nn.Conv1d(512, 1024, kernel_size=3, padding="same")
        self.fc1 = nn.Linear(1024 * 34, 512)
        self.fc2 = nn.Linear(512, n_output)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv1(x))
        out = F.relu(self.conv2(out))
        out = F.relu(self.conv3(out))
        out = F.relu(self.conv4(out))
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = self.fc2(out)
        return out
