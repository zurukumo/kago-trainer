# mypy: ignore-errors

import random
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class ReplayBuffer:
    def __init__(self, capacity=20000):  # バッファサイズを増加
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.cat(states),
            torch.tensor(actions),
            torch.tensor(rewards, dtype=torch.float32),
            torch.cat(next_states),
            torch.tensor(dones, dtype=torch.bool),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class CNNQNet(nn.Module):
    def __init__(self, input_channels, action_dim):
        super().__init__()

        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.conv6 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.conv7 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.conv8 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.conv9 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.conv10 = nn.Conv1d(64, action_dim, kernel_size=1)

        self.action_dim = action_dim

    def forward(self, x):
        """
        x: (B, C, W) where W=34 (牌の種類数)
        """
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.relu(self.conv5(x))
        x = F.relu(self.conv6(x))
        x = F.relu(self.conv7(x))
        x = F.relu(self.conv8(x))
        x = F.relu(self.conv9(x))
        x = self.conv10(x)
        q_values = torch.diagonal(x, dim1=1, dim2=2)

        return q_values


class Agent:
    def __init__(
        self,
        state_dim,
        action_dim,
        lr=1e-3,
        gamma=0.99,
        epsilon=0.9,  # 初期値を0.9に戻す
        epsilon_min=0.05,  # 最小値を0.05に下げて継続的な探索を促進
        epsilon_rate=0.9999,  # より緩やかな減衰
    ):
        self.qnet = CNNQNet(state_dim, action_dim)
        self.target_qnet = CNNQNet(state_dim, action_dim)
        self.target_qnet.load_state_dict(self.qnet.state_dict())

        self.optimizer = optim.Adam(self.qnet.parameters(), lr=lr)
        self.buffer = ReplayBuffer()

        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_rate = epsilon_rate
        self.action_dim = action_dim

    def act(self, state, valid_actions):
        """
        state: tensor (batch_size, channels, width)
        valid_actions: list[int]
        """
        if random.random() < self.epsilon:
            return random.choice(valid_actions)

        with torch.no_grad():
            q = self.qnet(state)

            # invalid action mask
            mask = torch.full((self.action_dim,), -1e9)
            mask[valid_actions] = 0.0
            q = q.squeeze(0) + mask  # バッチ次元を削除してからマスクを適用

            return q.argmax().item()

    def learn(self, batch_size=32):
        if len(self.buffer) < batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(batch_size)

        q = self.qnet(states)
        q_sa = q.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target_qnet(next_states)
            next_q_max = next_q.max(dim=1).values
            target = rewards + self.gamma * next_q_max * (~dones)
            # 報酬クリッピングで安定性向上
            target = torch.clamp(target, -10.0, 10.0)

        loss = F.mse_loss(q_sa, target)

        self.optimizer.zero_grad()
        loss.backward()
        # 勾配クリッピングで勾配爆発を防ぐ
        torch.nn.utils.clip_grad_norm_(self.qnet.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    def update_target(self):
        self.target_qnet.load_state_dict(self.qnet.state_dict())

    def grow_epsilon(self):
        self.epsilon = min(1.0, self.epsilon / self.epsilon_rate)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_rate)
