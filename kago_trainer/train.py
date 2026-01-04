# mypy: ignore-errors

import argparse
import os

import torch

from kago_trainer.agent import Agent
from kago_trainer.env import MahjongEnv


def encode_state(state) -> torch.Tensor:
    """
    自作：
    - state をモデル入力用の tensor に変換して返す
    """
    # 手牌の表現（4枚まで）
    x = torch.zeros((1, 8, 34), dtype=torch.float32)

    # 手牌情報（チャンネル0-3）
    for c in range(4):
        for w in range(34):
            if state["tehai"][w] > c:
                x[0, c, w] = 1.0

    # 河の情報（チャンネル4-7）
    for c in range(4):
        for w in range(34):
            if state["kawa"][w] > c:
                x[0, 4 + c, w] = 1.0
    return x


def train(model_path=None) -> None:
    env = MahjongEnv()

    STATE_DIM = 8
    ACTION_DIM = 34

    agent = Agent(STATE_DIM, ACTION_DIM, lr=5e-4, gamma=0.95)

    # 開始エピソードを初期化
    start_episode = 1

    # モデルを読み込み（指定された場合）
    if model_path and os.path.exists(model_path):
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location="cpu")

        agent.qnet.load_state_dict(checkpoint["model_state_dict"])
        agent.target_qnet.load_state_dict(checkpoint["target_model_state_dict"])
        agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        agent.epsilon = checkpoint["epsilon"]
        start_episode = checkpoint["episode"] + 1

        print(f"Model loaded! Resuming from episode {start_episode}")
        print(f"Epsilon: {agent.epsilon:.4f}")
    else:
        if model_path:
            print(f"Model file {model_path} not found. Starting from scratch.")

    NUM_EPISODES = 100000
    TARGET_UPDATE = 200  # 更新頻度を下げる
    BATCH_SIZE = 16  # バッチサイズを小さくして安定性向上
    MIN_BUFFER_SIZE = 200  # より多くのデータを蓄積してから学習開始

    step_count = 0
    reward_sum = 0.0
    improvements = 0
    degradations = 0
    agaris = 0
    max_shanten = 0

    for episode in range(start_episode, start_episode + NUM_EPISODES):
        state = env.reset(max_shaneten=max_shanten)
        state = encode_state(state)
        done = False

        while not done:
            valid_actions = env.get_valid_actions()
            action = agent.act(state, valid_actions)

            next_state, reward, done = env.step(action)
            next_state = encode_state(next_state)

            if reward == 2.0:
                improvements += 1
            elif reward == -5.0:
                degradations += 1
            elif reward == 50.0:
                agaris += 1

            agent.buffer.push(state, action, reward, next_state, done)

            # 十分なデータが蓄積されてから学習を開始
            if len(agent.buffer) >= MIN_BUFFER_SIZE:
                loss = agent.learn(BATCH_SIZE)
            else:
                loss = None

            state = next_state
            reward_sum += reward
            step_count += 1

            if step_count % TARGET_UPDATE == 0:
                agent.update_target()

        if reward < 0:
            agent.decay_epsilon()
        else:
            agent.grow_epsilon()

        if episode % 100 == 0:
            avg_reward = reward_sum / 100
            avg_loss = "N/A" if loss is None else f"{loss:.4f}"
            print(
                f"episode={episode:4d} max_shanten={max_shanten} avg_reward={avg_reward:.2f} epsilon={agent.epsilon:.3f} loss={avg_loss} "
                f"improvements={improvements} degradations={degradations} agaris={agaris}"
            )

            if reward_sum > 0:
                max_shanten += 1
            else:
                max_shanten = max(0, max_shanten - 1)

            reward_sum = 0.0
            improvements = 0
            degradations = 0
            agaris = 0

        # 1000エピソードごとにモデルを保存
        if episode % 1000 == 0:
            # modelsディレクトリを作成（存在しない場合）
            os.makedirs("models", exist_ok=True)

            # モデルを保存
            model_path = f"models/dqn_model_episode_{episode}.pt"
            torch.save(
                {
                    "episode": episode,
                    "model_state_dict": agent.qnet.state_dict(),
                    "target_model_state_dict": agent.target_qnet.state_dict(),
                    "optimizer_state_dict": agent.optimizer.state_dict(),
                    "epsilon": agent.epsilon,
                    "buffer_size": len(agent.buffer),
                },
                model_path,
            )
            print(f"Model saved: {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DQN agent for Mahjong")
    parser.add_argument("--model", type=str, help="Path to saved model to resume training from")
    args = parser.parse_args()

    train(model_path=args.model)
