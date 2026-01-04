# mypy: ignore-errors

import argparse
import os

import torch

from kago_trainer.agent import Agent
from kago_trainer.env import MahjongEnv
from kago_trainer.train import encode_state


def simulate(model_path=None) -> None:
    env = MahjongEnv()

    STATE_DIM = 8
    ACTION_DIM = 34

    agent = Agent(STATE_DIM, ACTION_DIM)

    if model_path and os.path.exists(model_path):
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location="cpu")

        agent.qnet.load_state_dict(checkpoint["model_state_dict"])
        agent.target_qnet.load_state_dict(checkpoint["target_model_state_dict"])
        agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        agent.epsilon = 0.0
    else:
        raise FileNotFoundError(f"Model file {model_path} not found. Cannot start simulation without a model.")

    agari_games = 0
    total_games = 100
    for _ in range(total_games):
        state = env.reset()
        state = encode_state(state)
        done = False

        while not done:
            # for row in state[0]:
            #     hot = ["", "", "", ""]
            #     for i, x in enumerate(row):
            #         hot[i // 9] += str(int(x))
            #     print(" | ".join(hot))
            valid_actions = env.get_valid_actions()
            # tehai = HaiGroup.from_counter34(env.tehai).to_code().replace("0", "5")
            # print(f"ターン: {env.turn + 1:02d}, 手牌: {tehai}", end=" ")
            action = agent.act(state, valid_actions)
            # print("打:", HaiGroup.from_list34([action]).to_code().replace("0", "5"))

            next_state, _, done = env.step(action)
            next_state = encode_state(next_state)

            state = next_state

        if env.is_agari():
            agari_games += 1

    print(f"和了率: {agari_games / total_games:.2%} ({agari_games}/{total_games})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate DQN agent for Mahjong")
    parser.add_argument("--model", type=str, help="Path to saved model to load", required=True)
    args = parser.parse_args()

    simulate(model_path=args.model)
