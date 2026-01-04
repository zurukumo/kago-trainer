# mypy: ignore-errors

import random

from kago_utils.hai_group import HaiGroup
from kago_utils.shanten import calculate_shanten

N_TURNS = 18


class MahjongEnv:
    yama: list[int]
    kawa: list[int]
    tehai: list[int]
    turn: int
    prev_shanten: int

    def reset(self, max_shaneten=1) -> dict:
        """
        自作：
        - 手牌・山・巡目を初期化
        - state（dict等）を返す
        """
        while True:
            self.yama = [i // 4 for i in range(34 * 4)]
            self.kawa = [0] * 34
            random.shuffle(self.yama)
            self.tehai = [0] * 34
            # 14枚配牌
            for _ in range(14):
                self.tehai[self.yama.pop()] += 1
            self.prev_shanten = calculate_shanten(HaiGroup.from_counter34(self.tehai))
            if 0 <= self.prev_shanten <= max_shaneten:
                break
        self.turn = 0
        return self.get_state()

    def step(self, action):
        """
        自作：
        - action: 捨てる牌 index
        - return:
            next_state
            reward
            done
        """
        self.prev_shanten = calculate_shanten(HaiGroup.from_counter34(self.tehai))
        self.tehai[action] -= 1
        if len(self.yama) > 0:
            tsumo = self.yama.pop()
            self.tehai[tsumo] += 1
            self.kawa[action] += 1
        self.turn += 1
        done = self.turn >= N_TURNS or self.is_agari()
        return self.get_state(), self.get_reward(), done

    def get_state(self):
        """
        自作：
        - 現在の状態を表す state（dict等）を返す
        """
        return {
            "tehai": self.tehai,
            "kawa": self.kawa,
        }

    def get_reward(self) -> float:
        """
        自作：
        - 現在の手牌に基づいて報酬を返す
        - 和了: 50.0, 向聴数改善: 2.0, 向聴数悪化: -5.0, 流局: -10.0, 時間経過: -1.0
        """
        if self.is_agari():
            return 50.0  # 和了時の大きな報酬

        current_shanten = calculate_shanten(HaiGroup.from_counter34(self.tehai))

        # 向聴数改善の報酬
        if current_shanten < self.prev_shanten:
            return 2.0

        elif current_shanten > self.prev_shanten:
            return -5.0

        if self.turn >= N_TURNS:
            return -10.0

        return -1.0

    def is_agari(self) -> bool:
        """
        自作：
        - 現在の手牌が和了かどうかを返す
        """
        return calculate_shanten(HaiGroup.from_counter34(self.tehai)) == -1

    def get_valid_actions(self) -> list[int]:
        actions = []
        for i in range(34):
            if self.tehai[i] > 0:
                actions.append(i)
        return actions
