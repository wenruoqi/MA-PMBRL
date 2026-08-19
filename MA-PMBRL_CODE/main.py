import gym
from collections import namedtuple
import itertools
from itertools import count
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal
import numpy as np
import collections
import random
import matplotlib.pyplot as plt
import SAC as SAC
from model import FakeEnv, PessimisticDynamicsModel
import PMBRL as PMBRL
#add
import math
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple
import gymnasium as gym


sys.path.insert(0, str(Path(__file__).parents[2].absolute()))
from examples.tools.argument_parser import default_argument_parser
from smarts.core.agent import Agent
from smarts.core.agent_interface import AgentInterface, AgentType
from smarts.core.observations import Observation
from smarts.core.utils.episodes import episodes
from smarts.env.utils.observation_conversion import ObservationOptions
from smarts.sstudio.scenario_construction import build_scenarios
# from smarts.sstudio.types import ActorAndMission

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


N_AGENTS = 8 # 与ego数量同步
AGENT_IDS = ["Agent_%i" % i for i in range(N_AGENTS)]
agent_interfaces = {
    agent_id: AgentInterface.from_type(
        # AgentType.Full,
        AgentType.LanerWithSpeed,
        # max_episode_steps=200,
    )
    for agent_id in AGENT_IDS
}

# scenarios=["/home/wrq/SMARTS/scenarios/left_turn"]
scenarios=["/home/wrq/SMARTS-master/scenarios/test_baseline"]
# scenarios=["/home/wrq/SMARTS/scenarios/test_loop"]
env_name= 'test_baseline'      
build_scenarios(scenarios=scenarios)

env = gym.make(
    "smarts.env:hiway-v1",
    # "smarts.env:platoon",
    scenarios=scenarios,
    agent_interfaces=agent_interfaces,
    # headless=True, # 不调用envision
    headless=False,
    # observation_options=ObservationOptions.full,
    observation_options=ObservationOptions.unformatted,
)

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

# 环境和任务相关参数
state_dim = 8 #状态维度
action_dim = 1 #动作维度
action_upper_bound =13.0
action_lower_bound = 0.0  # 动作最大值
num_episodes = 20
Horizon = 5

# 网络和优化器相关参数
hidden_dim = 128 #神经网络隐藏层的维度（神经元数量）
actor_lr = 5e-4 #策略网络（Actor）的学习率
critic_lr = 5e-3 #价值网络（Critic）的学习率
alpha_lr = 1e-3 #自动调节温度参数 alpha 的学习率
target_entropy = -1 #目标熵值，用于自动调节 alpha

#强化学习超参数
real_ratio = 0.5 #真实环境数据与模型生成数据的比例
gamma = 0.98 #折扣因子，控制未来奖励的影响程度
tau = 0.005  # 软更新参数

# 缓冲区和模型相关参数
buffer_size = 10000 #经验回放缓冲区（Replay Buffer）的最大容量
model_alpha = 0.01  # 模型损失函数中的加权权重
rollout_batch_size = 1000 #单次模型推演时生成的样本批量大小
rollout_length = 3  # 推演长度k,推荐更多尝试
model_pool_size = rollout_batch_size * rollout_length #模型生成数据缓冲区的最大容量

agent = SAC.SAC(state_dim, hidden_dim, action_dim, action_upper_bound, actor_lr, critic_lr, alpha_lr, target_entropy, tau, gamma)
# 设置I个智能体
models = {i: PessimisticDynamicsModel(state_dim, action_dim, model_alpha) for i in range(N_AGENTS)}
# 对应的悲观动态转移模型
fake_envs = {i: FakeEnv(models[i]) for i in range(N_AGENTS)}

replay_buffers_nocom = {i: PMBRL.ReplayBuffer(buffer_size) for i in range(N_AGENTS)}

replay_buffers_com = {i: PMBRL.ReplayBuffer(buffer_size) for i in range(N_AGENTS)}
model_pools = {i: PMBRL.ReplayBuffer(model_pool_size) for i in range(N_AGENTS)}
pmbrl = PMBRL.PMBRL(env, agent, fake_envs, replay_buffers_nocom, replay_buffers_com, model_pools, rollout_length, rollout_batch_size, real_ratio, num_episodes, Horizon)

return_list = pmbrl.train()

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('PMBRL on {}'.format(env_name))
plt.show()