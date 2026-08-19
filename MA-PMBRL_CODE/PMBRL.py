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
import model as model
# from smarts.sstudio.types import ActorAndMission

from smarts.core.observations import Observation
from smarts.core.utils.episodes import episodes
from smarts.env.utils.observation_conversion import ObservationOptions
from smarts.sstudio.scenario_construction import build_scenarios
import math
from typing import Dict, List, NamedTuple, Optional, Tuple
from TrainState import Assignment
from smarts.core.agent_interface import AgentInterface, NeighborhoodVehicles

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
# 环境和任务相关参数
action_upper_bound =13.0
action_lower_bound = 0.0
N_AGENTS = 8 # 与ego数量同步
AGENT_IDS = ["Agent_%i" % i for i in range(N_AGENTS)]

   
class PMBRL:
    def __init__(self, env, agent, fake_envs, env_pools_nocom, env_pools_com , model_pools,
                 rollout_length, rollout_batch_size, real_ratio, num_episode, Horizon):
        self.env = env
        self.agent = agent
        self.fake_envs = fake_envs
        self.replay_buffers_nocom = env_pools_nocom
        self.replay_buffers = env_pools_com
        self.model_pools = model_pools
        self.rollout_length = rollout_length
        self.rollout_batch_size = rollout_batch_size
        self.real_ratio = real_ratio
        self.num_episode = num_episode
        self.Horizon = Horizon

    def emergency_braking(self, obs, safety_distance=5.0, braking_value=-3.0):
        """
        紧急制动系统，当车辆与前方物体距离过近时触发制动。
        :param obs: 观测值，包含状态信息
        :param safety_distance: 安全距离阈值
        :param braking_value: 紧急制动的加速度
        :return: 是否触发制动，以及制动动作
        """
        # 提取观测值中的相关信息， obs[5] 表示前方车辆距离，obs[0] 表示当前速度
        distance_to_object = obs[5]
        current_speed = obs[2]

        if distance_to_object < safety_distance and current_speed > 0:  # 距离过近且速度大于0
            print(f"Emergency braking triggered! Distance: {distance_to_object}")
            return True, braking_value
        return False, None

    def take_safe_action(self, single_obs, policy_act, safety_distance=5.0):
        """
        集成策略网络输出和紧急制动系统。
        """
        # 检查是否触发紧急制动
        emergency, braking_value = self.emergency_braking(single_obs, safety_distance)
        if emergency:
            action = (braking_value, 0)  # 设置制动加速度
        else:
            # 将策略网络输出动作[-1,1]映射到环境动作空间
            ac = (action_upper_bound - action_lower_bound) / 2 * (np.clip(policy_act[0], -1, 1) + 1) + action_lower_bound
            action = (ac, 0)
        return action


    def rollout_model(self):
        for agent_id in AGENT_IDS: 
            k = int(agent_id.split('_')[-1]) # 提取编号
            observations, _, _, _, _ = self.replay_buffers[k].sample(self.rollout_batch_size) # 从第K个agentd 真实环境经验池中采样一批初始状态,返回（obs, action, reward, next_obs, done），其他数据不需要所以用_忽略
        
            for init_obs in observations: #对这一批起点状态逐个做 rollout，总共会做 rollout_batch_size 条短轨迹。
                obs = init_obs
                for i in range(self.rollout_length):  # 每条轨迹做 rollout_length 步
                    action = self.agent.take_action(obs) #用当前策略网络选择动作
                    reward, next_obs = self.fake_envs[k].step(obs, action) #用学到的环境动态模型预测下一个状态和奖励
                    self.model_pools[k].add(obs, action, reward, next_obs, False) #将生成的（obs, action, reward, next_obs, done）存入第K个agent的模型生成数据池，done设为False
                    obs = next_obs
                    if done:
                        break
                  
    def update_agent(self, policy_train_batch_size=64):
        env_batch_size = int(policy_train_batch_size * self.real_ratio)
        model_batch_size = policy_train_batch_size - env_batch_size
        for epoch in range(10):
            for agent_id in AGENT_IDS: 
                # print("agent_id",agent_id)
                k = int(agent_id.split('_')[-1])# 提取编号
                env_obs, env_action, env_reward, env_next_obs, env_done = self.replay_buffers[k].sample(env_batch_size)
                env_action = np.array(env_action)
                if env_action.ndim == 0:  # 如果 action 是标量
                    env_action = env_action[np.newaxis]  # 转换为一维数组
                if env_action.ndim == 1:  # 如果 action 是一维
                    env_action = env_action[:, np.newaxis]  # 扩展维度
                if self.model_pools[k].size() > 0:
                    model_obs, model_action, model_reward, model_next_obs, model_done = self.model_pools[k].sample(model_batch_size)
                    model_action = np.array(model_action)
                    if model_action.ndim == 0:  # 如果 action 是标量
                        model_action = model_action[np.newaxis]  # 转换为一维数组
                    if model_action.ndim == 1:  # 如果 action 是一维
                        model_action = model_action[:, np.newaxis]  # 扩展维度
                    obs = np.concatenate((env_obs, model_obs), axis=0)
                    action = np.concatenate((env_action, model_action), axis=0)
                    next_obs = np.concatenate((env_next_obs, model_next_obs), axis=0)
                    reward = np.concatenate((env_reward, model_reward), axis=0)
                    # print(f"next_obs type: {type(next_obs)} content: {next_obs}")
                    # print(f"reward type: {type(reward)} content: {reward}")
                    # print(f"env_done type: {type(env_done)} content: {env_done}")
                    # print(f"model_done type: {type(model_done)} content: {model_done}")  
                    # 提取所有与 agent_id 相关的done数据
                    fixed_env_done = []
                    for done in env_done:  # 遍历 tuple 中的每个字典
                        fixed_done = done.copy()  # 复制原字典
                        for agent_id in AGENT_IDS:
                            if agent_id not in fixed_done:  # 如果键不存在，补全默认值
                                # print(f"Warning: {agent_id} not found in done. Adding default value False.")
                                fixed_done[agent_id] = False
                        fixed_env_done.append(fixed_done)

                    env_single_done = tuple(done[agent_id] for done in fixed_env_done)
                    done = np.concatenate((env_single_done, model_done), axis=0).astype(np.float32)
                    # print(f"model_obs shape: {model_obs.shape}")
                    # print(f"env_action shape: {env_action.shape}")
                    # print(f"model_action shape: {model_action.shape}")
                    # print(f"env_single_done type: {type(env_single_done)} content: {env_single_done}")
                    # print(f"model_done type: {type(model_done)} content: {model_done}")  

                else:
                    # 提取所有与 agent_id 相关的done数据
                    env_single_done = tuple(done[agent_id] for done in env_done)
                    done = np.concatenate((env_single_done, model_done), axis=0).astype(np.float32)

                    obs, action, next_obs, reward = env_obs, env_action, env_next_obs, env_reward

                transition_dict = {
                    'states': obs,
                    'actions': action,
                    'next_states': next_obs,
                    'rewards': reward,
                    'dones': done
                }
                self.agent.update(transition_dict)

    def train_model(self):
        for agent_id in AGENT_IDS: 
            k = int(agent_id.split('_')[-1])# 提取编号
            obs, action, reward, next_obs, done = self.replay_buffers[k].return_all_samples()
            obs = np.array(obs)
            action = np.array(action)
            if action.ndim == 0:  # 如果 action 是标量
                action = action[np.newaxis]  # 转换为一维数组
            if action.ndim == 1:  # 如果 action 是一维
                action = action[:, np.newaxis]  # 扩展维度
            inputs = np.concatenate((obs, action), axis=-1)
            reward = np.array(reward) # 确保 reward 是 NumPy 数组
            labels = np.concatenate((np.reshape(reward, (reward.shape[0], -1)), next_obs - obs), axis=-1)
            self.fake_envs[k].model.train(inputs, labels)

    def explore(self):
        O, _ = self.env.reset()
        done = False
        dead = 0
        action_init = {}
        episode_return = 0
        for agent_id in AGENT_IDS:
            action_init.update({agent_id : ((action_upper_bound + action_lower_bound)/2, 0)})
        while(len(O) < N_AGENTS):
            O, reward, done, info, _ = self.env.step(action_init)
        
        ego_observation = O["Agent_0"]  # 假设 Agent_0 是 Ego 车辆
        # 获取周围车辆的信息
        neighborhood_vehicles = ego_observation.neighborhood_vehicle_states
        for vehicle in neighborhood_vehicles:
            print("Vehicle ID:", vehicle.id)
            print("Position:", vehicle.position)
            print("Velocity:", vehicle.speed)
            print("Heading:", vehicle.heading)
        # 所有智能体都出现才开始记录
        # obs, done, episode_return = self.env.reset(), False, 0
        for t in range(self.Horizon):  # 限制最大轮数为 Horizon
            group_obs = {}
            reward_sum = 0
            actions = {}
            rewards = {}
            for agent_id, agent_obs in O.items():
                single_obs = Assignment(agent_obs)  # 处理单个观察值
                group_obs.update({agent_id: single_obs})  # 更新 group_obs
                policy_act = self.agent.take_action(single_obs) #用算法每个车的状态选择动作
                action = self.take_safe_action(single_obs, policy_act)  # 集成紧急制动逻辑
                actions.update({agent_id: action}) #汇总八个车的动作
                single_reward = single_obs[0] + single_obs[4] + single_obs[5]-single_obs[3]*3 #自定义单个智能体奖励
                reward_sum += single_obs[0]
                rewards.update({agent_id: single_reward}) #汇总八个车的奖励
            O, _, done, info, _ = self.env.step(actions) #用smarts 来生成下一步状态。
            # next_obs, reward, done, _ = self.env.step(action)
            if len(O) < N_AGENTS or t == self.Horizon - 1: # 当某辆车消失或达到目标轮数时，结束训练并依次添加结束状态
                last_obs = group_obs
                print("last_obs",last_obs)
                # 所有车辆继承上一时刻状态，对消失车辆标记ego_dead = 1
                for agent_id in AGENT_IDS: 
                    if agent_id not in O:
                        k = int(agent_id.split('_')[-1])# 提取编号
                        # last_obs[agent_id][3] = 1  #当前状态
                        state = last_obs[agent_id]
                        action = actions[agent_id][0]
                        reward = rewards[agent_id]
                        next_state = state.copy()# 复制状态，确保是独立对象
                        next_state[3]= 1# 修改 next_state[3] 而不影响 state
                        print("state",state) 
                        print("next_state",next_state)   
                        self.replay_buffers_nocom[k].add(state, action, reward, next_state, done)
                        print(agent_id, "collapsed") # 输出撞车消失的Agent 
                        dead = 1    
            last_obs = group_obs
            if dead == 1 :
                O, _ = self.env.reset()
                done = False
                dead = 0
                action_init = {}
                for agent_id in AGENT_IDS:
                    action_init.update({agent_id : ((action_upper_bound + action_lower_bound)/2, 0)})
                while(len(O) < N_AGENTS):
                    O, reward, done, info, _ = self.env.step(action_init)
                # print("last_obs",last_obs)
                # print("O",O)
            for agent_id, agent_obs in O.items():
                next_state = Assignment(agent_obs) # 某一ego的N维属性  改成8维状态
                state = last_obs[agent_id]
                action = actions[agent_id][0]
                reward = rewards[agent_id]    
                k = int(agent_id.split('_')[-1])# 提取编号
                if 0 <= k < N_AGENTS:  # 确保编号有效
                    self.replay_buffers_nocom[k].add(state, action, reward, next_state, done)
            # self.env_pool.add(obs, action, reward, next_obs, done)
            # next_obs [-0.70749926 -0.70671409  1.13995671]
            # obs = next_obs
            # episode_return += reward
            episode_return += reward_sum      
        print("episode_return",episode_return)
        return episode_return, group_obs

    def train(self):
        return_list = []
        explore_return, group_obs = self.explore()  # 随机探索采取数据
        print('episode: 1, return: %d' % explore_return)
        return_list.append(explore_return)
        # 提取可通讯 agent 并转换数据
        for agent_id in AGENT_IDS:
            k = int(agent_id.split('_')[-1])# 提取编号
            # self.replay_buffers_nocom[k].print_buffer_contents()
            # print("group_obs",group_obs)
            # print("group_obs[agent_id][1]",group_obs[agent_id][1])
            commute_id = commute(group_obs, agent_id)
            # print("commute_id", commute_id)
            
            # 提取三元组 (cur_obs, action, next_obs)
            for commute_agent in commute_id:
                other_k = int(commute_agent[6])  # 获取 commute_agent 的编号
                if self.replay_buffers_nocom[other_k].size() > 0:# 提取 replay_buffers_nocom 数据
                    other_obs, other_action, other_reward, other_next_obs, other_done = self.replay_buffers_nocom[other_k].return_all_samples()
                    for i in range(len(other_obs)):# 将这些数据放入当前智能体的 replay_buffers_com
                        self.replay_buffers[k].add(other_obs[i], other_action[i], other_reward[i], other_next_obs[i], other_done[i])
            # print(f"Agent {agent_id} replay_buffers_com size: {self.replay_buffers[k].size()}")    
        for agent_id in AGENT_IDS:
            k = int(agent_id.split('_')[-1])  # 提取编号
            self.replay_buffers_nocom[k] = ReplayBuffer(capacity=10000)  # 重置 replay_buffers_nocom
            # print(f"Agent {agent_id} replay_buffers_nocom cleared. Size: {self.replay_buffers_nocom[k].size()}")

        for i_episode in range(self.num_episode - 1): #每个episode
            # obs, done, episode_return = self.env.reset(), False, 0
            O, _ = self.env.reset()
            done = False
            dead = 0
            action_init = {}
            episode_return = 0
            for agent_id in AGENT_IDS:
                action_init.update({agent_id : ((action_upper_bound + action_lower_bound)/2, 0)})
            while(len(O) < N_AGENTS):
                O, reward, done, info, _ = self.env.step(action_init)
            # 所有智能体都出现才开始记录
            # step = 0
            for step in range(self.Horizon):  # 限制最大轮数为 Horizon
                group_obs = {}
                actions = {}
                rewards = {}
                reward_sum = 0
                if step % 50 == 0:
                    self.train_model() #训练环境动态模型
                    self.rollout_model()#使用环境模型生成虚拟数据（rollout）并加入经验池
                for agent_id, agent_obs in O.items():
                    single_obs = Assignment(agent_obs)
                    group_obs.update({agent_id: single_obs})
                    policy_act = self.agent.take_action(single_obs) #用算法每个车的状态选择动作
                    #将策略输出的动作值（policy_act[0]）从策略网络输出的范围[-1,1] [0,action_upper_bound]）
                    action = self.take_safe_action(single_obs, policy_act)  # 集成紧急制动逻辑
                    actions.update({agent_id: action}) #汇总八个车的动作
                    single_reward = single_obs[0] + single_obs[4] + single_obs[5]-single_obs[3]*3 #自定义单个智能体奖励
                    reward_sum += single_obs[0]
                    rewards.update({agent_id: single_reward}) #汇总八个车的奖励
                O, _, done, info, _ = self.env.step(actions) #用smarts 来生成下一步状态。
                # next_obs, reward, done, _ = self.env.step(action)
                if len(O) < N_AGENTS or step == self.Horizon - 1: # 当某辆车消失或达到目标轮数时，结束训练并依次添加结束状态
                    last_obs = group_obs
                    # print("last_obs",last_obs)
                    # 所有车辆继承上一时刻状态，对消失车辆标记ego_dead = 1
                    for agent_id in AGENT_IDS: 
                        if agent_id not in O:
                            k = int(agent_id.split('_')[-1])# 提取编号
                            # last_obs[agent_id][3] = 1  #当前状态
                            state = last_obs[agent_id]
                            action = actions[agent_id][0]
                            reward = rewards[agent_id]
                            next_state = state.copy()# 复制状态，确保是独立对象
                            next_state[3]= 1# 修改 next_state[3] 而不影响 state
                            # print("state",state) 
                            # print("next_state",next_state)   
                            self.replay_buffers_nocom[k].add(state, action, reward, next_state, done)
                            print(agent_id, "collapsed") # 输出撞车消失的Agent 
                            dead = 1    
                last_obs = group_obs
                if dead == 1 :
                    O, _ = self.env.reset()
                    done = False
                    dead = 0
                    action_init = {}
                    for agent_id in AGENT_IDS:
                        action_init.update({agent_id : ((action_upper_bound + action_lower_bound)/2, 0)})
                    while(len(O) < N_AGENTS):
                        O, reward, done, info, _ = self.env.step(action_init)
                    # print("last_obs",last_obs)
                    # print("O",O)
                for agent_id, agent_obs in O.items():
                    next_state = Assignment(agent_obs) # 某一ego的N维属性  改成8维状态
                    state = last_obs[agent_id]
                    action = actions[agent_id][0]
                    reward = rewards[agent_id]    
                    k = int(agent_id.split('_')[-1])# 提取编号
                    if 0 <= k < N_AGENTS:  # 确保编号有效
                        self.replay_buffers_nocom[k].add(state, action, reward, next_state, done)
                for agent_id in AGENT_IDS:
                    k = int(agent_id.split('_')[-1])# 提取编号
                    # self.replay_buffers_nocom[k].print_buffer_contents()
                    # print("group_obs",group_obs)
                    # print("group_obs[agent_id][1]",group_obs[agent_id][1])
                    commute_id = commute(group_obs, agent_id)
                    # print("commute_id", commute_id)
                    
                    # 提取三元组 (cur_obs, action, next_obs)
                    for commute_agent in commute_id:
                        other_k = int(commute_agent[6])  # 获取 commute_agent 的编号
                        if self.replay_buffers_nocom[other_k].size() > 0:# 提取 replay_buffers_nocom 数据
                            other_obs, other_action, other_reward, other_next_obs, other_done = self.replay_buffers_nocom[other_k].return_all_samples()
                            for i in range(len(other_obs)):# 将这些数据放入当前智能体的 replay_buffers_com
                                self.replay_buffers[k].add(other_obs[i], other_action[i], other_reward[i], other_next_obs[i], other_done[i])
                    # print(f"Agent {agent_id} replay_buffers_com size: {self.replay_buffers[k].size()}")    
                for agent_id in AGENT_IDS:
                    k = int(agent_id.split('_')[-1])  # 提取编号
                    self.replay_buffers_nocom[k] = ReplayBuffer(capacity=10000)  # 重置 replay_buffers_nocom
                    # print(f"Agent {agent_id} replay_buffers_nocom cleared. Size: {self.replay_buffers_nocom[k].size()}")
                episode_return += reward
                self.update_agent()
                step += 1
            return_list.append(episode_return)
            print('episode: %d, return: %d' % (i_episode + 2, episode_return))
        return return_list


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def size(self):
        return len(self.buffer)

    def sample(self, batch_size):#随机采样
        if batch_size > len(self.buffer):
            return self.return_all_samples()
        else:
            transitions = random.sample(self.buffer, batch_size)
            state, action, reward, next_state, done = zip(*transitions)
            return np.array(state), action, reward, np.array(next_state), done

    def return_all_samples(self):
        all_transitions = list(self.buffer)
        state, action, reward, next_state, done = zip(*all_transitions)
        return np.array(state), action, reward, np.array(next_state), done
    
      # 新增方法：打印 buffer 中的内容
    def print_buffer_contents(self):
        for i, (state, action, reward, next_state, done) in enumerate(self.buffer):
            print(f"样本 {i}:")
            print(f"  状态: {state}")
            print(f"  动作: {action}")
            print(f"  奖励: {reward}")
            print(f"  下一状态: {next_state}")
            print(f"  是否结束: {done}")
            print("="*40)
    
def commute(group_obs, agent_id):
    # 补充radius=100范围内的通讯
    radius =100
    # 通讯判断
    commute_id = [agent_id]
    ego_pos = [group_obs[agent_id][1], group_obs[agent_id][2]] # state.ego_x, state.ego_y
    for other_id in  AGENT_IDS:
        if other_id == agent_id:
            continue
        other_pos = [group_obs[other_id][1], group_obs[other_id][2]]
        if distance(ego_pos, other_pos) < radius:
            commute_id.append(other_id)
        
    return commute_id

def distance(a, b): # 三维坐标系直线距离计算
    sum = 0
    for i in range(2):
        sum += pow((a[i] - b[i]), 2)
    return math.sqrt(sum)