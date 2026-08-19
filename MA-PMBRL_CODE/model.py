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

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def project_to_constraint(W_means, W_vars, W_mle_means, W_mle_vars, sigma_means, sigma_vars, xi_means, xi_vars):
    """
    投影 W_means 和 W_vars 到约束集合内。
    """
    # 如果 sigma_means 是 [9, 9]，需要将 diff_means 也降到 9 维
    if sigma_means.shape[0] != W_means.shape[0]:
        raise ValueError(f"Dimension mismatch: sigma_means has shape {sigma_means.shape} but W_means has shape {W_means.shape}")

    # 投影 means 参数
    diff_means = W_means - W_mle_means
    norm_means = torch.matmul(diff_means.T, torch.matmul(sigma_means, diff_means))
    if norm_means > xi_means:
        scaling_factor_means = (xi_means / norm_means) ** 0.5
        W_means = W_mle_means + scaling_factor_means * diff_means

    # 投影 vars 参数
    diff_vars = W_vars - W_mle_vars
    norm_vars = torch.matmul(diff_vars.T, torch.matmul(sigma_vars, diff_vars))
    if norm_vars > xi_vars:
        scaling_factor_vars = (xi_vars / norm_vars) ** 0.5
        W_vars = W_mle_vars + scaling_factor_vars * diff_vars

    return W_means, W_vars



# 定义环境模型，注意这里的环境模型和 PETS 算法中的环境模型是一样的，由多个高斯分布策略的集成来构建
class Swish(nn.Module): #Swish 是一种流行的非线性激活函数，具有良好的梯度传递效果，用在全连接层
    ''' Swish激活函数 '''
    def __init__(self):
        super(Swish, self).__init__()

    def forward(self, x):
        return x * torch.sigmoid(x)


def init_weights(m):
    ''' 初始化模型权重 '''
    def truncated_normal_init(t, mean=0.0, std=0.01):
        torch.nn.init.normal_(t, mean=mean, std=std)
        while True:
            cond = (t < mean - 2 * std) | (t > mean + 2 * std)
            if not torch.sum(cond):
                break
            t = torch.where(cond,torch.nn.init.normal_(torch.ones(t.shape, device=device), mean=mean,std=std), t)
        return t

    if type(m) == nn.Linear or isinstance(m, FCLayer):
        truncated_normal_init(m.weight, std=1 / (2 * np.sqrt(m._input_dim)))
        m.bias.data.fill_(0.0)


class FCLayer(nn.Module):
    def __init__(self, input_dim, output_dim, ensemble_size, activation):
        super(FCLayer, self).__init__()
        self._input_dim = input_dim
        self._output_dim = output_dim
        self.ensemble_size = ensemble_size
        self.weight = nn.Parameter(torch.Tensor(ensemble_size, input_dim, output_dim).to(device))
        self.bias = nn.Parameter(torch.Tensor(ensemble_size, output_dim).to(device))
        self._activation = activation

    def forward(self, x):
        # 确保输入是 3D 张量
        if x.dim() == 2:
            x = x.unsqueeze(-1)  # [batch_size, input_dim, 1]

        # 打印输入张量形状用于调试
        print(f"FCLayer forward input shape: {x.shape}")  # 应为 [ensemble_size, batch_size, input_dim, 1]

        # 使用einsum进行批量乘法，避免batch_size和ensemble_size不匹配的问题
        # 修改einsum公式以匹配正确的维度
        # 假设 x 的形状为 [ensemble_size, batch_size, input_dim, 1]
        # self.weight 的形状为 [ensemble_size, input_dim, output_dim]
        # 我们需要将 input_dim 与 input_dim 匹配，并输出 [ensemble_size, batch_size, output_dim]
        out = torch.einsum('ebio,ebo->eboo', x, self.weight)  # 需要根据实际情况调整

        # 由于上面的einsum可能不正确，建议使用 batch-wise 操作
        # 重新定义输出方式
        batch_size = x.size(1)
        out = torch.bmm(x.view(-1, self._input_dim, 1), self.weight.view(-1, self._input_dim, self._output_dim))
        out = out.view(self.ensemble_size, batch_size, self._output_dim)

        # 添加偏置
        print(f"Adding bias: {self.bias[:, None, :].shape}")  # 应为 [ensemble_size, 1, output_dim]
        print(f"Output before bias: {out.shape}")  # 应为 [ensemble_size, batch_size, output_dim]
        print(f"Bias shape: {self.bias[:, None, :].shape}")  # 应为 [ensemble_size, 1, output_dim]

        out = out + self.bias[:, None, :]  # [ensemble_size, batch_size, output_dim]

        # 应用激活函数
        return self._activation(out)


        
# 定义集成模型，会用到刚刚定义的全连接层,ensemble设为1，不集成
class EnsembleModel(nn.Module):
    ''' 环境模型集成 '''
    def __init__(self, state_dim, action_dim, model_alpha, ensemble_size=1, learning_rate=1e-3):
        super(EnsembleModel, self).__init__()
        self._output_dim = (state_dim + 1) * 2  # 例如，如果 state_dim + 1 = 10，则 self._output_dim = 20
        self._model_alpha = model_alpha
        self._max_logvar = nn.Parameter((torch.ones((1, self._output_dim // 2)).float() / 2).to(device), requires_grad=False)
        self._min_logvar = nn.Parameter((-torch.ones((1, self._output_dim // 2)).float() * 10).to(device), requires_grad=False)

        self.layer1 = FCLayer(state_dim + action_dim, 200, ensemble_size, Swish())
        self.layer2 = FCLayer(200, 200, ensemble_size, Swish())
        self.layer3 = FCLayer(200, 200, ensemble_size, Swish())
        self.layer4 = FCLayer(200, 200, ensemble_size, Swish())
        self.layer5 = FCLayer(200, self._output_dim, ensemble_size, nn.Identity())  # 确保 output_dim 正确
        self.apply(init_weights)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, x, return_log_var=False):
        # 通过各层前向传播
        out1 = self.layer1(x)  # [ensemble_size, batch_size, 200]
        out2 = self.layer2(out1)  # [ensemble_size, batch_size, 200]
        out3 = self.layer3(out2)  # [ensemble_size, batch_size, 200]
        out4 = self.layer4(out3)  # [ensemble_size, batch_size, 200]
        ret = self.layer5(out4)  # [ensemble_size, batch_size, self._output_dim]

        mean = ret[:, :, :self._output_dim // 2]  # [ensemble_size, batch_size, state_dim + 1]
        logvar = self._max_logvar - F.softplus(self._max_logvar - ret[:, :, self._output_dim // 2:])
        logvar = self._min_logvar + F.softplus(logvar - self._min_logvar)

        if return_log_var:
            return mean, logvar
        else:
            return mean, torch.exp(logvar)


    def loss(self, mean, logvar, labels, use_var_loss=True):
        inverse_var = torch.exp(-logvar)
        if use_var_loss:
            mse_loss = torch.mean(torch.mean(torch.pow(mean - labels, 2) *inverse_var,dim=-1), dim=-1)
            var_loss = torch.mean(torch.mean(logvar, dim=-1), dim=-1)
            total_loss = torch.sum(mse_loss) + torch.sum(var_loss)
        else:
            mse_loss = torch.mean(torch.pow(mean - labels, 2), dim=(1, 2))
            total_loss = torch.sum(mse_loss)
        return total_loss, mse_loss

    def train(self, loss):
        self.optimizer.zero_grad()
        loss += self._model_alpha * torch.sum(self._max_logvar) - self._model_alpha * torch.sum(self._min_logvar)
        loss.backward()
        self.optimizer.step()

# 虚拟环境返回奖励和下一个预测值
import numpy as np

class FakeEnv:
    def __init__(self, model, terminal_fn=None):
        self.model = model
        self.terminal_fn = terminal_fn  # callable: (obs, act, next_obs) -> bool or bool array

    def step(self, obs, act):
        """
        obs: shape (obs_dim,) or (batch, obs_dim)
        act: shape (act_dim,) or (batch, act_dim)
        return:
            reward: float (if single) or (batch,)
            next_obs: (obs_dim,) or (batch, obs_dim)
            done: bool (if single) or (batch,)
        """
        #统一成 batch 形式 
        obs = np.asarray(obs)
        act = np.asarray(act)

        single = (obs.ndim == 1)
        if single:
            obs_b = obs[None, :]   # (1, obs_dim)
            act_b = act[None, :]   # (1, act_dim)
        else:
            obs_b = obs            # (B, obs_dim)
            act_b = act            # (B, act_dim)

        # 模型预测
        inputs = np.concatenate((obs_b, act_b), axis=-1)  # (B, obs_dim + act_dim)

        # ensemble_model_means: (E, B, out_dim), out_dim = 1 + obs_dim (reward + delta/next)
        # ensemble_model_vars:  (E, B, out_dim)
        ensemble_model_means, ensemble_model_vars = self.model.predict(inputs)

        # 如果模型输出是 reward + delta_state，则加回 obs 得到 next_obs
        ensemble_model_means[:, :, 1:] += obs_b[None, :, :]

        ensemble_model_stds = np.sqrt(ensemble_model_vars)
        ensemble_samples = ensemble_model_means + np.random.normal(
            size=ensemble_model_means.shape
        ) * ensemble_model_stds

        #  对每个 batch 样本随机选一个 ensemble 网络
        E, B, _ = ensemble_samples.shape
        models_to_use = np.random.randint(0, E, size=B)   # (B,)
        batch_inds = np.arange(B)

        samples = ensemble_samples[models_to_use, batch_inds]  # (B, out_dim)

        # 正确拆出 reward / next_obs
        reward_b = samples[:, 0]        # (B,)
        next_obs_b = samples[:, 1:]     # (B, obs_dim)

        # 终止判据
        if self.terminal_fn is None:
            done_b = np.zeros((B,), dtype=bool)
        else:
            done_b = np.asarray(self.terminal_fn(obs_b, act_b, next_obs_b)).astype(bool)
            if done_b.shape == ():  # terminal_fn 返回单个 bool 的情况
                done_b = np.full((B,), bool(done_b), dtype=bool)

        # 如果输入是单样本，就还原成单样本输出
        if single:
            return float(reward_b[0]), next_obs_b[0], bool(done_b[0])
        else:
            return reward_b, next_obs_b, done_b


class PessimisticDynamicsModel:#这是整个环境模型的核心，用于训练和管理 PessimisticDynamicsModel,可用集成EnsembleModel
    #  把真实数据学成一个可用的 dynamics ensemble, 带pessimistic逻辑，投影梯度；
    def __init__(self, state_dim, action_dim, model_alpha=0.01, num_network=5):
    #    model_alpha模型损失函数中的加权权重
        self._num_network = num_network
        self._state_dim, self._action_dim = state_dim, action_dim
        self.model = EnsembleModel(state_dim, action_dim, model_alpha, ensemble_size=num_network)
        self._epoch_since_last_update = 0

    def train(self, inputs, labels, batch_size=64, holdout_ratio=0.1, max_iter=20):
        # 设置训练集与验证集
        permutation = np.random.permutation(inputs.shape[0])
        inputs, labels = inputs[permutation], labels[permutation]
        num_holdout = int(inputs.shape[0] * holdout_ratio)
        train_inputs, train_labels = inputs[num_holdout:], labels[num_holdout:]
        holdout_inputs, holdout_labels = inputs[:num_holdout], labels[:num_holdout]
        holdout_inputs = torch.from_numpy(holdout_inputs).float().to(device)
        holdout_labels = torch.from_numpy(holdout_labels).float().to(device)

        # 初始化投影约束相关的 W_mle_means 和 Sigma
        param_list = [param.clone().detach().flatten() for param in self.model.parameters()]
        param_concat = torch.cat(param_list)
        W_mle_means = torch.mean(param_concat, dim=0)
        W_mle_vars = torch.var(param_concat, dim=0)

        phi = torch.from_numpy(inputs).float().to(device)
        Sigma_means = torch.matmul(phi.T, phi) / phi.shape[0]
        Sigma_vars = Sigma_means.clone()

        xi_means, xi_vars = 1.0, 1.0

        for epoch in range(max_iter):
            for batch_start_pos in range(0, train_inputs.shape[0], batch_size):
                batch_end_pos = min(batch_start_pos + batch_size, train_inputs.shape[0])
                batch_index = np.arange(batch_start_pos, batch_end_pos)

                train_input = torch.from_numpy(train_inputs[batch_index]).float().to(device)

                # 添加一个额外维度，确保输入形状为 [batch_size, input_dim, 1]
                train_input = train_input.unsqueeze(-1)

                train_label = torch.from_numpy(train_labels[batch_index]).float().to(device)

                # 计算损失并更新
                mean, logvar = self.model(train_input, return_log_var=True)
                loss, _ = self.model.loss(mean, logvar, train_label)
                self.model.train(loss)

                # 投影到约束集合
                with torch.no_grad():
                    mean.data, logvar.data = project_to_constraint(
                        mean.data, logvar.data, W_mle_means, W_mle_vars, Sigma_means, Sigma_vars, xi_means, xi_vars
                    )


    def _save_best(self, epoch, losses, threshold=0.1):
        updated = False
        for i in range(len(losses)):
            current = losses[i]
            _, best = self._snapshots[i]
            improvement = (best - current) / best
            if improvement > threshold:
                self._snapshots[i] = (epoch, current)
                updated = True
        self._epoch_since_last_update = 0 if updated else self._epoch_since_last_update + 1
        return self._epoch_since_last_update > 5

    def predict(self, inputs, W_mle=None, sigma=None, xi=1.0, batch_size=64):
        # 确保输入形状一致
        inputs = torch.tensor(inputs, dtype=torch.float).to(device)

        mean, var = self.model(inputs, return_log_var=False)

        # 投影到约束集合
        with torch.no_grad():
            if W_mle is not None and sigma is not None:
                mean = project_to_constraint(mean, mean, W_mle, W_mle, sigma, sigma, xi, xi)

        return mean.detach().cpu().numpy(), var.detach().cpu().numpy()




