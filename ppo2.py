# 30 05 2025
from numpy import roll
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import gymnasium
import numpy as np

class RolloutBuffer:
    """
    A simple tensor-based buffer for storing rollout data in PPO.
    Stores observations, actions, log-probs, values, rewards, and done masks.
    After rollout is collected, call `get()` to retrieve stacked tensors.
    """
    def __init__(self, device=torch.device('cpu')):
        self.device = device
        self.reset()

    def reset(self):
        self.obs = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.terminated = []
        self.truncated = []
    def add(self, obs: np.ndarray, action: torch.Tensor, log_prob: torch.Tensor, value: torch.Tensor, reward: np.ndarray, terminated: np.ndarray, truncated: np.ndarray):
        # Expect inputs as torch.Tensor (or convertible)
        self.obs.append(torch.tensor(obs).to(self.device))
        self.actions.append(action.to(self.device))
        self.log_probs.append(log_prob.to(self.device))
        self.values.append(value.to(self.device))
        self.rewards.append(torch.tensor(reward, device=self.device, dtype=torch.float))
        self.terminated.append(torch.tensor(terminated, device=self.device, dtype=torch.bool))
        self.truncated.append(torch.tensor(truncated, device=self.device, dtype=torch.bool))

    def get(self):
        # Stack lists into a single Tensor of shape [T, N, ...]
        obs      = torch.stack(self.obs)      # [T, N, obs_dim]
        actions  = torch.stack(self.actions)  # [T, N]
        log_probs= torch.stack(self.log_probs)# [T, N]
        values   = torch.stack(self.values).squeeze(-1) # [T, N]
        rewards  = torch.stack(self.rewards)  # [T, N]
        terminated    = torch.stack(self.terminated)    # [T, N]
        truncated = torch.stack(self.truncated)
        return {
            'obs': obs,
            'actions': actions,
            'log_probs': log_probs,
            'values': values,
            'rewards': rewards,
            'terminated': terminated,
            'truncated': truncated
        }
class RewardNormalizer:
    """
    Maintains a running estimate of reward mean & variance via Welford’s algorithm,
    so you can normalize rewards online without blowing your graph.
    """
    def __init__(self, eps: float = 1e-8, device=torch.device('cpu')):
        self.count = 0
        self.mean = 0.0
        self.M2 = 0.0
        self.eps = eps
        self.device = device
        self.min_std = torch.tensor(0.0, device=self.device)
    @property
    def variance(self):
        # population variance
        return self.M2 / max(self.count, 1)

    @property
    def std(self):
        return torch.max((self.variance + self.eps) ** 0.5, self.min_std)

    def update(self, x: torch.Tensor):
        """
        Update the running mean/variance with a new batch of rewards.
        Args:
            rewards: Tensor of shape [T, N] or [batch_size], on CPU or GPU.
        """
        # Flatten to 1D and send to CPU floats for stability
        r = x.detach().float().view(-1).to('cpu')

        for x_ in r:
            self.count += 1
            delta = x_ - self.mean
            self.mean += delta / self.count
            delta2 = x_ - self.mean
            self.M2 += delta * delta2

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize a batch of rewards using the current running std.
        """
        return (x - self.mean) / torch.sqrt(self.std.to(x.device))
class PPO:
    def __init__(self, policy: nn.Module, critic: nn.Module,
                 gamma: float = 0.99, clip_eps: float = 0.2,
                 lambda_: float = 0.96, norm_eps: float = 1e-8,
                 entropy_coef: float = 0.01, device=torch.device('cuda'), global_reward_norm: RewardNormalizer = None):
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.lambda_ = lambda_
        self.norm_eps = norm_eps
        self.entropy_coef = entropy_coef
        self.device = device
        self.global_reward_norm = global_reward_norm
        
        self.global_return_norm = RewardNormalizer(device=torch.device("cuda"))
        self.normalize_returns = True
        self.normalize_rewards = True

        self.skip_norm_updates = 1
        self.skip_norm_updates_iter = 0

        self.policy = policy.to(self.device)
        self.critic = critic.to(self.device)
        self.optimPolicy = optim.Adam(policy.parameters(), lr=3e-3)
        self.optimCritic = optim.Adam(critic.parameters(), lr=3e-3)

    def _calculate_returns(self, Rewards_t, mask):
        Returns = self._calculate_reward_attribution(Rewards_t, mask)
        return Returns
    def _calculate_reward_attribution(self, Rewards_t, mask):
        T, N = Rewards_t.shape
        returns = torch.zeros_like(Rewards_t, device=self.device)
        
        prev_return = torch.zeros(N, device=self.device)
        for t in reversed(range(T)):
            prev_return = Rewards_t[t] + self.gamma * prev_return * mask[t]
            returns[t] = prev_return
        return returns
    def calculate_all(self, rewards: torch.Tensor, values: torch.Tensor,
                      dones: torch.Tensor):
        rewards = rewards.to(self.device)
        values = values.to(self.device)
        dones = dones.to(self.device)

        """
        rewards: Tensor [T, N]
        values:  Tensor [T, N]
        dones:   Bool Tensor [T, N]
        returns, advantages: Tensor [T, N]
        """
        mask = (~dones).float()
        
        

        # 1) Optionally update & normalize rewards
        if self.normalize_rewards and self.global_reward_norm is not None:
            # update the running stats
            self.global_reward_norm.update(rewards)
            # apply normalization in-place for return/GAE
            rewards = self.global_reward_norm.normalize(rewards).to(self.device)
        
        # Compute returns
        T, N = rewards.shape
        returns = torch.zeros_like(rewards, device=self.device)
        returns = self._calculate_returns(rewards, mask)
        # add to normalization raw rewards.
        if self.global_return_norm and self.normalize_returns:
            self.global_return_norm.update(returns)
            # if self.skip_norm_updates_iter > self.skip_norm_updates:
            # print(f"before: {returns[:3]}")
            returns = self.global_return_norm.normalize(returns)
            self.skip_norm_updates_iter += 1
            # print(f"after: {returns[:3]}")
            # print(f"ret.std: {self.global_return_norm.std:.5f}, mean: {self.global_return_norm.mean}")
        # print(f"returns: {returns[:3]}")

        # Compute next-values for TD
        values_next = torch.cat([values[1:], values[-1:].detach()], dim=0)
        td_error = rewards + self.gamma * values_next * mask - values

        # Compute GAE
        advantages = torch.zeros_like(td_error, device=self.device)
        prev_adv = torch.zeros(N, device=self.device)
        for t in reversed(range(T)):
            advantages[t] = td_error[t] + self.gamma * self.lambda_ * prev_adv * mask[t]
            prev_adv = advantages[t]
        
        return returns, advantages
    # def calculate_all(self, rewards, values, dones):
    #     T, N = rewards.shape
    #     mask = (~dones).float()
        
    #     # GAE calculation
    #     values_next = torch.cat([values[1:], values[-1:]], dim=0)
    #     td_errors = rewards + self.gamma * values_next * mask - values
        
    #     advantages = torch.zeros_like(td_errors)
    #     advantage = torch.zeros(N, device=self.device)
        
    #     for t in reversed(range(T)):
    #         advantage = td_errors[t] + self.gamma * self.lambda_ * advantage * mask[t]
    #         advantages[t] = advantage
        
    #     returns = advantages + values
    #     return returns, advantages
    def learn(self, buffer: RolloutBuffer, epochs: int = 4, batch_size: int = 256):
        """
        Perform PPO update using data from `buffer`.
        """
        # print(f"Learn")
        # Retrieve rollout data
        data = buffer.get()
        obs = data['obs'].to(self.device)
        actions = data['actions'].to(self.device)
        old_log_probs = data['log_probs'].to(self.device)
        values = data['values'].to(self.device)
        rewards = data['rewards'].to(self.device)
        terminated = data['terminated'].to(self.device)
        truncated = data['truncated'].to(self.device)
        # print("obs device:", obs.device)
        # print("actions device:", actions.device)
        # print("old_log_probs device:", old_log_probs.device)
        # print("values device:", values.device)
        # print("rewards device:", rewards.device)
        # print("terminated device:", terminated.device)
        # print("truncated device:", truncated.device)


        # Compute returns and advantages
        returns, advantages = self.calculate_all(rewards, values, torch.logical_or(terminated, truncated))
        # advantages = (advantages - advantages.mean()) / (advantages.std() + self.norm_eps)
        


        returns = returns.view(-1)
        advantages = advantages.view(-1).detach()
        
        # Flatten time and batch dims: [T*N, ...]
        T, N = rewards.shape
        obs_flat = obs.view(T * N, -1)
        actions_flat = actions.view(-1)
        old_log_probs_flat = old_log_probs.view(-1).detach()
        values_flat = values.view(-1)

        dataset_size = T * N
        for epoch in range(epochs):
            # Random mini-batches
            idxs = torch.randperm(dataset_size, device=self.device)
            for start in range(0, dataset_size, batch_size):
                end = start + batch_size
                mb_idx = idxs[start:end]

                mb_obs = obs_flat[mb_idx]
                mb_actions = actions_flat[mb_idx]
                mb_old_logp = old_log_probs_flat[mb_idx]
                mb_returns = returns[mb_idx].detach()

                mb_advantages = advantages[mb_idx]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + self.norm_eps)


                # New policy distribution
                logits = self.policy(mb_obs)
                dist = torch.distributions.Categorical(logits=logits)
                mb_new_logp = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()

                # Ratio for clipped surrogate
                ratio = (mb_new_logp - mb_old_logp).exp()
                clipped_ratio = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
                policy_loss = -torch.min(ratio * mb_advantages, clipped_ratio * mb_advantages).mean()
                entropy_loss = -self.entropy_coef * entropy

                # Value loss
                mb_values = self.critic(mb_obs).squeeze(-1)
                # mb_values = self.global_return_norm.normalize(mb_values)
                
                # mb_values = self._calculate_returns_normrewards(mb_values, torch.ones(mb_values.shape, device=self.device)).squeeze(-1)
                # mb_values = mb_values / (mb_values.std() + self.norm_eps)




                value_loss = nn.functional.mse_loss(mb_values, mb_returns)
                #value_loss = self.global_return_norm.normalize(value_loss - self.global_return_norm.mean)
                
                
                # dbg_v_loss = nn.functional.mse_loss(mb_values, mb_returns, reduction='none')

                # idi = dbg_v_loss.topk(min(3, dbg_v_loss.shape[0])).indices
                # print(f"----")
                # for k in idi:
                #     print(f"Biggest error: {dbg_v_loss[k]:.5f} target: {mb_values[k]:.5f} | pred: {mb_returns[k]:.5f}")

                # Optimize policy
                # print(f"policy_loss: {policy_loss:.5f} critic_loss: {value_loss:.5f}")
                (policy_loss + entropy_loss).backward()


                value_loss.backward()

                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
                self.optimPolicy.step()
                self.optimCritic.step()
                # Optimize critic
                self.optimCritic.zero_grad()
                self.optimPolicy.zero_grad()


        # Clear buffer after learning
        # buffer.reset()
        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': entropy.item()
        }   


class Trainer:
    def __init__(self, policy: nn.Module, critic: nn.Module, envs: gymnasium.vector.VectorEnv):
        self.buffer: RolloutBuffer = RolloutBuffer(torch.device('cpu'))
        self.policy: nn.Module = policy
        self.critic: nn.Module = critic
        self.active_device = torch.device('cuda')
        self.passive_device = torch.device('cuda')
        self.ppo = PPO(policy, critic, global_reward_norm=RewardNormalizer(device=self.active_device))
        self.env = envs
        self.num_envs = self.env.num_envs
        self.total_steps = 0
        self.timesteps = 0
        self.num_updates = 0
        pass
    def sample_action_log_prob(self, logits):
        dist = torch.distributions.Categorical(logits=logits)
        sample = dist.sample()
        return sample, dist.log_prob(sample)
    def train(self, iter, timesteps, update_every):
        bar = tqdm(range(iter))
        scores = []

        for i in bar:
            obs, info = self.env.reset()


            action_logits = self.policy.forward(torch.tensor(obs, device=self.active_device))
            value = self.critic.forward(torch.tensor(obs, device=self.active_device))
            info = {}
            score = np.zeros((self.num_envs))
            terminated_ = np.zeros((self.num_envs))
            truncated_ = np.zeros((self.num_envs))

            for t in range(timesteps):
                finished_episodes = np.where(np.logical_or(terminated_, truncated_))[0]
                
                if(len(score[finished_episodes]) > 0):
                    # print(f"f:  {finished_episodes}")
                    for k in finished_episodes:
                        # print(f"k: {k} score f:  {score[k]}")
                        scores.append(score[k])
                        score[k] = 0
                
                
                action_logits = self.policy.forward(torch.tensor(obs, device=self.active_device))
                value = self.critic.forward(torch.tensor(obs, device=self.active_device))

                action, action_log_prob = self.sample_action_log_prob(action_logits)
                action = action.to(self.passive_device)
                
                ac_t = action.cpu().detach().numpy()
                current_obs = obs.copy()
                obs, rew, terminated_, truncated_, info = self.env.step(ac_t)
                score += rew
                self.total_steps += self.num_envs
                self.buffer.add(current_obs, action.cpu(), action_log_prob.cpu(), value.cpu(), rew, terminated_, truncated_)
                if t % update_every == 0 and t != 0:
                    metrics = self.ppo.learn(self.buffer, 4, 512)
                    self.num_updates+=1
                    bar.set_postfix(
                            policy_loss= metrics["policy_loss"],
                            value_loss=metrics["value_loss"],
                            entropy= metrics["entropy"],
                            avg_score=np.flip(np.array(scores))[:100].mean(),
                            num_updates=self.num_updates,
                            total_steps=self.total_steps
                    )
                    self.buffer.reset()

    # Example usage inside learn:
    # buffer = RolloutBuffer(device)
    # for each step: buffer.add(obs, action, logp, value, reward, done)
    # data = buffer.get()
    # returns, advantages = self.calculate_all(data['rewards'], data['values'], data['dones'])
class SampleNet(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU6(),
            nn.Linear(128, 128),
            nn.ReLU6(),
            nn.Linear(128, 128),
            nn.ReLU6(),
            nn.Linear(128, out_dim)
        )
    def forward(self, x):
        return self.net(x)
policy = SampleNet(4, 2)
critic = SampleNet(4, 1)

envs = gymnasium.make_vec("CartPole-v1", 4)
trainer = Trainer(policy, critic, envs)
trainer.train(10, 120_000, 1024)