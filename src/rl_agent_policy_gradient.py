"""
src/rl_agent_policy_gradient.py
REINFORCE (Policy Gradient) agent with small MLP policy network.
Uses PyTorch — optimized for M1 Mac (MPS backend if available).
"""
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).parent.parent
print(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
 
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from pathlib import Path
import logging

from src.rl_environment import make_env, N_ACTIONS, ACTION_NAMES

logger = logging.getLogger(__name__)

# ── Hyperparameters ───────────────────────────────────────────
# PG_CONFIG = dict(
#     n_episodes=5000,
#     gamma=0.99,
#     lr=3e-4,
#     hidden_size=64,
#     baseline='mean',        # 'mean' or 'none'
#     entropy_coeff=0.01,     # encourage exploration
#     max_grad_norm=1.0,
# )
PG_CONFIG = dict(
    n_episodes=5000,
    gamma=0.99,
    lr=1e-4,                # was 3e-4 — slower, more stable
    hidden_size=64,
    baseline='mean',
    entropy_coeff=0.05,     # was 0.01 — 5× more exploration pressure
    max_grad_norm=1.0,
)

# def get_device():
#     if torch.backends.mps.is_available():
#         return torch.device('mps')
#     return torch.device('cpu')
def get_device():
    return torch.device('cpu')  # faster for small networks


class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim=8, n_actions=N_ACTIONS, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        logits = self.net(x)
        return logits

    def get_action(self, obs, greedy=False):
        with torch.no_grad():
            logits = self.forward(obs)
            if greedy:
                return logits.argmax(dim=-1).item()
            dist = Categorical(logits=logits)
            return dist.sample().item()



class PolicyGradientAgent:
    def __init__(self, config=None, obs_dim=8):
        self.cfg = config or PG_CONFIG
        self.device = get_device()
        self.obs_dim = obs_dim
        logger.info(f"Using device: {self.device}, obs_dim: {obs_dim}")

        self.policy = PolicyNetwork(
            obs_dim=obs_dim,
            hidden=self.cfg['hidden_size']
        ).to(self.device)

        self.optimizer = optim.Adam(
            self.policy.parameters(), lr=self.cfg['lr']
        )

        self.episode_rewards = []
        self.episode_ctls = []

# class PolicyGradientAgent:
#     def __init__(self, config=None):
#         self.cfg = config or PG_CONFIG
#         self.device = get_device()
#         logger.info(f"Using device: {self.device}")
#
#         self.policy = PolicyNetwork(
#             hidden=self.cfg['hidden_size']
#         ).to(self.device)
#
#         self.optimizer = optim.Adam(
#             self.policy.parameters(), lr=self.cfg['lr']
#         )
#
#         self.episode_rewards = []
#         self.episode_ctls = []

    def _compute_returns(self, rewards):
        """Discounted returns for each timestep."""
        gamma = self.cfg['gamma']
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)
        return returns

    def train_episode(self, env):
        """Run one episode, collect trajectory, update policy."""
        obs, _ = env.reset()
        log_probs = []
        rewards = []
        entropies = []

        for step in range(env.episode_length):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
            logits = self.policy(obs_t)
            dist = Categorical(logits=logits)

            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            entropies.append(dist.entropy())

            obs, reward, terminated, truncated, info = env.step(action.item())
            rewards.append(reward)

            if terminated:
                break

        # compute returns
        returns = self._compute_returns(rewards)

        # baseline
        if self.cfg['baseline'] == 'mean':
            returns = returns - returns.mean()
            std = returns.std()
            if std > 1e-8:
                returns = returns / std

        # policy loss
        log_probs = torch.stack(log_probs)
        entropies = torch.stack(entropies)

        policy_loss = -(log_probs * returns).mean()
        entropy_loss = -entropies.mean() * self.cfg['entropy_coeff']
        loss = policy_loss + entropy_loss

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.policy.parameters(), self.cfg['max_grad_norm']
        )
        self.optimizer.step()

        total_reward = sum(rewards)
        return total_reward, info

    def train(self, env):
        cfg = self.cfg
        best_avg = -float('inf')

        for ep in range(cfg['n_episodes']):
            total_reward, info = self.train_episode(env)
            self.episode_rewards.append(total_reward)
            self.episode_ctls.append(info['CTL'])

            if (ep + 1) % 500 == 0:
                recent_r = np.mean(self.episode_rewards[-500:])
                recent_ctl = np.mean(self.episode_ctls[-500:])

                if recent_r > best_avg:
                    best_avg = recent_r
                    marker = " ★"
                else:
                    marker = ""

                logger.info(
                    f"  Ep {ep+1:>5d} | "
                    f"reward={recent_r:>7.1f} | "
                    f"CTL={recent_ctl:>5.1f}{marker}"
                )

        return self

    def evaluate(self, env, n_episodes=100):
        """Run greedy policy."""
        self.policy.eval()
        rewards, ctls, tsbs = [], [], []
        action_counts = np.zeros(N_ACTIONS)

        with torch.no_grad():
            for _ in range(n_episodes):
                obs, _ = env.reset()
                total_reward = 0

                for step in range(env.episode_length):
                    obs_t = torch.tensor(
                        obs, dtype=torch.float32, device=self.device
                    )
                    action = self.policy.get_action(obs_t, greedy=True)
                    action_counts[action] += 1
                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    if terminated:
                        break

                rewards.append(total_reward)
                ctls.append(info['CTL'])
                tsbs.append(info['TSB'])

        self.policy.train()

        results = {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_final_ctl': np.mean(ctls),
            'mean_final_tsb': np.mean(tsbs),
            'action_distribution': {
                ACTION_NAMES[i]: action_counts[i] / action_counts.sum()
                for i in range(N_ACTIONS)
            },
        }
        return results

    def save(self, path):
        torch.save(self.policy.state_dict(), path)

    def load(self, path):
        self.policy.load_state_dict(
            torch.load(path, map_location=self.device)
        )


def run_policy_gradient(processed_dir='data/cleaned'):
    pdir = Path(processed_dir)

    logger.info("Building environment …")
    env = make_env(processed_dir, episode_length=90)

    logger.info(f"Training Policy Gradient agent ({PG_CONFIG['n_episodes']} episodes) …")
    agent = PolicyGradientAgent()
    agent.train(env)

    logger.info(f"\nEvaluating greedy policy (100 episodes) …")
    results = agent.evaluate(env, n_episodes=100)

    # random baseline
    logger.info(f"Evaluating random baseline …")
    random_rewards = []
    random_ctls = []
    for _ in range(100):
        obs, _ = env.reset()
        total_r = 0
        for step in range(env.episode_length):
            action = env.action_space.sample()
            obs, r, done, _, info = env.step(action)
            total_r += r
            if done:
                break
        random_rewards.append(total_r)
        random_ctls.append(info['CTL'])

    logger.info(f"\n{'='*55}")
    logger.info(f" POLICY GRADIENT RESULTS")
    logger.info(f"{'='*55}")
    logger.info(f"\n  PG agent:")
    logger.info(f"    Reward:    {results['mean_reward']:.1f} ± {results['std_reward']:.1f}")
    logger.info(f"    Final CTL: {results['mean_final_ctl']:.1f}")
    logger.info(f"    Final TSB: {results['mean_final_tsb']:.1f}")
    logger.info(f"\n  Random baseline:")
    logger.info(f"    Reward:    {np.mean(random_rewards):.1f} ± {np.std(random_rewards):.1f}")
    logger.info(f"    Final CTL: {np.mean(random_ctls):.1f}")

    improvement = results['mean_reward'] - np.mean(random_rewards)
    logger.info(f"\n  Improvement over random: {improvement:+.1f}")

    logger.info(f"\n  Action distribution (greedy):")
    for zone, pct in results['action_distribution'].items():
        logger.info(f"    {zone:<12s}: {pct:.1%}")

    # save
    curve = pd.DataFrame({
        'episode': range(len(agent.episode_rewards)),
        'reward': agent.episode_rewards,
        'final_ctl': agent.episode_ctls,
    })
    curve.to_parquet(pdir / 'pg_training_curve.parquet', index=False)
    agent.save(pdir / 'pg_policy.pt')
    logger.info(f"\n  Saved pg_training_curve.parquet")
    logger.info(f"  Saved pg_policy.pt")

    return agent, results


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    )
    agent, results = run_policy_gradient()