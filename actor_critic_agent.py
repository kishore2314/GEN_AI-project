# actor_critic_agent.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque


class ActorCriticNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU()
        )
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        features = self.shared(state)
        probs = self.actor(features)
        value = self.critic(features)
        return probs, value


class A2CAgent:
    def __init__(self, state_dim: int, action_dim: int, lr: float = 1e-3, gamma: float = 0.99):
        self.model = ActorCriticNetwork(state_dim, action_dim)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma
        self.memory = deque(maxlen=2000)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def _process_state(self, state):
        """Convert state dicts or lists into tensors."""
        if isinstance(state, dict):
            state = np.array(list(state.values()), dtype=np.float32)
        elif not isinstance(state, np.ndarray):
            state = np.array(state, dtype=np.float32)
        # Handle both 1D and 2D states
        if state.ndim == 1:
            state = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        else:
            state = torch.tensor(state, dtype=torch.float32).to(self.device)
        return state

    def select_action(self, state):
        """Selects an action using the current policy."""
        state = self._process_state(state)
        probs, _ = self.model(state)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)

    def store_transition(self, transition):
        """Stores (state, action, log_prob, reward, next_state, done)."""
        self.memory.append(transition)

    def train_step(self):
        """Performs one A2C update using stored transitions."""
        if len(self.memory) < 5:
            return

        states, actions, log_probs, rewards, next_states, dones = zip(*self.memory)
        self.memory.clear()

        states = torch.cat([self._process_state(s) for s in states])
        next_states = torch.cat([self._process_state(ns) for ns in next_states])
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)

        _, values = self.model(states)
        _, next_values = self.model(next_states)

        values, next_values = values.squeeze(), next_values.squeeze()
        advantages = rewards + self.gamma * next_values * (1 - dones) - values

        actor_loss = -torch.mean(torch.stack(log_probs) * advantages.detach())
        critic_loss = advantages.pow(2).mean()
        loss = actor_loss + 0.5 * critic_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def save(self, path="a2c_teacher.pt"):
        torch.save(self.model.state_dict(), path)
        print(f"✅ Model saved to {path}")

    def load(self, path="a2c_teacher.pt"):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f"✅ Model loaded from {path}")
