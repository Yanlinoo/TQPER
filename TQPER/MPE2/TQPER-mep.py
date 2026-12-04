"""
Dec 4, 2026
Pytorch implementation of TQPER for MPE2 environments. 
TQPER use Q-value-based experience replay and TD-error-based experience replay to train the agent.
Q-value-based experience replay is used to sample transitions with high and low Q-values, 
while TD-error-based experience replay is used to sample transitions with high TD errors. 
The agent is trained using both types of experience replay. 
"""

import os
import csv
import gymnasium as gym
import torch
import random
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.autograd import Variable
from prioritized_memory import Memory
from replay_buffer import ReplayBuffer
from mpe2 import simple_tag_v3
import copy


EPISODES = 250
DISCOUNT = 0.99
LEARNING_RATE = 0.001
CRITIC_LEARNING_RATE = 0.001
MEMORY_SIZE = 5_000               
EPSILON_START = 1.0
EPSILON_END = 0.1
EPSILON_DECAY_PERIOD = 5_000
BATCH_SIZE = 64
PER_BATCH_SIZE = BATCH_SIZE // 2     
Q_BATCH_SIZE = BATCH_SIZE // 2      
TRAIN_START = 1_000
CANDIDATE_K = 64
CANDIDATE_SIZE = 2 * CANDIDATE_K    

SAVE_REWARD_THRESHOLD = -100.0
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'tqper_policy.pth')


# DQN
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_size, 50),
            nn.ReLU(),
            nn.Linear(50, 50),
            nn.ReLU(),
            nn.Linear(50, action_size)
        )

    def forward(self, x):
        return self.fc(x)
    
# MultiheadAttention based Critic Network
class Critic(nn.Module):
    def __init__(self, state_size, action_size, num_heads=5):
        super(Critic, self).__init__()

        self.l1 = nn.Linear(state_size + action_size, 50)
        self.attn1 = nn.MultiheadAttention(embed_dim=50, num_heads=num_heads, batch_first=True)
        self.l2 = nn.Linear(50, 50)
        self.l3 = nn.Linear(50, 1)

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=1)

        q1 = F.relu(self.l1(sa))
        q1, _ = self.attn1(q1, q1, q1)
        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1).squeeze(1)

        return q1

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size

        self.discount_factor = DISCOUNT
        self.learning_rate = LEARNING_RATE
        self.critic_learning_rate = CRITIC_LEARNING_RATE
        self.memory_size_td = MEMORY_SIZE
        self.memory_size_q = MEMORY_SIZE
        self.epsilon = EPSILON_START
        self.epsilon_min = EPSILON_END
        self.epsilon_decay = (self.epsilon - self.epsilon_min) / EPSILON_DECAY_PERIOD
        self.batch_size = BATCH_SIZE
        self.train_start = TRAIN_START
        self.tau = 0.005

        self.memory_td = Memory(self.memory_size_td)
        self.memory_q = ReplayBuffer(self.state_size, self.action_size)

        self.model = DQN(state_size, action_size)
        self.target_model = DQN(state_size, action_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        self.critic = Critic(state_size, action_size)
        self.target_critic = copy.deepcopy(self.critic)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.critic_learning_rate)

        self.update_target_model()

    def update_target_model(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def soft_update_target_critic(self):
        """Soft update for independent Target Critic."""
        for target_param, param in zip(
            self.target_critic.parameters(),
            self.critic.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data +
                (1.0 - self.tau) * target_param.data
            )

    def save_model(self, path=MODEL_PATH):
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'target_model_state_dict': self.target_model.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'target_critic_state_dict': self.target_critic.state_dict(),
            'epsilon': self.epsilon,
        }
        torch.save(checkpoint, path)
        return path

    def load_model(self, path=MODEL_PATH):
        checkpoint = torch.load(path, map_location='cpu')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.target_model.load_state_dict(checkpoint['target_model_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.target_critic.load_state_dict(checkpoint.get('target_critic_state_dict', checkpoint['critic_state_dict']))
        self.epsilon = checkpoint.get('epsilon', self.epsilon)

    def get_action(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        else:
            state = torch.from_numpy(state)
            state = Variable(state).float().cpu()
            q_value = self.model(state)
            _, action = torch.max(q_value, 1)
            return int(action)

    def append_sample(self, state, action, reward, next_state, done):

        current_qs = self.model(Variable(torch.FloatTensor(state))).data
        future_qs = self.target_model(Variable(torch.FloatTensor(next_state))).data

        if not done:
            max_future_q = torch.max(future_qs)
            new_q = reward + self.discount_factor * max_future_q
        else:
            new_q = reward

        td_error = torch.abs(new_q - current_qs[0][action])
        weighted_error = td_error

        self.memory_td.add(weighted_error, (state, action, reward, next_state, done))  # torch.ones(1,1)
        self.memory_q.add(state, action, next_state, reward, done)

    def _one_hot_actions(self, actions):
        actions = torch.LongTensor(actions).view(-1, 1)
        one_hot = torch.FloatTensor(actions.size(0), self.action_size).zero_()
        one_hot.scatter_(1, actions, 1)
        return one_hot
    
    def compute_target_critic_value(self, next_states):

        batch_size = next_states.size(0)

        with torch.no_grad():

            online_q_values = []

            for action in range(self.action_size):

                actions = torch.full(
                    (batch_size,),
                    action,
                    dtype=torch.long
                )

                one_hot_actions = self._one_hot_actions(actions)

                q_values = self.critic(
                    next_states,
                    one_hot_actions
                )

                online_q_values.append(q_values)

            online_q_values = torch.stack(
                online_q_values,
                dim=1
            )

            best_actions = online_q_values.argmax(dim=1)

            target_one_hot_actions = self._one_hot_actions(
                best_actions
            )

            target_q_values = self.target_critic(
                next_states,
                target_one_hot_actions
            )

        return target_q_values

    def sample_critic_q_batch(self):

        state, action, next_state, reward, not_done = self.memory_q.sample(CANDIDATE_SIZE)

        with torch.no_grad():
            value = self.critic(state, action)
        value = value.squeeze()

        sorted_indices = torch.argsort(value)
        mid = len(sorted_indices) // 2

        high_q = sorted_indices[:mid]
        low_q = sorted_indices[mid:]

        num_high = self.batch_size // 4
        num_low = self.batch_size // 4

        high_sample_indices = np.random.choice(high_q.cpu().numpy(), num_high, replace=False)
        low_sample_indices = np.random.choice(low_q.cpu().numpy(), num_low, replace=False)

        sample_indices = np.concatenate([high_sample_indices, low_sample_indices])

        return (
            state[sample_indices],
            action[sample_indices],
            next_state[sample_indices],
            reward[sample_indices],
            not_done[sample_indices]
        )

    def train_model(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon - self.epsilon_decay)

        per_batch, idxs, is_weights = self.memory_td.sample(PER_BATCH_SIZE)
        per_batch = list(per_batch)

        q_batch = self.sample_critic_q_batch()
        
        q_state, q_action, q_next_state, q_reward, q_not_done = q_batch

        q_transitions = list(zip(
            q_state.detach().cpu().numpy(),
            q_action.detach().cpu().numpy(),
            q_reward.detach().cpu().numpy().reshape(-1),
            q_next_state.detach().cpu().numpy(),
            (1.0 - q_not_done.detach().cpu().numpy()).reshape(-1),  # back to done
        ))

        mini_batch = per_batch + q_transitions
        
        
        def _flat(x):
            arr = np.asarray(x).reshape(-1)
            return arr
        
        states      = np.stack([_flat(ss[0]) for ss in mini_batch]).reshape(self.batch_size, self.state_size)
        actions     = np.array([int(_flat(ss[1])[0]) for ss in mini_batch], dtype=np.int64)
        rewards     = np.array([float(_flat(ss[2])[0]) for ss in mini_batch], dtype=np.float32)
        next_states = np.stack([_flat(ss[3]) for ss in mini_batch]).reshape(self.batch_size, self.state_size)
        dones       = np.array([float(_flat(ss[4])[0]) for ss in mini_batch], dtype=np.float32)
        
        dones = dones.astype(int)
        
        states = torch.Tensor(states)
        states = Variable(states).float()
        pred = self.model(states)
        
        a = torch.LongTensor(actions).view(-1, 1)
        
        one_hot_action = torch.FloatTensor(self.batch_size, self.action_size).zero_()
        one_hot_action.scatter_(1, a, 1)

        pred = torch.sum(pred.mul(Variable(one_hot_action)), dim=1)
        
        next_states = torch.Tensor(next_states)
        next_states = Variable(next_states).float()
        next_pred = self.target_model(next_states).data

        rewards = torch.FloatTensor(rewards)
        dones = torch.FloatTensor(dones)

        target = rewards + (1 - dones) * self.discount_factor * next_pred.max(1)[0]
        target = Variable(target)

        errors = torch.abs(pred - target).data.numpy()

        for i in range(PER_BATCH_SIZE):
            idx = idxs[i]
            self.memory_td.update(idx, errors[i])

        loss = (torch.FloatTensor(is_weights) * F.mse_loss(pred, target)).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        one_hot_actions = self._one_hot_actions(actions)
        
        critic_pred = self.critic(states, one_hot_actions)

        with torch.no_grad():

            next_q_values = self.compute_target_critic_value(
                next_states
            )

            critic_target = (
                rewards +
                (1.0 - dones) * self.discount_factor * next_q_values
            )

        critic_loss = F.mse_loss(
            critic_pred,
            critic_target
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        self.soft_update_target_critic()


if __name__ == "__main__":

    env = simple_tag_v3.parallel_env(
        max_cycles=100,                 
        continuous_actions=False,       
    )
    env.reset(seed=42)

    # simple_push_v3 default agents:
    # ['agent_0', 'agent_1', 'adversary_0', 'adversary_1', 'adversary_2']
    agent_id = "agent_0"
    possible_agents = env.agents
    other_agents = [a for a in possible_agents if a != agent_id]

    state_size = env.observation_space(agent_id).shape[0]
    action_size = env.action_space(agent_id).n
    agent = DQNAgent(state_size, action_size)

    scores, episodes = [], []
    ep_rewards = []
    avg_rewards = []
    steps = []

    best_avg_reward = None
    best_model_saved = False

    for e in range(EPISODES):
        done = False
        step = 0
        ep_reward = 0.0

        obs, _ = env.reset()
        state = np.reshape(np.asarray(obs[agent_id], dtype=np.float32), [1, state_size])

        while step < 200:
            if done:
                break
            step += 1

            action = agent.get_action(state)

            actions = {agent_id: action}
            for other in other_agents:
                actions[other] = env.action_space(other).sample()

            next_obs, rewards, terminations, truncations, infos = env.step(actions)

            reward = float(rewards[agent_id])
            done = bool(
                terminations[agent_id]
                or truncations[agent_id]
                or all(terminations[a] or truncations[a] for a in possible_agents)
            )

            next_state = np.reshape(
                np.asarray(next_obs[agent_id], dtype=np.float32), [1, state_size]
            )
            ep_reward += reward

            agent.append_sample(state, action, reward, next_state, done)

            if agent.memory_td.tree.n_entries >= agent.train_start:
                agent.train_model()

            state = next_state

        steps.append(step)
        ep_rewards.append(ep_reward)
        episodes.append(e)
        current_avg_reward = float(np.mean(ep_rewards))
        avg_rewards.append(current_avg_reward)

        if (current_avg_reward >= SAVE_REWARD_THRESHOLD
                and (best_avg_reward is None or current_avg_reward > best_avg_reward)):
            best_avg_reward = current_avg_reward
            agent.save_model(MODEL_PATH)
            best_model_saved = True
            print(
                f"Best policy saved at Episode {e + 1}: "
                f"Average Reward = {best_avg_reward:.2f}"
            )

        if e % 10 == 0 and e > 1:
            print(f"Ep: {e}, Avg.: {avg_rewards[-1]:.2f}, Reward: {ep_reward:.2f}")

        agent.update_target_model()

    csv_path = os.path.join(os.path.dirname(__file__), 'episode_rewards.csv')
    with open(csv_path, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['Episode', 'Average', 'Reward'])
        for episode_index, (average_reward, reward) in enumerate(
                zip(avg_rewards, ep_rewards), start=1):
            writer.writerow([episode_index, float(average_reward), float(reward)])

    print(f"CSV saved: {csv_path}")
    if best_model_saved:
        print(f"Best policy: {MODEL_PATH} (Average Reward = {best_avg_reward:.2f})")
    else:
        print(
            f"No policy was saved because the average reward did not reach "
            f"{SAVE_REWARD_THRESHOLD:.2f}."
        )
    env.close()