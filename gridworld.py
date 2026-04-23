import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

entropy_coef = 0.01
grid_size = 5
start_position = (0,0)
goal_position = (3,2)
pit_positions = [(1,1),(2,2),(4,4)]
step_penalty = -.1
step_limit = 50
gamma = .99
number_of_episodes = 2000
device = 'cuda' if torch.cuda.is_available() else 'cpu'

moves = {
    0: (-1,0),
    1: (1,0),
    2: (0,-1),
    3: (0,1)
}

def step(position,action):
    next_position = (position[0]+moves[action][0],position[1]+moves[action][1])
    row = next_position[0]
    col = next_position[1]
    if row < 0 or col < 0 or col>=grid_size or row>=grid_size:
        next_position=position
    if next_position==goal_position:
        reward = 1
        done = True
    elif next_position in pit_positions:
        reward = -1
        done = True
    else:
        done=False
        reward = step_penalty
    return next_position,reward,done

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2,8),
            nn.ReLU(),
            nn.Linear(8,16),
            nn.ReLU(),
            nn.Linear(16,4)
        )
    def forward(self, x):
        x = self.net(x)
        return x
class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2,4),
            nn.ReLU(),
            nn.Linear(4,8),
            nn.ReLU(),
            nn.Linear(8,1)
        )
    def forward(self, x):
        x = self.net(x)
        return x
def to_state_tensor(position):
    state_tensor = torch.tensor([position[0]/grid_size,position[1]/grid_size], dtype=torch.float, device=device)
    return state_tensor

policy = MLP().to(device)
critic = Critic().to(device)
optimizer_critic = torch.optim.Adam(critic.parameters(), lr=1e-3)
optimizer_policy = torch.optim.Adam(policy.parameters(), lr=1e-3)
episode_rewards = []
for episode in range(number_of_episodes):
    position = start_position
    state = to_state_tensor(position)
    log_probs =[]
    rewards = []
    entropies = []
    states_list = []
    episode_reward=0
    for t in range(step_limit):
        logits = policy(state)
        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        next_position,reward,done = step(position,action.item())
        state = to_state_tensor(next_position)
        log_probs.append(log_prob)
        rewards.append(reward)
        episode_reward += reward
        position = next_position
        entropies.append(dist.entropy())
        states_list.append(state)
        if done:
            break
    G=0
    returns =[]
    entropies = torch.stack(entropies)
    states_list = torch.stack(states_list)
    values = critic(states_list).squeeze(-1)
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0,G)
    
    returns=torch.tensor(returns, dtype=torch.float, device=device)
    advantages = returns - values.detach()
    advantages = (advantages-advantages.mean())/(advantages.std() + 1e-8)
    critic_loss = F.mse_loss(values, returns)
    log_probs = torch.stack(log_probs)
    actor_loss = -(log_probs * returns).sum() - entropy_coef * entropies.sum()
    total_loss = actor_loss + 0.5*critic_loss
    optimizer_policy.zero_grad()
    optimizer_critic.zero_grad()
    total_loss.backward()
    optimizer_policy.step()
    optimizer_critic.step()
    episode_rewards.append(episode_reward)
    if (episode + 1) % 100 == 0:
      avg = sum(episode_rewards[-100:]) / 100
      print(f"episode {episode+1}: avg reward (last 100) = {avg:.3f}") 
        