import gymnasium as gym
import torch
import torch.nn as nn

ENV_NAME = "Humanoid-v5"
MODEL_PATH = "sac2_checkpoint_1000000.pt"   # cambia si quieres otro

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
        )
        self.mu = nn.Linear(256, action_dim)
        self.log_std = nn.Linear(256, action_dim)
        self.max_action = max_action

    def forward(self, state):
        x = self.net(state)
        mu = self.mu(x)
        log_std = torch.clamp(self.log_std(x), -20, 2)
        std = log_std.exp()
        return mu, std

    def act(self, state):
        with torch.no_grad():
            mu, _ = self.forward(state)
            action = torch.tanh(mu) * self.max_action
        return action

env = gym.make(ENV_NAME, render_mode="human")

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

actor = Actor(state_dim, action_dim, max_action).to(device)

checkpoint = torch.load(MODEL_PATH, map_location=device)
actor.load_state_dict(checkpoint["actor"])
actor.eval()

state, _ = env.reset()

while True:
    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

    action = actor.act(state_tensor)
    action = action.cpu().numpy()[0]

    state, reward, terminated, truncated, _ = env.step(action)

    if terminated or truncated:
        state, _ = env.reset()