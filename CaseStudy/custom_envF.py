import numpy as np
import functools
import pygame
from gymnasium.spaces import Discrete, Box
from pettingzoo.utils.env import ParallelEnv
from collections import deque
import pygame

class MultiTierStagHuntEnv(ParallelEnv):
    metadata = {"name": "multi_tier_stag_hunt_v2", "render_modes": ["human", "rgb_array"]}

    def __init__(self, num_agents=4, grid_size=10.0, num_hare=4, num_stag2=2, num_stag3=1, decision_period=5, num_stack=4, render_mode=None):
        super().__init__()
        self._num_agents = num_agents
        self.grid_size = grid_size
        self.render_mode = render_mode
        self.decision_period = decision_period
        self.num_hare = num_hare
        self.num_stag2 = num_stag2
        self.num_stag3 = num_stag3
        self.total_food_count = num_hare + num_stag2 + num_stag3
        self.base_obs_dim = 4 + (self._num_agents - 1) * 2 + self.total_food_count * 3 +2
        self.num_stack = num_stack
        self.obs_dim = self.base_obs_dim * self.num_stack
        self.obs_buffer = {}

        coop_energy = self.num_stag2 * 4.0 + self.num_stag3 * 9.0
        total_energy = self.num_hare * 1.0 + coop_energy
        self.delta_soc = coop_energy / total_energy if total_energy > 0 else 0.0

        self.possible_agents = [f"agent_{i}" for i in range(num_agents)]
        self.agents = self.possible_agents[:]
        self.action_spaces = {agent: Discrete(5) for agent in self.possible_agents}
        

        self.observation_spaces = {
            agent: Box(low=0.0, high=self.grid_size, shape=(self.obs_dim,), dtype=np.float32)
            for agent in self.possible_agents
        }

        # Pygame 
        self.window = None
        self.clock = None
        self.window_size = 600 

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return self.observation_spaces[agent]

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        self.step_count = 0
        
        self.capture_counts = {"hare": 0, "stag2": 0, "stag3": 0}
        self.distance_history = []
        
        self.agent_positions = {
            agent: np.random.uniform(1.0, self.grid_size - 1.0, size=2) for agent in self.agents
        }
        self.last_agent_positions = {
            agent: pos.copy() for agent, pos in self.agent_positions.items()
        }

        self.resources = []
        for _ in range(self.num_hare):
            self.resources.append({"pos": np.random.uniform(0.5, self.grid_size - 0.5, 2), "req_agents": 1, "type": "hare", "reward": 10.0})
        for _ in range(self.num_stag2):
            self.resources.append({"pos": np.random.uniform(0.5, self.grid_size - 0.5, 2), "req_agents": 2, "type": "stag2", "reward": 20.0})
        for _ in range(self.num_stag3):
            self.resources.append({"pos": np.random.uniform(0.5, self.grid_size - 0.5, 2), "req_agents": 3, "type": "stag3", "reward": 30.0})

        if self.render_mode == "human":
            self._render_frame()

        infos = {agent: {} for agent in self.agents}
      
        raw_obs = self._get_single_frame_obs()
        
        # Buffer 
        self.obs_buffer = {
            agent: deque([raw_obs[agent]] * self.num_stack, maxlen=self.num_stack)
            for agent in self.possible_agents
        }
        
        # Stacked Observation
        stacked_obs = {
            agent: np.concatenate(self.obs_buffer[agent], axis=0)
            for agent in self.possible_agents
        }
        return stacked_obs, infos

    def _single_physics_step(self, actions):
        step_rewards = {agent: 0.0 for agent in self.agents}
        
        boundary_penalty = -0.1  
        move_penalty = -0.02     

        move_map = {
            0: np.array([0.0, 0.4]),   
            1: np.array([0.0, -0.4]), 
            2: np.array([-0.4, 0.0]),  
            3: np.array([0.4, 0.0]),  
            4: np.array([0.0, 0.0])    
        }

        # 1. place update and move penalty
        for agent, act in actions.items():
            if agent in self.agents:

               
                self.last_agent_positions[agent] = self.agent_positions[agent].copy()
                next_pos = self.agent_positions[agent] + move_map[act]

                
                hit_wall = (
                    next_pos[0] < 0 or next_pos[0] > self.grid_size or
                    next_pos[1] < 0 or next_pos[1] > self.grid_size
                )
                if hit_wall:
                    step_rewards[agent] += boundary_penalty

                self.agent_positions[agent] = np.clip(next_pos, 0, self.grid_size)
                step_rewards[agent] += move_penalty
    
        mean_dist = self._calc_mean_inter_agent_distance()
        self.distance_history.append(mean_dist)
  
        capture_radius = 2
        active_resources = []
        for res in self.resources:
            present_agents = []
            for agent in self.agents:
                dist = np.linalg.norm(self.agent_positions[agent] - res["pos"])
                if dist <= capture_radius:
                    present_agents.append(agent)
            if len(present_agents) >= res["req_agents"]:               
                self.capture_counts[res["type"]] += 1
                for agent in present_agents:
                    step_rewards[agent] += res["reward"]
            else:
                active_resources.append(res)
        self.resources = active_resources
        return step_rewards

    def step(self, actions):
        accumulated_rewards = {agent: 0.0 for agent in self.agents}
        terminations = {agent: False for agent in self.possible_agents}
        truncations = {agent: False for agent in self.possible_agents}
        infos = {agent: {} for agent in self.possible_agents}

        decision_period = self.decision_period  
        
        for _ in range(decision_period):
            self.step_count += 1
            sub_rewards = self._single_physics_step(actions)
            for agent, r in sub_rewards.items():
                if agent in accumulated_rewards:
                    accumulated_rewards[agent] += r
            is_done = len(self.resources) == 0 or self.step_count >= 1000
            if is_done:
                break  

        is_done = len(self.resources) == 0 or self.step_count >=  1000
        if is_done:
            terminations = {agent: True for agent in self.possible_agents}
            episode_summary = {
                "capture_counts": self.capture_counts,
                "mean_agent_distance": np.mean(self.distance_history) if self.distance_history else 0.0
            }
            infos = {agent: episode_summary for agent in self.possible_agents}

        if self.render_mode == "human":
            self._render_frame()

        observations = self._get_obs()
        return observations, accumulated_rewards, terminations, truncations, infos

    def _calc_mean_inter_agent_distance(self):
        if len(self.agents) < 2:
            return 0.0
        pos_matrix = np.array([self.agent_positions[a] for a in self.agents])
        diff = pos_matrix[:, np.newaxis, :] - pos_matrix[np.newaxis, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        triu_idx = np.triu_indices(len(self.agents), k=1)
        return np.mean(dists[triu_idx])

    def _get_single_frame_obs(self):
        obs_dict = {}
    
        for agent in self.possible_agents:
            if agent not in self.agents:
                obs_dict[agent] = np.zeros(self.obs_dim, dtype=np.float32)
                continue

            my_pos = self.agent_positions[agent]
            velocity = self.agent_positions[agent] - self.last_agent_positions[agent] 

            dist_left = my_pos[0]
            dist_right = self.grid_size - my_pos[0]
            dist_bottom = my_pos[1]
            dist_top = self.grid_size - my_pos[1]
            wall_rel = np.array([dist_left, dist_right, dist_bottom, dist_top], dtype=np.float32)

            other_agents_rel = []
            for other_a in self.possible_agents:
                if other_a != agent:
                    if other_a in self.agents:
                        dx_dy = self.agent_positions[other_a] - my_pos
                    else:
                        dx_dy = np.array([0.0, 0.0]) 
                    other_agents_rel.append(dx_dy)
            other_agents_vec = np.concatenate(other_agents_rel) if other_agents_rel else np.array([])

            res_rel_list = []
            for r in self.resources:
                dx_dy = r["pos"] - my_pos
                res_rel_list.append(np.array([dx_dy[0], dx_dy[1], float(r["req_agents"])]))

            padding_count = self.total_food_count - len(self.resources)
            for _ in range(padding_count):
                res_rel_list.append(np.array([0.0, 0.0, 0.0]))
                
            res_vec = np.concatenate(res_rel_list) if res_rel_list else np.array([])
            obs_vec = np.concatenate([velocity, wall_rel, other_agents_vec, res_vec]).astype(np.float32)
            obs_dict[agent] = obs_vec
        return obs_dict

    def _get_obs(self):
        current_raw_obs = self._get_single_frame_obs()
        stacked_obs_dict = {}
        for agent in self.possible_agents:
            self.obs_buffer[agent].append(current_raw_obs[agent])
            stacked_obs_dict[agent] = np.concatenate(self.obs_buffer[agent], axis=0)
        return stacked_obs_dict

    def _render_frame(self):
        if self.window is None:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
            pygame.display.set_caption(f"MARL Multi-Tier Stag Hunt (delta_soc={self.delta_soc:.2f})")
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((240, 240, 240)) 
        scale = self.window_size / self.grid_size

        for r in self.resources:
            px, py = int(r["pos"][0] * scale), int(self.window_size - r["pos"][1] * scale)
            if r["type"] == "hare":
                color = (46, 204, 113)  
                radius = 5
            elif r["type"] == "stag2":
                color = (241, 196, 15)
                radius = 10
            else:
                color = (231, 76, 60)   
                radius = 15
            pygame.draw.circle(canvas, color, (px, py), radius)

        for a in self.agents:
            pos = self.agent_positions[a]
            px, py = int(pos[0] * scale), int(self.window_size - pos[1] * scale)
            pygame.draw.circle(canvas, (52, 152, 219), (px, py), 10) 
            pygame.draw.circle(canvas, (41, 128, 185), (px, py), 10, 2)

        self.window.blit(canvas, (0, 0))
        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(20) # 20 FPS 

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()





import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np

import torch
import torch.nn as nn
from torch.distributions import Categorical

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )
        
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, obs):
        dist = Categorical(logits=self.actor(obs))
        val = self.critic(obs)
        return dist, val

def train_independent_a2c(env, total_episodes, lr, gamma, device, frozen_agents=None):
    """
    frozen_agents: list of agent names whose policies are frozen (not trained).
    """
    if frozen_agents is None:
        frozen_agents = []
    frozen_agents = set(frozen_agents)

    obs_dim = env.obs_dim
    action_dim = 5


    policies = {agent: ActorCritic(obs_dim, action_dim).to(device) for agent in env.possible_agents}


    optimizers = {
        agent: optim.Adam(policies[agent].parameters(), lr=lr)
        for agent in env.possible_agents
        if agent not in frozen_agents
    }

   
    for agent in frozen_agents:
        policies[agent].eval()
        for p in policies[agent].parameters():
            p.requires_grad = False

    best_policies = {agent: ActorCritic(obs_dim, action_dim).to(device) for agent in env.possible_agents}
    best_score = -float("inf")
    num_agent = len(env.agents)
    soc_idx = env.delta_soc

    print(f"=== Start Training (delta_soc={env.delta_soc:.4f}) ===")
    print(f"=== Freezed Agent: {sorted(frozen_agents) if frozen_agents else 'None'} ===")

    for episode in range(1, total_episodes + 1):
        obs_dict, infos = env.reset()
        done = False

        buffers = {
            agent: {"log_probs": [], "values": [], "rewards": [], "entropies": []}
            for agent in env.possible_agents
            if agent not in frozen_agents  
        }
        total_rewards = {agent: 0.0 for agent in env.possible_agents}

        while not done:
            actions = {}
          
            for agent in env.agents:
                ob = torch.FloatTensor(obs_dict[agent]).to(device)

                if agent in frozen_agents:
                  
                    with torch.no_grad():
                        dist, _ = policies[agent](ob)
                        act = dist.sample()
                    actions[agent] = act.cpu().item()
                else:
                    dist, val = policies[agent](ob)
                    act = dist.sample()
                    actions[agent] = act.cpu().item()

                    buffers[agent]["log_probs"].append(dist.log_prob(act))
                    buffers[agent]["values"].append(val.squeeze(-1))
                    buffers[agent]["entropies"].append(dist.entropy())

            next_obs_dict, step_rewards, terminations, truncations, infos = env.step(actions)

            for agent in env.agents:
                total_rewards[agent] += step_rewards[agent]
                if agent not in frozen_agents:
                    buffers[agent]["rewards"].append(step_rewards[agent])

            obs_dict = next_obs_dict
            done = any(terminations.values()) or any(truncations.values())

        for agent in env.possible_agents:
            if agent in frozen_agents:
                continue

            buf = buffers[agent]
            if len(buf["rewards"]) == 0:
                continue

            returns = []
            R = 0
            for r in reversed(buf["rewards"]):
                R = r + gamma * R
                returns.insert(0, R)

            returns = torch.tensor(returns, dtype=torch.float32).to(device)
            log_probs = torch.stack(buf["log_probs"]).to(device)
            values = torch.stack(buf["values"]).to(device)
            entropies = torch.stack(buf["entropies"]).to(device)

            advantages = returns - values.detach()

            actor_loss = -(log_probs * advantages).mean()
            critic_loss = nn.MSELoss()(values, returns)
            entropy_loss = -0.01 * entropies.mean()

            loss = actor_loss + 0.5 * critic_loss + entropy_loss

            optimizers[agent].zero_grad()
            loss.backward()
            optimizers[agent].step()

        avg_reward = np.mean(list(total_rewards.values()))

        if avg_reward > best_score:
            best_score = avg_reward
            for agent in env.possible_agents:
                if agent in frozen_agents:
                    continue
                best_policies[agent].load_state_dict(policies[agent].state_dict())
                torch.save(
                    policies[agent].state_dict(),
                    f"CaseStudy\\models\\NumAgent_{num_agent}_hare-{env.num_hare}_stag2-{env.num_stag2}_stag3-{env.num_stag3}_{agent}.pth"
                   
                )# _use_new_zipfile_serialization=False
            print(f" Episode {episode:03d}: New Highest Score {best_score:.2f}! Best Model Saved!")

        if episode % 20 == 0:
            avg_rew = np.mean(list(total_rewards.values()))
            summary = list(infos.values())[0] if infos else {}
            captures = summary.get("capture_counts", {})
            dist = summary.get("mean_agent_distance", 0.0)
            print(f"Episode {episode:03d} | Avg_Score: {avg_rew:.2f} | distance: {dist:.2f} | "
                  f"Capture: Hare={captures.get('hare',0)}, Stag2={captures.get('stag2',0)}, Stag3={captures.get('stag3',0)}")

    print(f"=== Traning Finished Best Score: {best_score:.2f} ===")
    return best_policies

if __name__ == "__main__":

    boundary_penalty = -100  
    move_penalty = -1 
    env = MultiTierStagHuntEnv(
        num_agents=1,
        grid_size=10.0,
        num_hare=6,     
        num_stag2=0,    
        num_stag3=0,    
        decision_period=5,  
        num_stack=10,
        render_mode="human"
    )

    trained_policies = train_independent_a2c(
        env=env,
        total_episodes=300,  
        lr=3e-4,           
        gamma=0.99,
        frozen_agents=["agent_0"],             
    )

    env.close()
