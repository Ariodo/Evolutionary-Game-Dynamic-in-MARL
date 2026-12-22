import time
import torch
import torch.nn as nn
import numpy as np
from custom_envF import MultiTierStagHuntEnv  
from torch.distributions import Categorical
from custom_envF import  ActorCritic as ActorNetwork
import pygame
import os


def test_policy(env, path, frozen_agents=None, frozen_paths=None):
    """
    frozen_agents: list of agent names whose policies are frozen.
    frozen_paths: dict mapping frozen agent name -> .pth path.
                  If a frozen agent is not in this dict, its policy remains
                  randomly initialized and is NOT trained.
    """
    if frozen_agents is None:
        frozen_agents = []
    if frozen_paths is None:
        frozen_paths = {}
    frozen_agents = set(frozen_agents)

    obs_dim = env.obs_dim
    action_dim = 5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    actors = {}

    print("=== Loading Each Agent's .pth ===")
    for agent in env.possible_agents:
        actor = ActorNetwork(obs_dim, action_dim).to(device)

        if agent in frozen_agents:
            if agent in frozen_paths:
                file_path = frozen_paths[agent]
                try:
                    state_dict = torch.load(file_path, map_location=device)
                    actor.load_state_dict(state_dict)
                    print(f"  [✓] ")
                except FileNotFoundError:
                    print(f"  [❌]")
            else:
                print(f"  [✓] ")

            actor.eval()
            for p in actor.parameters():
                p.requires_grad = False
            actors[agent] = actor
        else:
            file_path = path + f'_{agent}.pth'
            try:
                state_dict = torch.load(file_path, map_location=device)
                actor.load_state_dict(state_dict)
                actor.eval()
                actors[agent] = actor
                print(f"  [✓] ")
            except FileNotFoundError:
                print(f"  [❌] ")
                return


    num_episodes = 500
    total_hare = 0
    total_stag1 = 0  
    total_stag2 = 0  
    total_dist = 0

    for ep in range(1, num_episodes + 1):
        obs_dict, _ = env.reset()
        episode_rewards = {agent: 0.0 for agent in env.possible_agents}
        done = False
        step_count = 0

        print(f"\n---------------- Episode {ep} Start ----------------")

        while not done:
            actions = {}
            for agent, obs in obs_dict.items():
                if agent in env.agents:
                    with torch.no_grad():
                        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
                        dist, _ = actors[agent](obs_tensor)

                        if agent in frozen_agents:
                            
                            act = dist.sample()
                            actions[agent] = act.item()
                        else:
                            
                            act = dist.sample()
                            actions[agent] = act.item()

            next_obs_dict, rewards, terminations, truncations, infos = env.step(actions)
            for agent, r in rewards.items():
                if agent in episode_rewards:
                    episode_rewards[agent] += r

            obs_dict = next_obs_dict
            step_count += 1
            done = any(terminations.values()) or any(truncations.values())

        summary = list(infos.values())[0] if infos else {}
        captures = summary.get("capture_counts", {})
        distance = summary.get("mean_agent_distance", 0.0)

        total_hare += captures.get("hare", 0)
        total_stag1 += captures.get("stag2", 0)
        total_stag2 += captures.get("stag3", 0)
        total_dist += distance

        team_reward = sum(episode_rewards.values())
        print(f"Episode {ep} Finish | Runing Step: {step_count}")
        print(f"Total Score: {team_reward:.2f}")
        print("Independent Score:")
        for agent, r in episode_rewards.items():
            print(f"  - {agent}: {r:.2f}")

        if hasattr(env, "capture_counts"):
            print("- Capture Counts:")
            print(f"  - Hare  : {env.capture_counts.get('hare', 0)}")
            print(f"  - Stag2: {env.capture_counts.get('stag2', 0)}")
            print(f"  - Stag3: {env.capture_counts.get('stag3', 0)}")

    total_denominator = 2 * total_stag1 + total_hare + 3 * total_stag2
    c_hare = total_hare / total_denominator if total_denominator > 0 else 0.0
    c_stag2 = 2 * total_stag1 / total_denominator if total_denominator > 0 else 0.0
    c_stag3 = 3 * total_stag2 / total_denominator if total_denominator > 0 else 0.0
    Dist = total_dist / num_episodes
    env.close()
    return c_hare, c_stag2, c_stag3, Dist
    

if __name__ == "__main__":

    resource_configs = [
        (36, 0, 0),  
        (32, 1, 0), 
        (11, 4, 1),
        ( 7, 5 ,1),
        (20, 4, 0), 
        (2 , 4, 2),
        (9,  0, 3),
        (0 , 9, 0), 
        (27, 0 ,0),
        (23,  3, 0),
        (0,  0, 3),
        (19, 2, 1),
    ]
    Delta_U1_U2 = []
    Delta_U1_U3 = []
    Delra_U2_U3 = []
    x1 = []
    x2 = []
    x3 = []
    C_hare = []
    C_stag2 = []
    C_stag3 = []
    Distance = []
    for num_hare, num_stag1, num_stag2 in resource_configs:
        env = MultiTierStagHuntEnv(
            num_agents=3,
            grid_size=10.0,
            num_hare=num_hare,
            num_stag2=num_stag1,
            num_stag3=num_stag2,   
            decision_period=3,  
            num_stack=10,
            render_mode=None
        )
        path = f"CaseStudy\\models\\NumAgent_{env.num_agents}_hare-{env.num_hare}_stag2-{env.num_stag2}_stag3-{env.num_stag3}"
        c_hare, c_stag2, c_stag3, distance = test_policy(
            env, path,
            frozen_agents=["agent_0"],
            frozen_paths={}  
        )
        Delta_U1_U2.append((num_hare-4*num_stag1)/(num_hare+num_stag1*4+num_stag2*9))
        Delta_U1_U3.append((num_hare-num_stag2*9)/(num_hare+num_stag1*4+num_stag2*9))
        Delra_U2_U3.append((num_stag1*4-num_stag2*9)/(num_hare+num_stag1*4+num_stag2*9))
        C_hare.append(c_hare)
        C_stag2.append(c_stag2)
        C_stag3.append(c_stag3)
        Distance.append(distance)
        x1.append(num_hare/(num_hare+num_stag1*4+num_stag2*9))
        x2.append(num_stag1*4/(num_hare+num_stag1*4+num_stag2*9))
        x3.append(num_stag2*9/(num_hare+num_stag1*4+num_stag2*9))
    save_path = 'CaseStudy\\data\\RandomF_agent2\\' 
    np.save(save_path + 'Dist.npy', Distance)
    np.save(save_path + 'C_hare.npy', C_hare)
    np.save(save_path + 'C_stag2.npy', C_stag2)
    np.save(save_path + 'C_stag3.npy', C_stag3) 
    np.save(save_path+'Delta_U1_U2.npy', np.array(Delta_U1_U2)) 
    np.save(save_path+'Delta_U1_U3.npy', np.array(Delta_U1_U3))
    np.save(save_path+'Delta_U2_U3.npy', np.array(Delra_U2_U3))
    np.save(save_path+'x1.npy', np.array(x1)) 
    np.save(save_path+'x2.npy', np.array(x2)) 
    np.save(save_path+'x3.npy', np.array(x3)) 

