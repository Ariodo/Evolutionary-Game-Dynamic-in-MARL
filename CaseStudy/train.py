import numpy as np
import matplotlib.pyplot as plt
import torch


from custom_envF import MultiTierStagHuntEnv
from custom_envF import train_independent_a2c
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate_cooperation_ratio(env, policy=None, num_episodes=20):
    
    total_hare = 0
    total_stag1 = 0  
    total_stag2 = 0  
    total_dist = 0

    for ep in range(num_episodes):
        obs_dict, infos = env.reset()
        done = False

        while not done:
            actions = {}
            for agent in env.agents:
                if policy is None:
                    
                    actions[agent] = env.action_space(agent).sample()
                else:
                    model = policy[agent]
                    model.eval()
                    ob = torch.tensor(obs_dict[agent], dtype=torch.float32).unsqueeze(0).to(device)
                    with torch.no_grad():
                        
                        dist, _ = model(ob)
                        #actions[agent] = torch.argmax(dist.logits, dim=-1).item()
                        act = dist.sample()
                        actions[agent] = act.item()

            obs_dict, rewards, terminations, truncations, infos = env.step(actions)
            done = any(terminations.values()) or any(truncations.values())

        summary = list(infos.values())[0] if infos else {}
        captures = summary.get("capture_counts", {})
        distance = summary.get("mean_agent_distance",{})

        total_hare += captures.get("hare", 0)
        total_stag1 += captures.get("stag2", 0) 
        total_stag2 += captures.get("stag3", 0) 
        total_dist += distance

    coop_numerator = 2 * total_stag1 + 3 * total_stag2
    total_denominator = coop_numerator + 1 * total_hare

    if total_denominator == 0:
        c_ratio = 0.0
    else:
        c_ratio = coop_numerator / total_denominator
    Dist = total_dist / num_episodes
    return c_ratio, Dist

def run_delta_soc_sweep_and_plot():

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

    delta_soc_list = []
    c_ratio_list = []
    distance_list = []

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

        delta_soc = env.delta_soc
        delta_soc_list.append(delta_soc)

        trained_policies = train_independent_a2c(
        env=env,
        total_episodes=1000,  
        lr=3e-4,            
        gamma=0.99,           
        device = device,
        frozen_agents=[]#"agent_0"
        )
        env.close()
        print("Training Finished and models are saved as .pth files!")

if __name__ == "__main__":
    run_delta_soc_sweep_and_plot()