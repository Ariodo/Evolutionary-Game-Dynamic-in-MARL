import pandas as pd
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

path = r'C:\Users\wangy\Desktop\MARLproject\data_process\json'
num = 700


all_data = []

for f in os.listdir(path):
    if not f.endswith('.json'): continue
    
    
    parts = f.split('_')
    v1 = int(parts[0])      # FullResource (X)
    
  
    k2_str = parts[1].replace('.json', '')
    try:
        k2 = float(k2_str)
    except:
        
        k2_parts = k2_str.split('.')
        k2 = float(k2_parts[0] + '.' + k2_parts[1])

    file_path = os.path.join(path, f)
    with open(file_path, 'r') as file:
        loaded_dict = json.load(file)

    
    for i in range(1, 9):
        trial_key = str(i)
        if trial_key not in loaded_dict['Agent1Score']: continue
        
        current_num = min(num, len(loaded_dict['Agent1Score'][trial_key]), len(loaded_dict['Agent2Score'][trial_key]), len(loaded_dict['FoodConsumeRate'][trial_key]))
        
        for l in range(current_num):
            if k2==0:
                Food2Reward = 0
            else:
                if(l>=len(loaded_dict['Food2Reward'][trial_key])): break
                Food2Reward = loaded_dict['Food2Reward'][trial_key][l]
            if k2==1:
                Agent1Food1Reward = 0
                Agent2Food1Reward = 0
            else:
                if(l>=len(loaded_dict['Agent1Food1Reward'][trial_key])): break
                if(l>=len(loaded_dict['Agent2Food1Reward'][trial_key])): break
                Agent1Food1Reward = loaded_dict['Agent1Food1Reward'][trial_key][l]
                Agent2Food1Reward = loaded_dict['Agent2Food1Reward'][trial_key][l]
            
            all_data.append({
                'FullResource': v1,
                'SocialPremise': k2,
                'Agent1Score': loaded_dict['Agent1Score'][trial_key][l],
                'Agent2Score': loaded_dict['Agent2Score'][trial_key][l],
                'Agent1Food1Reward': Agent1Food1Reward,
                'Agent2Food1Reward': Agent2Food1Reward,
                'Food2Reward': Food2Reward,
                'Distance': loaded_dict['Distance'][trial_key][l],
                'FoodConsumeRate': loaded_dict['FoodConsumeRate'][trial_key][l]
            })


df = pd.DataFrame(all_data)

df['SocialPremise'] = df['SocialPremise'].round(2) 
df['FullResource'] = df['FullResource'].astype(int) 


def draw_faceted_heatmap(data, value_col, title_name):

    pivot_df = data.groupby(['SocialPremise', 'FullResource'])[value_col].mean().reset_index()
      
    plt.figure(figsize=(10, 8))

    matrix = pivot_df.pivot(index="SocialPremise", columns="FullResource", values=value_col)
    
    ax = sns.heatmap(matrix, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={'label': value_col})
    
    ax.invert_yaxis()
    plt.title(f'Heatmap of {title_name}', fontsize=15)
    plt.savefig(title_name+'.png', dpi=300, bbox_inches='tight')  
    plt.show()   
    plt.close()

draw_faceted_heatmap(df, 'Agent1Score', 'Agent1Scores')
draw_faceted_heatmap(df, 'Agent2Score', 'Agent2Scores')
draw_faceted_heatmap(df, 'Distance', 'Inter-agent Distance')
draw_faceted_heatmap(df, 'FoodConsumeRate', 'FoodConsumeRates')

draw_faceted_heatmap(df, 'Agent1Food1Reward', 'Agent1Food1Rewards')
draw_faceted_heatmap(df, 'Agent2Food1Reward', 'Agent2Food1Rewards')
draw_faceted_heatmap(df, 'Food2Reward', 'Food2Rewards')
