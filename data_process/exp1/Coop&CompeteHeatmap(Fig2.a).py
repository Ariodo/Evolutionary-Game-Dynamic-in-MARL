import pandas as pd
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

path = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap'



all_data = []

for f in os.listdir(path):
   
    if f[-1] == 'p': continue
    

    parts = f.split('_')
    v1 = int(parts[0])      # FullResource (X)
    
 
    k2_str = parts[1]
    k2 = float(k2_str)

    file_path1 = os.path.join(path, f,'Agent1Score.csv')
    file_path2 = os.path.join(path, f+'_1p','Agent1Score.csv')


    loaded_dict_2p = pd.read_csv(file_path1)

    loaded_dict_1p = pd.read_csv(file_path2)
    
    s2 = loaded_dict_2p['Agent1Score'].mean()
    s1 = loaded_dict_1p['Agent1Score'].mean()
          
    all_data.append({
        'FullResource': v1,
        'SocialPremise': k2,
        'Score_Diff': s2-s1,
    })

#  DataFrame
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


draw_faceted_heatmap(df, 'Score_Diff', 'ScoreDifference')
