import pandas as pd
import os
import numpy as np
from scipy import interpolate
import matplotlib.pyplot as plt
from scipy import stats


path1 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_0'
path11 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_0_1p'
path2 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_0.16'
path22 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_0.16_1p'
path3 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_0.33'
path33 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_0.33_1p'
path4 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_0.5'
path44 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_0.5_1p'
path5 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_0.66'
path55 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_0.66_1p'
path6 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_0.83'
path66 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_0.83_1p'
path7 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_1'
path77 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\heatmap\24_1_1p'

title = 'Agent1Score.csv'
#title = 'food2reward'
#title = 'distance',,(path7,path77),'24_1'
PATH = [(path1,path11),(path2,path22),(path3,path33),(path4,path44),(path5,path55),(path6,path66)]
scene_name = ['24_0','24_0.16','24_0.33','24_0.5','24_0.66','24_0.83']
raw_data = {}
i=0
for (path1, path2) in PATH:
    for p in os.listdir(path1):
        if(p != title): continue
        folder = os.path.join(path1,p)       
        if not folder.endswith('.csv'):
            continue           
        d_path = folder
        df = pd.read_csv(d_path)
        data1 = df['Agent1Score'].to_numpy()   
    for p in os.listdir(path2):
        if(p != title): continue
        folder = os.path.join(path2,p)             
        if not folder.endswith('.csv'):
            continue           
        d_path = folder
        df = pd.read_csv(d_path)
        data2 = df['Agent1Score'].to_numpy()
    raw_data[scene_name[i]] = {'1': data2[:634], '2': data1[:634]}
    i = i+1



import math
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


rows = []

for scene_name, numbers in raw_data.items():
    for num_label, values in numbers.items():
        for v in values:
            rows.append({
                'Scene': scene_name,
                'AgentNumber': num_label,
                'ScoreValue': v
            })

df_final = pd.DataFrame(rows)


plt.figure(figsize=(8, 6))


sns.violinplot(
    data=df_final, 
    x='Scene', 
    y='ScoreValue', 
    hue='AgentNumber', 
    split=True,      
    inner="quart",    
    #inner="box",
    palette="Pastel1" 
)

plt.title("Turning Point (Resource=24)")
plt.savefig('./split_violin_plot.png', bbox_inches='tight', dpi=300)
plt.show()