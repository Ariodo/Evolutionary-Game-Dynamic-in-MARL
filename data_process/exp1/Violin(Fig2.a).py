import pandas as pd
import os
import numpy as np
from scipy import interpolate
import matplotlib.pyplot as plt
from scipy import stats

base_p = r'C:\Users\wangy\Desktop\MARLproject\data_process\data'
path1 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\1'
path2 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\2'
path22 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\2_3p'
path3 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\3'
path4 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\4'
path44 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\4_3p'
path5 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\5'
path6 = r'C:\Users\wangy\Desktop\MARLproject\data_process\data\6'

title = 'score'
#title = 'food1reward'
#title = 'distance'

for p in os.listdir(path1):
    if(p != title): continue
    folder = os.path.join(path1,p)
    for f in os.listdir(folder):        
        if not f.endswith('.csv'):
            continue           
        d_path = os.path.join(folder,f)
        df = pd.read_csv(d_path)
        data1 = df['Agent1Score'].to_numpy()   
        params = stats.norm.fit(data1)         
        mean1, std_dev1 =  params[0], params[1]

for p in os.listdir(path2):
    if(p != title): continue
    folder = os.path.join(path2,p)
    for f in os.listdir(folder):        
        if not f.endswith('.csv'):
            continue           
        d_path = os.path.join(folder,f)
        df = pd.read_csv(d_path)
        data2 = df['Agent1Score'].to_numpy()   
        params = stats.norm.fit(data2)         
        mean2, std_dev2 =  params[0], params[1]

for p in os.listdir(path22):
    if(p != title): continue
    folder = os.path.join(path22,p)
    for f in os.listdir(folder):        
        if not f.endswith('.csv'):
            continue           
        d_path = os.path.join(folder,f)
        df = pd.read_csv(d_path)
        data22 = df['Agent1Score'].to_numpy()   
        params = stats.norm.fit(data22)         
        mean22, std_dev22 =  params[0], params[1]

for p in os.listdir(path3):
    if(p != title): continue
    folder = os.path.join(path3,p)
    for f in os.listdir(folder):        
        if not f.endswith('.csv'):
            continue           
        d_path = os.path.join(folder,f)
        df = pd.read_csv(d_path)
        data3 = df['Agent1Score'].to_numpy()   
        params = stats.norm.fit(data3)         
        mean3, std_dev3 =  params[0], params[1]

for p in os.listdir(path4):
    if(p != title): continue
    folder = os.path.join(path4,p)
    for f in os.listdir(folder):        
        if not f.endswith('.csv'):
            continue           
        d_path = os.path.join(folder,f)
        df = pd.read_csv(d_path)
        data4 = df['Agent1Score'].to_numpy()   
        params = stats.norm.fit(data4)         
        mean4, std_dev4 =  params[0], params[1]

for p in os.listdir(path44):
    if(p != title): continue
    folder = os.path.join(path44,p)
    for f in os.listdir(folder):        
        if not f.endswith('.csv'):
            continue           
        d_path = os.path.join(folder,f)
        df = pd.read_csv(d_path)
        data44 = df['Agent1Score'].to_numpy()   
        params = stats.norm.fit(data4)         
        mean44, std_dev44 =  params[0], params[1]

for p in os.listdir(path5):
    if(p != title): continue
    folder = os.path.join(path5,p)
    for f in os.listdir(folder):        
        if not f.endswith('.csv'):
            continue           
        d_path = os.path.join(folder,f)
        df = pd.read_csv(d_path)
        data5 = df['Agent1Score'].to_numpy()   
        params = stats.norm.fit(data5)         
        mean5, std_dev5 =  params[0], params[1]

for p in os.listdir(path6):
    if(p != title): continue
    folder = os.path.join(path6,p)
    for f in os.listdir(folder):        
        if not f.endswith('.csv'):
            continue           
        d_path = os.path.join(folder,f)
        df = pd.read_csv(d_path)
        data6 = df['Agent1Score'].to_numpy()   
        params = stats.norm.fit(data6)         
        mean6, std_dev6 =  params[0], params[1]

import math
data = {
'Scene1_1': data1[:634],
'Scene1_2': data2[:634],#/79.63,
'Scene1_3': data22[:634],#/63.54,
'Scene2_1': data5[:634],
'Scene2_2': data4[:634],#/79.63,
'Scene2_3': data44[:634],#/63.54,
'Scene3_1': data6[:634],
'Scene3_2': data3[:634]#/79.63,
}
df = pd.DataFrame(data)

import seaborn as sns
import matplotlib.pyplot as plt


df_melted = df.melt(var_name='Scene', value_name=title)


sns.set_theme(style="whitegrid") 
plt.figure(figsize=(8, 6))


ax = sns.violinplot(
    data=df_melted, 
    x='Scene', 
    y=title,
    inner="quartile",   
    palette="pastel",   
    linewidth=1.5
)


sns.stripplot(data=df_melted, x='Scene', y=title, color="black", alpha=0.2, size=2)

plt.title(f'Distribution of {title} across Scenes', fontsize=14)
plt.xlabel('Experimental Scene', fontsize=12)
plt.ylabel(title, fontsize=12)

plt.savefig('./Distance.png', dpi=300, bbox_inches='tight')
plt.show()

