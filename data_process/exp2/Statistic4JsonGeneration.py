import pandas as pd
import os
import numpy as np
from scipy import interpolate
import matplotlib.pyplot as plt
import json
import os

path = r'C:\Users\wangy\Desktop\MARLproject\data_process\s3_ext'
Name = ["Agent1Food1Reward","Agent2Food1Reward","Agent1Score","Agent2Score","Distance","Food2Reward","FoodConsumeRate"]
Env = ['4_0','4_1','8_0','8_0.5','8_1','12_0','12_0.33','12_0.66','12_1','16_0','16_0.25','16_0.5','16_0.75','16_1','20_0','20_0.2','20_0.4','20_0.6','20_0.8','20_1','24_0','24_0.16','24_0.33','24_0.5','24_0.66','24_0.83','24_1']
for env in Env:   
    file = os.path.join(r'C:\Users\wangy\Desktop\MARLproject\data_process\json',env+'.json')
    if (not os.path.exists(file)):
        D = {}
        for n in Name:
            Y = {}
            for i in range(1,9):
                Y[i] = []
            D[n] =  Y
        with open(file, 'w') as f:
            json.dump(D, f)

    for p in os.listdir(path): #8_0
        if(p != env): continue
        folder = os.path.join(path,p)   
        for f in os.listdir(folder): #Agent1Score
            if not f.endswith('.csv') or f=='FailedTry.csv':
                continue   
            name = f.split('.')[0]        
            if  os.path.exists(file):
                with open(file) as jf:
                    Data = json.load(jf)
                    Y = Data[name]  
            d_path = os.path.join(folder,f)
            df = pd.read_csv(d_path)
            scene_id = df['SceneID'].to_numpy()  
            value_data = df[name].to_numpy()           
            #sum = 0
            for i in range(1,9):
                idx = np.where(scene_id == i)   
                y_data = value_data[idx]
                for y in y_data:
                    Y[str(i)].append(float(y)) 
            Data[name] = Y
            with open(file, 'w') as f:
                json.dump(Data, f)
