
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from scipy import stats
# dist 4 2agents: 79.63
# dist 4 3agents: 63.54
# randomX = random2.Next(-34, 31); 65
# randomY = random2.Next(-23, 23); 46
path = r"C:\Users\wangy\Desktop\MARLproject\data_process\data"

def load_data(value1,name):
    X = []
    for folder in os.listdir(path): # 1
        if (folder!=value1):
            continue
        f_path = os.path.join(path,folder)
        for file in os.listdir(f_path): # score
            if(file!=name):
                continue
            fi = os.path.join(f_path,file)
            for ff in os.listdir(fi):
                f = os.path.join(fi,ff)
                df = pd.read_csv(f)
                Data = df["Distance"].to_numpy()
                for d in Data:
                    if value1[-1] =='p':
                        X.append(d/79.63) 
                    else:
                        X.append(d/63.54) 
    return X

values = ["2","2_3p","4","4_3p","3"]
Y = []
for v in values:   
    x = load_data(v,'distance')
    Y.append(x)

import pandas as pd
import scipy.stats as stats

groups = Y

f_stat, p_value = stats.f_oneway(*groups)

print(f"F-statistic: {f_stat:.4f}")
print(f"p-value: {p_value:.4e}")