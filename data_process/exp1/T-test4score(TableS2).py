
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from scipy import stats

path = r"C:\Users\wangy\Desktop\MARLproject\data_process\data"
def load_data(value1,value2,name):
    X = []
    Y = []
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
                Data = df["Agent1Score"].to_numpy()
                for d in Data:
                    X.append(d)  
    for folder in os.listdir(path): # 1
        if (folder!=value2):
            continue
        f_path = os.path.join(path,folder)
        for file in os.listdir(f_path): # score
            if(file!=name):
                continue
            fi = os.path.join(f_path,file)
            for ff in os.listdir(fi):
                f = os.path.join(fi,ff)
                df = pd.read_csv(f)
                Data = df["Agent1Score"].to_numpy()
                for d in Data:
                    Y.append(d)  
    return X, Y
da,db = load_data('3','6','score')
l = min(len(da),len(db))
da = np.array(da[:l])
db = np.array(db[:l])
var_a = np.var(da, ddof=1) 
var_b = np.var(db, ddof=1)
print(f"A-variance: {var_a:.2f}")
print(f"B-variance: {var_b:.2f}")
t_stat, p_value = stats.ttest_ind(
    a=da, 
    b=db, 
    equal_var=False,  
    alternative='two-sided'
)

print(f"\nmean value difference: {da.mean() - db.mean():.2f}")
print(f"t : {t_stat:.4f}")
print(f"p : {p_value:.4f}")