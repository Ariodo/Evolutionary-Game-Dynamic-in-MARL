import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import curve_fit

def load_data():
    path = r'C:\Users\wangy\Desktop\MARLproject\data_process\json'
    num = 700
    rows = []

    for f in os.listdir(path):
        if not f.endswith('.json'): 
            continue
        
        parts = f.split('_')
        v1 = int(parts[0])
        
        k2_str = parts[1].replace('.json', '')
        try:
            k2 = float(k2_str)
        except ValueError:
            k2_parts = k2_str.split('.')
            k2 = float(k2_parts[0] + '.' + k2_parts[1])
            
        file_path = os.path.join(path, f)
        with open(file_path, 'r') as file:
            loaded_dict = json.load(file)

        for i in range(1, 9):
            trial_key = str(i)
            if trial_key not in loaded_dict['Agent1Score']: 
                continue
            
            current_num = min(num, 
                              len(loaded_dict['Agent1Score'][trial_key]), 
                              len(loaded_dict['Agent2Score'][trial_key]), 
                              len(loaded_dict['FoodConsumeRate'][trial_key]))
            
            for l in range(current_num):
                d11 = loaded_dict['Agent1Food1Reward'][trial_key][l] / 500 if k2 != 1 else 0
                d12 = loaded_dict['Agent2Food1Reward'][trial_key][l] / 500 if k2 != 1 else 0
                d2 = loaded_dict['Food2Reward'][trial_key][l] / 1000 if k2 != 0 else 0
                
                denom = 2*d2 + d11 + d12
                coop_ratio = 2*d2 / denom if denom != 0 else np.nan
                
                if not np.isnan(coop_ratio):
                    rows.append({
                        'FullResource': v1,
                        'SocialPreference': 2*k2-1,
                        'CooperateRatio': coop_ratio,
                    })

    return pd.DataFrame(rows)

def custom_sigmoid_func(x, A, B):
    if B == 0:
        return x
    exp_neg_Bx = np.exp(-B * x)
    denominator2 = 1 + A * exp_neg_Bx
    return 1/denominator2

df = load_data()

sp_values = sorted(df['SocialPreference'].unique())

merged_summary = df.groupby('SocialPreference')['CooperateRatio'].agg(['mean', 'std', 'count']).reset_index()
merged_summary.columns = ['SocialPreference', 'mean_coop', 'std_coop', 'n']

x_data = merged_summary['SocialPreference'].values
y_data = merged_summary['mean_coop'].values
y_std = merged_summary['std_coop'].values

print(merged_summary.head(10).to_string(index=False))

print("\n" + "=" * 70)
print("-" * 60)

p0 = [1.0, 3.0]

try:
    popt, pcov = curve_fit(custom_sigmoid_func, x_data, y_data, 
                          p0=p0, 
                          maxfev=100000)
    A_opt, B_opt = popt
    perr = np.sqrt(np.diag(pcov))
    
    print(f"A = {A_opt:.6f} ± {perr[0]:.6f}")
    print(f"B = {B_opt:.6f} ± {perr[1]:.6f}")
    
    y_pred = custom_sigmoid_func(x_data, A_opt, B_opt)
    ss_res = np.sum((y_data - y_pred)**2)
    ss_tot = np.sum((y_data - np.mean(y_data))**2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    rmse = np.sqrt(np.mean((y_data - y_pred) ** 2))
    
    print(f"R² = {r2:.6f}")
    print(f"RMSE = {rmse:.6f}")
    
except Exception as e:
    print(f"Failed: {e}")
    A_opt, B_opt = 1.0, 3.0
    perr = [0, 0]
    r2, rmse = 0, 0

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax1 = axes[0]

ax1.scatter(df['SocialPreference'], df['CooperateRatio'], 
           alpha=0.5, s=2, color='lightgray', edgecolor=None, label='Raw data')


ax1.errorbar(x_data, y_data, yerr=y_std, 
            fmt='o', color='steelblue', ecolor='gray', 
            capsize=3, markersize=6, label='Mean ± Std')

x_fit = np.linspace(-1, 1, 200) #
y_fit = custom_sigmoid_func(x_fit, A_opt, B_opt)
ax1.plot(x_fit, y_fit, color='red', linestyle='-', lw=2, 
        label=f'Fit: A={A_opt:.3e}, B={B_opt:.3e}')

ax1.set_xlabel('Social Preference ($\\delta_{soc}$)', fontsize=12)
ax1.set_ylabel('Cooperation Rate', fontsize=12)
ax1.set_title('Merged Data (All Resource Levels)', fontsize=13, weight='bold')
ax1.set_ylim(0, 1)
ax1.set_xlim(-1, 1) #
ax1.legend(loc='best', fontsize=10)
ax1.grid(True, linestyle=':', alpha=0.5)

stats_text = (
    f'$A = {A_opt:.4f} \\pm {perr[0]:.4f}$\n'
    f'$B = {B_opt:.4f} \\pm {perr[1]:.4f}$\n'
    f'$R^2 = {r2:.4f}$\n'
    f'RMSE = {rmse:.4f}\n'
    f'N = {len(df):,}'
)
ax1.text(0.05, 0.85, stats_text, transform=ax1.transAxes, 
        fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'))

ax2 = axes[1]

resource_levels = sorted(df['FullResource'].unique())
colors = sns.color_palette("husl", len(resource_levels))

for idx, res in enumerate(resource_levels):
    subset = df[df['FullResource'] == res]
    summary_sub = subset.groupby('SocialPreference')['CooperateRatio'].mean().reset_index()
    x_sub = summary_sub['SocialPreference'].values
    y_sub = summary_sub['CooperateRatio'].values
    
    if len(x_sub) > 3:
        try:
            popt_sub, _ = curve_fit(custom_sigmoid_func, x_sub, y_sub, 
                                   p0=[1.0, 3.0], maxfev=10000)
            y_fit_sub = custom_sigmoid_func(x_fit, popt_sub[0], popt_sub[1])
            ax2.plot(x_fit, y_fit_sub, color=colors[idx], lw=1.0, alpha= 1)
        except:
            pass


ax2.plot(x_fit, y_fit, color='red', linestyle='-', lw=2, 
        label='Merged Fit', zorder=10)

ax2.set_xlabel('Social Preference ($\\delta_{soc}$)', fontsize=12)
ax2.set_ylabel('Cooperation Rate', fontsize=12)
ax2.set_title('Comparison: Merged vs Individual Resource Levels', fontsize=13, weight='bold')
ax2.set_ylim(0, 1)
ax2.set_xlim(-1, 1) #
ax2.legend(loc='best', fontsize=10)
ax2.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.savefig("Merged_Fit_Comparison.png", dpi=300, bbox_inches='tight')
plt.savefig("Merged_Fit_Comparison.pdf", bbox_inches='tight')
plt.show()


print("\n" + "=" * 70)
print("=" * 70)

print(f"""
parameter:
  A = {A_opt:.6f} ± {perr[0]:.6f}
  B = {B_opt:.6f} ± {perr[1]:.6f}

boundary:
  f(0) = {custom_sigmoid_func(0, A_opt, B_opt):.10f} 
  f(1) = {custom_sigmoid_func(1, A_opt, B_opt):.10f} 

Performance:
  R²  = {r2:.6f}
  RMSE = {rmse:.6f}
  Number = {len(df):,}

function
  f(x) = (1-e^(-B·x))/(1-e^(-B)) · (1+A·e^(-B))/(1+A·e^(-B·x))
  
  A = {A_opt:.4f}, B = {B_opt:.4f}
""")