import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import curve_fit
from scipy.stats import pearsonr
from scipy.interpolate import interp1d


sns.set_theme(style="whitegrid", font="Arial", font_scale=1.1)
plt.rcParams['pdf.fonttype'] = 42

path = r'C:\Users\wangy\Desktop\MARLproject\data_process\json'
num = 700


def custom_sigmoid_with_fixed_endpoints(x, A, B, d_defect, d_coop):
    B = max(B, 0.001)
    A = max(A, 0.001)   
    exp_neg_Bx = np.exp(-B * x)
    denominator2 = 1 + A * exp_neg_Bx
    S_x = 1/denominator2
    
    distance = d_defect - (d_defect - d_coop) * S_x
    return distance


print("=" * 70)
print("=" * 70)

rows = []

for f in os.listdir(path):
    if not f.endswith('.json'): 
        continue
    
    parts = f.split('_')
    v1 = int(parts[0])  # Resource Level
    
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
                          len(loaded_dict['Distance'][trial_key]))
        
        for l in range(current_num):
            rows.append({
                'FullResource': v1,
                'SocialPreference': 2*k2-1,
                'Distance': loaded_dict['Distance'][trial_key][l]
            })

df = pd.DataFrame(rows)
print(f"Data Number: {len(df)}")
print(f"Resource Level: {sorted(df['FullResource'].unique())}")
print(f"Social Premise: {sorted(df['SocialPreference'].unique())}")



merged_summary = df.groupby('SocialPreference')['Distance'].agg(['mean', 'std', 'count']).reset_index()
merged_summary.columns = ['SocialPreference', 'mean_dist', 'std_dist', 'n']

print(f" {len(merged_summary)} SocialPreference levels in total")
print("\ndata preview:")
print(merged_summary.to_string(index=False))

x_data = merged_summary['SocialPreference'].values
y_data = merged_summary['mean_dist'].values
y_std = merged_summary['std_dist'].values

FIXED_D_DEFECT = y_data[0]  
FIXED_D_COOP = y_data[-1]   

print(f" d_defect = {FIXED_D_DEFECT:.4f}, d_coop = {FIXED_D_COOP:.4f}")

def fit_func(x, A, B):
    return custom_sigmoid_with_fixed_endpoints(x, A, B, FIXED_D_DEFECT, FIXED_D_COOP)

try:
    p0 = [1.0, 3.0]
    popt, pcov = curve_fit(fit_func, x_data, y_data, p0=p0, 
                          bounds=([0.001, 0.001], [np.inf, 50.0]), 
                          maxfev=20000)
    A_opt, B_opt = popt
    perr = np.sqrt(np.diag(pcov))
    
    print(f"A = {A_opt:.6f} ± {perr[0]:.6f}")
    print(f"B = {B_opt:.6f} ± {perr[1]:.6f}")
    
    y_pred = fit_func(x_data, A_opt, B_opt)
    ss_res = np.sum((y_data - y_pred)**2)
    ss_tot = np.sum((y_data - np.mean(y_data))**2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    rmse = np.sqrt(np.mean((y_data - y_pred)**2))
    mae = np.mean(np.abs(y_data - y_pred))
    corr, p_val = pearsonr(x_data, y_data)
    
    print(f"R² = {r2:.6f}")
    print(f"RMSE = {rmse:.6f}")
    print(f"MAE = {mae:.6f}")
    print(f"Pearson r = {corr:.6f}")
    
except Exception as e:
    print(f"Failed: {e}")
    A_opt, B_opt = 1.0, 3.0
    perr = [0, 0]
    r2, rmse, mae, corr = 0, 0, 0, 0


fig, axes = plt.subplots(1, 2, figsize=(14, 5))


ax1 = axes[0]


ax1.scatter(df['SocialPreference'], df['Distance'], 
           alpha=0.5, s=2, color='lightgray', edgecolor=None, label='Raw data')

ax1.errorbar(x_data, y_data, yerr=y_std, 
            fmt='o', color='steelblue', ecolor='gray', 
            capsize=3, markersize=8, label='Mean ± Std')


x_fit = np.linspace(-1, 1, 200)
y_fit = fit_func(x_fit, A_opt, B_opt)
ax1.plot(x_fit, y_fit, color='red', linestyle='-', lw=2, 
        label=f'Fit: A={A_opt:.3f}, B={B_opt:.3f}')


ax1.scatter([-1], [FIXED_D_DEFECT], color='red', marker='s', s=80, 
           zorder=6, label=f'd_defect={FIXED_D_DEFECT:.2f}')
ax1.scatter([1], [FIXED_D_COOP], color='green', marker='s', s=80, 
           zorder=6, label=f'd_coop={FIXED_D_COOP:.2f}')

ax1.set_xlabel('Social Preference ($\\delta_{soc}$)', fontsize=12)
ax1.set_ylabel('Inter-agent Distance', fontsize=12)
ax1.set_title('(c) Merged Data (All Resource Levels)', fontsize=13, weight='bold')
ax1.set_xlim(-1, 1)
ax1.legend(loc='best', fontsize=10, framealpha=0.9)
ax1.grid(True, linestyle=':', alpha=0.5)

stats_text = (
    f'$A = {A_opt:.4f} \\pm {perr[0]:.4f}$\n'
    f'$B = {B_opt:.4f} \\pm {perr[1]:.4f}$\n'
    f'$R^2 = {r2:.4f}$\n'
    f'RMSE = {rmse:.4f}\n'
    f'MAE = {mae:.4f}\n'
    f'Pearson r = {corr:.4f}\n'
    f'd_defect = {FIXED_D_DEFECT:.2f}\n'
    f'd_coop = {FIXED_D_COOP:.2f}'
)
ax1.text(0.05, 0.95, stats_text, transform=ax1.transAxes, 
        fontsize=9, verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85, 
                 edgecolor='gray', linewidth=0.5))


ax2 = axes[1]

resource_levels = sorted(df['FullResource'].unique())
colors = sns.color_palette("husl", len(resource_levels))


for idx, res in enumerate(resource_levels):
    subset = df[df['FullResource'] == res]
    summary = subset.groupby('SocialPreference')['Distance'].mean().reset_index()
    x_sub = summary['SocialPreference'].values
    y_sub = summary['Distance'].values
    
    if len(x_sub) >= 3:
        d_defect_sub = y_sub[0]
        d_coop_sub = y_sub[-1]
        
        try:
            def fit_func_sub(x, A, B):
                return custom_sigmoid_with_fixed_endpoints(x, A, B, d_defect_sub, d_coop_sub)
            
            popt_sub, _ = curve_fit(fit_func_sub, x_sub, y_sub, 
                                   p0=[1.0, 3.0], bounds=([0.001, 0.001], [np.inf, 50.0]), 
                                   maxfev=10000)
            y_fit_sub = custom_sigmoid_with_fixed_endpoints(x_fit, popt_sub[0], popt_sub[1],
                                                           d_defect_sub, d_coop_sub)
            ax2.plot(x_fit, y_fit_sub, color=colors[idx], lw=1.0, alpha=1,
                    label=f'R{res}' if idx < 5 else '')
        except:
            pass


ax2.plot(x_fit, y_fit, color='red', linestyle='-', lw=2, 
        label='Merged Fit', zorder=10)

ax2.set_xlabel('Social Preference ($\\delta_{soc}$)', fontsize=12)
ax2.set_ylabel('Inter-agent Distance', fontsize=12)
ax2.set_title('(d) Comparison: Merged vs Individual Resource Levels', fontsize=13, weight='bold')
ax2.set_xlim(-1, 1)
ax2.legend(loc='best', ncol=2, fontsize=8,framealpha=0.9)
ax2.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.savefig("Distance_Merged_Fit.png", dpi=300, bbox_inches='tight')
plt.savefig("Distance_Merged_Fit.pdf", bbox_inches='tight')
plt.show()


print("\n" + "=" * 70)
print("=" * 70)

print(f"""
Merged Fit Parameters:
┌─────────────────────────────────────────────────────────────┐
│  parameter  │  value    │  variance    │  95% CI                  │
├─────────────────────────────────────────────────────────────┤
│  A      │  {A_opt:.4f}  │  {perr[0]:.4f}  │  [{A_opt-1.96*perr[0]:.4f}, {A_opt+1.96*perr[0]:.4f}] │
│  B      │  {B_opt:.4f}  │  {perr[1]:.4f}  │  [{B_opt-1.96*perr[1]:.4f}, {B_opt+1.96*perr[1]:.4f}] │
└─────────────────────────────────────────────────────────────┘

FIxed points:
  d_defect = {FIXED_D_DEFECT:.4f}  (δ=0)
  d_coop = {FIXED_D_COOP:.4f}    (δ=1)

Performance:
  R²  = {r2:.4f}
  RMSE = {rmse:.4f}
  MAE = {mae:.4f}
  Pearson r = {corr:.4f}
  Number = {len(df):,}

Function:
  E[Distance](δ) = d_defect - (d_defect - d_coop) · S(δ)
  S(δ) = (1-e^(-B·δ))/(1-e^(-B)) · (1+A·e^(-B))/(1+A·e^(-B·δ))
  A = {A_opt:.4f}, B = {B_opt:.4f}
""")

fit_params = {
    'A': A_opt,
    'B': B_opt,
    'A_std': perr[0],
    'B_std': perr[1],
    'd_defect': FIXED_D_DEFECT,
    'd_coop': FIXED_D_COOP,
    'R2': r2,
    'RMSE': rmse,
    'MAE': mae,
    'n_samples': len(df)
}

with open('distance_merged_fit_params.json', 'w') as f:
    json.dump(fit_params, f, indent=4)
print("\n Saved at distance_merged_fit_params.json")