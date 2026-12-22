import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import curve_fit


sns.set_theme(style="ticks", font="Arial", font_scale=1.1)
plt.rcParams['pdf.fonttype'] = 42
path = r'C:\Users\wangy\Desktop\MARLproject\data_process\json'
num = 700


def custom_sigmoid_func(x, A, B):
    if B == 0:
        return x
    exp_neg_Bx = np.exp(-B * x)
    denominator2 = 1 + A * exp_neg_Bx
    return 1/denominator2

rows = []

for f in os.listdir(path):
    if not f.endswith('.json'): 
        continue
    
    parts = f.split('_')
    v1 = int(parts[0]) # Resource Level
    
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
                    'Agent1Score': loaded_dict['Agent1Score'][trial_key][l],
                    'Distance': loaded_dict['Distance'][trial_key][l]
                })

df = pd.DataFrame(rows)


def draw_sci_custom_sigmoid_plots(data, target_y='CooperateRatio'):
  
    data_clean = data.dropna(subset=[target_y, 'SocialPreference']).copy()
    
 
    g = sns.FacetGrid(data_clean, col="FullResource", col_wrap=3, height=4, aspect=1.1, sharey=True)
    

    g.map_dataframe(sns.scatterplot, x="SocialPreference", y=target_y, 
                    alpha=0.1, s=8, color='darkgray', edgecolor=None)

    resource_levels = sorted(data_clean['FullResource'].unique())
    colors = sns.color_palette("deep", len(resource_levels))


    for idx, (ax, (res_level, subset)) in enumerate(zip(g.axes.flat, data_clean.groupby("FullResource"))):
        

        summary = subset.groupby('SocialPreference')[target_y].mean().reset_index()
        x_data = summary['SocialPreference'].values
        y_data = summary[target_y].values
        
        try:
         
            p0 = [1.0, 3.0]
            

            popt, pcov = curve_fit(custom_sigmoid_func, x_data, y_data, 
                                  p0=p0, 
                                  bounds=([0.001, 0.001], [np.inf, np.inf]), 
                                  maxfev=10000)
            A_opt, B_opt = popt

            x_fit = np.linspace(-1, 1, 200)
            y_fit = custom_sigmoid_func(x_fit, A_opt, B_opt)

            y_pred = custom_sigmoid_func(x_data, A_opt, B_opt)
            ss_res = np.sum((y_data - y_pred)**2)
            ss_tot = np.sum((y_data - np.mean(y_data))**2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

            rmse = np.sqrt(np.mean((y_data - y_pred) ** 2))

            mae = np.mean(np.abs(y_data - y_pred))

            current_color = colors[idx % len(colors)]

            ax.plot(x_fit, y_fit, color=current_color, linestyle='--', lw=2.5, zorder=4,
                    label=f'Fit (A={A_opt:.3f}, B={B_opt:.3f})')

            sns.lineplot(data=subset, x="SocialPreference", y=target_y, 
                         ax=ax, color=current_color, errorbar='sd', marker='D', 
                         markersize=6, lw=0, zorder=3)

            def sci_format(val, decimals=2):
                if abs(val) >= 1000 or abs(val) <= 0.001:
                    return f'{val:.{decimals}e}'
                else:
                    return f'{val:.{decimals+2}f}'
  
            stats_text = (f'$R^2={r2:.4f}$\n'
                         f'$A={sci_format(A_opt, 3)}$\n'
                         f'$B={sci_format(B_opt, 3)}$\n'
                         f'RMSE={sci_format(rmse, 3)}\n'
                         f'MAE={sci_format(mae, 3)}')
            ax.text(0.05, 0.85, stats_text, transform=ax.transAxes, 
                    fontsize=9, verticalalignment='top', 
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
            
            ax.yaxis.grid(True, linestyle=':', alpha=0.6)
            ax.xaxis.grid(False)

            ax.set_xlim(-1, 1)

            y_start = custom_sigmoid_func(0, A_opt, B_opt)
            y_end = custom_sigmoid_func(1, A_opt, B_opt)
            
        except Exception as e:
            print(f"Resource {res_level} fitting failed: {e}")
            ax.plot(x_data, y_data, color='gray', linestyle=':', alpha=0.5, lw=1)

    g.set_axis_labels("Social Premise ($\\delta_{soc}$)", "Cooperation Rate (Ratio)")
    g.set_titles("Resource Level: {col_name}", weight='bold', fontsize=12)

    sns.despine(trim=True)
    
    g.fig.subplots_adjust(top=0.88, hspace=0.3, wspace=0.15)
    g.fig.suptitle("(a) Fit Curve of Cooperation Ratio across Resource Environments", 
                   weight='bold', fontsize=14)
    
    plt.savefig("Fig4.png", dpi=300, bbox_inches='tight')
    plt.savefig("SCI_Cooperation_CustomSigmoid_Fit.pdf", bbox_inches='tight')
    plt.show()

    return None

draw_sci_custom_sigmoid_plots(df)