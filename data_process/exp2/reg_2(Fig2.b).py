import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import curve_fit
from scipy.stats import pearsonr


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

def sigmoid_for_fitting(x, A, B, d_defect, d_coop):
    return custom_sigmoid_with_fixed_endpoints(x, A, B, FIXED_D_DEFECT, FIXED_D_COOP)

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


def draw_sci_violin_with_rawdata_and_fit(data):

    data_clean = data.dropna(subset=['Distance', 'SocialPreference']).copy()

    g = sns.FacetGrid(
        data_clean, 
        col="FullResource", 
        col_wrap=3, 
        height=4.5, 
        aspect=1.1, 
        sharey=True
    )

    colors = sns.color_palette("deep", 6)

    fit_results = {}

    for idx, (ax, (res_level, subset)) in enumerate(zip(g.axes.flat, data_clean.groupby("FullResource"))):

        pref_values = sorted(subset['SocialPreference'].unique())

        violin_parts = ax.violinplot(
            [subset[subset['SocialPreference'] == val]['Distance'].values for val in pref_values],
            positions=pref_values,
            widths=0.6,
            showmeans=False,
            showmedians=False,
            showextrema=False
        )

        for pc in violin_parts['bodies']:
            pc.set_facecolor(colors[idx % 6])
            pc.set_alpha(0.5)
            pc.set_edgecolor('black')
            pc.set_linewidth(0.5)

        for val in pref_values:
            y_data = subset[subset['SocialPreference'] == val]['Distance'].values
            jitter = np.random.normal(0, 0.08, size=len(y_data))
            x_jittered = np.full_like(y_data, val) + jitter
            
            ax.scatter(
                x_jittered, 
                y_data,
                color='black',
                alpha=0.05,
                s=6,
                edgecolor=None,
                zorder=1,
                rasterized=True
            )

        means = []
        for val in pref_values:
            mean_val = subset[subset['SocialPreference'] == val]['Distance'].mean()
            means.append(mean_val)

        ax.scatter(
            pref_values, 
            means, 
            color=colors[idx % 6], 
            marker='D', 
            s=60, 
            zorder=5, 
            edgecolor='white', 
            linewidth=0.8,
            label='Mean'
        )

        x_data = np.array(pref_values)
        y_data = np.array(means)
        
        if len(x_data) >= 3:  

            global FIXED_D_DEFECT, FIXED_D_COOP
            FIXED_D_DEFECT = y_data[0]  # δ_soc=0
            FIXED_D_COOP = y_data[-1]   # δ_soc=1
            
            try:
                p0 = [1.0, 3.0]  # [A, B]
                def fit_func(x, A, B):
                    return custom_sigmoid_with_fixed_endpoints(x, A, B, FIXED_D_DEFECT, FIXED_D_COOP)

                bounds = ([0.001, 0.001], [np.inf, 50.0]) 
                
                popt, pcov = curve_fit(
                    fit_func, 
                    x_data, 
                    y_data, 
                    p0=p0,
                    bounds=bounds,
                    maxfev=10000
                )
                
                A_opt, B_opt = popt

                x_fit = np.linspace(-1, 1, 200)
                y_fit = custom_sigmoid_with_fixed_endpoints(x_fit, A_opt, B_opt, 
                                                           FIXED_D_DEFECT, FIXED_D_COOP)

                y_pred = custom_sigmoid_with_fixed_endpoints(x_data, A_opt, B_opt,
                                                            FIXED_D_DEFECT, FIXED_D_COOP)
                
                # R²
                ss_res = np.sum((y_data - y_pred)**2)
                ss_tot = np.sum((y_data - np.mean(y_data))**2)
                r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
                
                # RMSE
                rmse = np.sqrt(np.mean((y_data - y_pred)**2))
                
                # MAE
                mae = np.mean(np.abs(y_data - y_pred))
                
                # correlation
                corr, p_val = pearsonr(x_data, y_data)
                
                # Fitting curves
                ax.plot(
                    x_fit, 
                    y_fit, 
                    color='black', 
                    linestyle='--', 
                    linewidth=2.0, 
                    zorder=4,
                    label=f'Sigmoid Fit (R²={r2:.3f})'
                )

                ax.scatter(
                    x_data, 
                    y_pred, 
                    color=colors[idx % 6], 
                    s=30, 
                    zorder=4, 
                    alpha=0.9,
                    edgecolor='white',
                    linewidth=0.5
                )
                
                ax.axvline(x=0, color='gray', linestyle=':', alpha=0.3, linewidth=0.5)
                ax.axvline(x=1, color='gray', linestyle=':', alpha=0.3, linewidth=0.5)

                ax.scatter([-1], [FIXED_D_DEFECT], color='red', marker='s', s=50, 
                          zorder=6, label=f'd_defect={FIXED_D_DEFECT:.2f}')
                ax.scatter([1], [FIXED_D_COOP], color='green', marker='s', s=50, 
                          zorder=6, label=f'd_coop={FIXED_D_COOP:.2f}')

                stats_text = (f'$R^2={r2:.3f}$\n'
                             f'$A={A_opt:.3f}$\n'
                             f'$B={B_opt:.3f}$\n'
                             f'RMSE={rmse:.3f}\n'
                             f'MAE={mae:.3f}\n'
                             f'd_defect={FIXED_D_DEFECT:.2f}\n'
                             f'd_coop={FIXED_D_COOP:.2f}')
                
                ax.text(
                    0.05, 0.95, stats_text, 
                    transform=ax.transAxes, 
                    fontsize=8, 
                    verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85, 
                             edgecolor='gray', linewidth=0.5)
                )

                fit_results[res_level] = {
                    'A': A_opt,
                    'B': B_opt,
                    'R2': r2,
                    'RMSE': rmse,
                    'MAE': mae,
                    'd_defect': FIXED_D_DEFECT,
                    'd_coop': FIXED_D_COOP
                }
                
                print(f"Resource {res_level}: A={A_opt:.3f}, B={B_opt:.3f}, R²={r2:.3f}, RMSE={rmse:.3f}")
                
            except Exception as e:
                print(f"Resource {res_level} fitting failed: {e}")
                from scipy.interpolate import interp1d
                try:
                    f_interp = interp1d(x_data, y_data, kind='cubic', fill_value='extrapolate')
                    x_fit = np.linspace(0, 1, 200)
                    y_fit = f_interp(x_fit)
                    ax.plot(x_fit, y_fit, color='black', linestyle=':', linewidth=1.5, 
                           zorder=4, label='Interpolation (cubic)')
                except:
                    pass

        ax.set_xticks(pref_values)
        ax.set_xticklabels([f'{v:.1f}' for v in pref_values], rotation=0)

        ax.grid(True, alpha=0.3)

        ax.set_title(f"Resource Level: {res_level}", weight='bold', fontsize=12)
        if idx == 0:
            ax.legend(loc='upper right', fontsize=8, framealpha=0.9)

    g.set_axis_labels("Social Premise ($\\delta_{soc}$)", "Inter-agent Distance")
    g.fig.subplots_adjust(top=0.88, hspace=0.3, wspace=0.15)
    g.fig.suptitle(
        "(b) Inter-agent Distance Distribution Fitting (Fixed Endpoints)", 
        weight='bold', 
        fontsize=14,
        y=0.98
    )
    plt.tight_layout()
    plt.savefig("FIg5.png", dpi=300, bbox_inches='tight')
    plt.savefig("SCI_Distance_Violin_Sigmoid_FixedEndpoints.pdf", bbox_inches='tight')
    plt.show()
    return fit_results


fit_results = draw_sci_violin_with_rawdata_and_fit(df)

print("\n" + "="*60)
print("Fitting Results Summary")
print("="*60)
for res, params in fit_results.items():
    print(f"Resource {res}: A={params['A']:.3f}, B={params['B']:.3f}, "
          f"R²={params['R2']:.3f}, RMSE={params['RMSE']:.3f}, "
          f"d_defect={params['d_defect']:.2f}, d_coop={params['d_coop']:.2f}")