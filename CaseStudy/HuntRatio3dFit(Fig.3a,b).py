import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import curve_fit
from mpl_toolkits.mplot3d import Axes3D


sns.set_theme(style="ticks", font="Arial", font_scale=1.1)
plt.rcParams['pdf.fonttype'] = 42
path = r'CaseStudy\data\Random_agent3'


def custom_sigmoid_func_2d(X, A, B, C):
    x1, x2 = X
    exp_neg_Bx1 = np.exp(-B * x1)
    exp_neg_Dx2 = np.exp(-B * x2)
    term1 = 1 + A * exp_neg_Bx1 + C * exp_neg_Dx2
    return 1 / term1


def fit_func_2d(X, A, B, C):
    """包装函数，使curve_fit能处理双变量"""
    return custom_sigmoid_func_2d(X, A, B, C)


x12 = None  
x13 = None  
x23 = None
x21 = None  
x31 = None  
x32 = None
y1 = None   
y2 = None 
y3 = None 

for f in os.listdir(path):
    if f == 'Delta_U1_U2.npy':
        x12 = np.load(os.path.join(path, f))
    elif f == 'Delta_U1_U3.npy':  
        x13 = np.load(os.path.join(path, f))
    elif f == 'Delta_U2_U3.npy':  
        x23 = np.load(os.path.join(path, f))
    elif f == 'C_hare.npy':
        y1 = np.load(os.path.join(path, f))
        print("Hare!!!!!!!!!!")
        print(np.mean(y1))
    elif f == 'C_stag2.npy':  
        y2 = np.load(os.path.join(path, f))
        print("Stg2!!!!!!!!!!")
        print(np.mean(y2))
    elif f == 'C_stag3.npy':  
        y3 = np.load(os.path.join(path, f))
        print("Stg3!!!!!!!!!!")
        print(np.mean(y3))
x21 = -1*x12
x31 = -1*x13 
x32 = -1*x23

print("\n" + "=" * 60)




X_data = np.array([x12, x13])
try:
    p0 = [10.0, 10.0, 10.0] 
    popt, pcov = curve_fit(
        fit_func_2d, 
        X_data, 
        y1, 
        p0=p0,
        bounds=([0.001, 0.001, 0.001], [np.inf, np.inf, np.inf]),
        maxfev=100000
    )
    A_opt, B_opt, C_opt = popt
    perr = np.sqrt(np.diag(pcov))    
    print(f"A = {A_opt:.6f} ± {perr[0]:.6f}")
    print(f"B = {B_opt:.6f} ± {perr[1]:.6f}")
    print(f"C = {C_opt:.6f} ± {perr[2]:.6f}")   

    y_pred = fit_func_2d(X_data, A_opt, B_opt, C_opt)
    ss_res = np.sum((y1 - y_pred) ** 2)
    ss_tot = np.sum((y1 - np.mean(y1)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    rmse = np.sqrt(np.mean((y1 - y_pred) ** 2))   
    print(f"R² = {r2:.6f}")
    print(f"RMSE = {rmse:.6f}")    
except Exception as e:
    print(f"Failed: {e}")
    A_opt, B_opt, C_opt = 1.0, 2.0, 1.0
    r2, rmse = 0, 0

fig = plt.figure(figsize=(16, 6))

ax1 = fig.add_subplot(1, 2, 1, projection='3d')

ax1.scatter(x12, x13, y1, color='steelblue', s=40, alpha=0.7, label='Raw data')

x1_grid = np.linspace(-1, 1, 100)
x2_grid = np.linspace(-1, 1, 100)
X1_grid, X2_grid = np.meshgrid(x1_grid, x2_grid)
X_grid = np.array([X1_grid.flatten(), X2_grid.flatten()])
Y_grid = fit_func_2d(X_grid, A_opt, B_opt, C_opt).reshape(X1_grid.shape)

surf = ax1.plot_surface(X1_grid, X2_grid, Y_grid, cmap='viridis', alpha=0.6, edgecolor='none')
cbar = fig.colorbar(surf, ax=ax1, shrink=0.6, aspect=15, pad=0.1)
cbar.set_label('Predicted Hare Hunt Ratio', fontsize=10)
cbar.ax.tick_params(labelsize=9)
ax1.set_xlabel('x1 ($\\delta_{hare}$-$\\delta_{stag_2}$)', fontsize=10)
ax1.set_ylabel('x2 ($\\delta_{hare}$-$\\delta_{stag_3}$)', fontsize=10)
ax1.set_zlabel('', fontsize=10)

ax2 = fig.add_subplot(1, 2, 2)

sort_idx = np.argsort(y1)
y_sorted = y1[sort_idx]
y_pred_sorted = y_pred[sort_idx]
ax2.scatter(y_sorted, y_pred_sorted, color='steelblue', s=50, alpha=0.7)
ax2.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Fit')
ax2.set_xlabel('Actual Hare Hunt Ratio', fontsize=11)
ax2.set_ylabel('Predicted Hare Hunt Ratio', fontsize=11)
ax2.set_title(f'(b) Predicted vs Actual (R²={r2:.4f})', fontsize=12, weight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
def sci_format(val, decimals=2):
    if abs(val) >= 1000 or abs(val) <= 0.001:
        return f'{val:.{decimals}e}'
    else:
        return f'{val:.{decimals+2}f}'

stats_text = (f'$R^2={r2:.4f}$\n'
                f'$A1={sci_format(A_opt, 3)}± {perr[0]:.2f}$\n'
                f'$B={sci_format(B_opt, 3)}± {perr[1]:.2f}$\n'
                f'$A2={sci_format(C_opt, 3)}± {perr[2]:.2f}$\n'
                f'RMSE={sci_format(rmse, 3)}\n')
ax2.text(0.05, 0.85, stats_text, transform=ax2.transAxes,
        fontsize=9, verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
plt.tight_layout()
plt.savefig("Fig6_Hare_Hunt_Fit.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "=" * 60)
print("【Fitting Outcome】")
print("=" * 60)
print(f"""
function:
  f(x1, x2) = 1 / (1 + A·e^(-B·x1) + C·e^(-D·x2))
parameter:
  A = {A_opt:.4f} ± {perr[0]:.4f}
  B = {B_opt:.4f} ± {perr[1]:.4f}
  C = {C_opt:.4f} ± {perr[2]:.4f}
performance:
  R²  = {r2:.4f}
  RMSE = {rmse:.4f}
  number = {len(y1)}
""")


X_data = np.array([x21, x23])
try:
    p0 = [10.0, 10.0, 10.0] 
    popt, pcov = curve_fit(
        fit_func_2d, 
        X_data, 
        y2, 
        p0=p0,
        bounds=([0.001, 0.001, 0.001], [np.inf, np.inf, np.inf]),
        maxfev=100000
    )
    A_opt, B_opt, C_opt = popt
    perr = np.sqrt(np.diag(pcov))    
    print(f"A = {A_opt:.6f} ± {perr[0]:.6f}")
    print(f"B = {B_opt:.6f} ± {perr[1]:.6f}")
    print(f"C = {C_opt:.6f} ± {perr[2]:.6f}")   

    y_pred = fit_func_2d(X_data, A_opt, B_opt, C_opt)
    ss_res = np.sum((y2 - y_pred) ** 2)
    ss_tot = np.sum((y2 - np.mean(y2)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    rmse = np.sqrt(np.mean((y2 - y_pred) ** 2))   
    print(f"R² = {r2:.6f}")
    print(f"RMSE = {rmse:.6f}")    
except Exception as e:
    print(f"Failed: {e}")
    A_opt, B_opt, C_opt = 1.0, 2.0, 1.0
    r2, rmse = 0, 0

fig = plt.figure(figsize=(16, 6))

ax1 = fig.add_subplot(1, 2, 1, projection='3d')

ax1.scatter(x21, x23, y2, color='steelblue', s=40, alpha=0.7, label='Raw data')

x1_grid = np.linspace(-1, 1, 100)
x2_grid = np.linspace(-1, 1, 100)
X1_grid, X2_grid = np.meshgrid(x1_grid, x2_grid)
X_grid = np.array([X1_grid.flatten(), X2_grid.flatten()])
Y_grid = fit_func_2d(X_grid, A_opt, B_opt, C_opt).reshape(X1_grid.shape)

surf = ax1.plot_surface(X1_grid, X2_grid, Y_grid, cmap='viridis', alpha=0.6, edgecolor='none')
cbar = fig.colorbar(surf, ax=ax1, shrink=0.6, aspect=15, pad=0.1)
cbar.set_label('Predicted Stag2 Hunt Ratio', fontsize=10)
cbar.ax.tick_params(labelsize=9)
ax1.set_xlabel('x1 ($\\delta_{stag_2}$-$\\delta_{hare}$)', fontsize=10)
ax1.set_ylabel('x2 ($\\delta_{stag_2}$-$\\delta_{stag_3}$)', fontsize=10)
ax1.set_zlabel('', fontsize=10)
ax1.set_title('(c) Two variables Fit Surface of Stag2 Hunt Ratio', fontsize=12, weight='bold')

ax2 = fig.add_subplot(1, 2, 2)

sort_idx = np.argsort(y2)
y_sorted = y2[sort_idx]
y_pred_sorted = y_pred[sort_idx]
ax2.scatter(y_sorted, y_pred_sorted, color='steelblue', s=50, alpha=0.7)
ax2.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Fit')
ax2.set_xlabel('Actual Stag2 Hunt Ratio', fontsize=11)
ax2.set_ylabel('Predicted Stag2 Hunt Ratio', fontsize=11)
ax2.set_title(f'(d) Predicted vs Actual (R²={r2:.4f})', fontsize=12, weight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
def sci_format(val, decimals=2):
    if abs(val) >= 1000 or abs(val) <= 0.001:
        return f'{val:.{decimals}e}'
    else:
        return f'{val:.{decimals+2}f}'

stats_text = (f'$R^2={r2:.4f}$\n'
                f'$A1={sci_format(A_opt, 3)}± {perr[0]:.2f}$\n'
                f'$B={sci_format(B_opt, 3)}± {perr[1]:.2f}$\n'
                f'$A2={sci_format(C_opt, 3)}± {perr[2]:.2f}$\n'
                f'RMSE={sci_format(rmse, 3)}\n')
ax2.text(0.05, 0.85, stats_text, transform=ax2.transAxes,
        fontsize=9, verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
plt.tight_layout()
plt.savefig("Fig6_Stag2_Hunt_Fit.png", dpi=300, bbox_inches='tight')
plt.show()


X_data = np.array([x31, x32])
try:
    p0 = [10.0, 10.0, 10.0] 
    popt, pcov = curve_fit(
        fit_func_2d, 
        X_data, 
        y3, 
        p0=p0,
        bounds=([0.001, 0.001, 0.001], [np.inf, np.inf, np.inf]),
        maxfev=100000
    )
    A_opt, B_opt, C_opt = popt
    perr = np.sqrt(np.diag(pcov))    
    print(f"A = {A_opt:.6f} ± {perr[0]:.6f}")
    print(f"B = {B_opt:.6f} ± {perr[1]:.6f}")
    print(f"C = {C_opt:.6f} ± {perr[2]:.6f}")   
    y_pred = fit_func_2d(X_data, A_opt, B_opt, C_opt)
    ss_res = np.sum((y3 - y_pred) ** 2)
    ss_tot = np.sum((y3 - np.mean(y3)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    rmse = np.sqrt(np.mean((y3 - y_pred) ** 2))   
    print(f"R² = {r2:.6f}")
    print(f"RMSE = {rmse:.6f}")    
except Exception as e:
    A_opt, B_opt, C_opt = 1.0, 2.0, 1.0
    r2, rmse = 0, 0

fig = plt.figure(figsize=(16, 6))

ax1 = fig.add_subplot(1, 2, 1, projection='3d')

ax1.scatter(x31, x32, y3, color='steelblue', s=40, alpha=0.7, label='Raw data')

x1_grid = np.linspace(-1, 1, 100)
x2_grid = np.linspace(-1, 1, 100)
X1_grid, X2_grid = np.meshgrid(x1_grid, x2_grid)
X_grid = np.array([X1_grid.flatten(), X2_grid.flatten()])
Y_grid = fit_func_2d(X_grid, A_opt, B_opt, C_opt).reshape(X1_grid.shape)

surf = ax1.plot_surface(X1_grid, X2_grid, Y_grid, cmap='viridis', alpha=0.6, edgecolor='none')
cbar = fig.colorbar(surf, ax=ax1, shrink=0.6, aspect=15, pad=0.1)
cbar.set_label('Predicted Stag3 Hunt Ratio', fontsize=10)
cbar.ax.tick_params(labelsize=9)
ax1.set_xlabel('x1 ($\\delta_{stag_3}$-$\\delta_{stag_hare2}$)', fontsize=10)
ax1.set_ylabel('x2 ($\\delta_{stag_3}$-$\\delta_{stag_2}$)', fontsize=10)
ax1.set_zlabel('', fontsize=10)
ax1.set_title('(e) Two variables Fit Surface of Stag3 Hunt Ratio', fontsize=12, weight='bold')

ax2 = fig.add_subplot(1, 2, 2)

sort_idx = np.argsort(y3)
y_sorted = y3[sort_idx]
y_pred_sorted = y_pred[sort_idx]
ax2.scatter(y_sorted, y_pred_sorted, color='steelblue', s=50, alpha=0.7)
ax2.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Fit')
ax2.set_xlabel('Actual Stag3 Hunt Ratio', fontsize=11)
ax2.set_ylabel('Predicted Stag3 Hunt Ratio', fontsize=11)
ax2.set_title(f'(f) Predicted vs Actual (R²={r2:.4f})', fontsize=12, weight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
def sci_format(val, decimals=2):
    if abs(val) >= 1000 or abs(val) <= 0.001:
        return f'{val:.{decimals}e}'
    else:
        return f'{val:.{decimals+2}f}'

stats_text = (f'$R^2={r2:.4f}$\n'
                f'$A1={sci_format(A_opt, 3)}± {perr[0]:.2f}$\n'
                f'$B={sci_format(B_opt, 3)}± {perr[1]:.2f}$\n'
                f'$A2={sci_format(C_opt, 3)}± {perr[2]:.2f}$\n'
                f'RMSE={sci_format(rmse, 3)}\n')
ax2.text(0.05, 0.85, stats_text, transform=ax2.transAxes,
        fontsize=9, verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
plt.tight_layout()
plt.savefig("Fig6_Stag3_Hunt_Fit.png", dpi=300, bbox_inches='tight')
plt.show()

 