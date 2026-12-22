import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.spatial import Delaunay
import ternary

# --- 1. Load data ---
x1 = np.load(r"CaseStudy/data/24R_agent3/C_hare.npy")
x2 = np.load(r"CaseStudy/data/24R_agent3/C_stag2.npy")
x3 = np.load(r"CaseStudy/data/24R_agent3/C_stag3.npy")
y = np.load(r"CaseStudy/data/24R_agent3/Dist.npy")


mask_hare = (x2 == 0) & (x3 == 0)
b_hare = np.mean(y[mask_hare])

mask_stag2 = (x1 == 0) & (x3 == 0)
b_stag2 = np.mean(y[mask_stag2])

mask_stag3 = (x1 == 0) & (x2 == 0)
b_stag3 = np.mean(y[mask_stag3])


print("All_Hare, All_Stag2, All_Stag3")
print(b_hare,b_stag2,b_stag3)

def fit_func(X, w1, w2, w3):
    x1, x2, x3 = X
    return w1 * x1 + w2 * x2 + w3 * x3


X_data = np.array([x1, x2, x3])

popt, pcov = curve_fit(fit_func, X_data, y, p0=[0.5, 0.5, 0.5])
w1_opt, w2_opt, w3_opt = popt
perr = np.sqrt(np.diag(pcov))


print(f"  w1 (hare) = {w1_opt:.4f} ± {perr[0]:.4f}")
print(f"  w2 (stag2) = {w2_opt:.4f} ± {perr[1]:.4f}")
print(f"  w3 (stag3) = {w3_opt:.4f} ± {perr[2]:.4f}")

y_pred = fit_func(X_data, *popt)
ss_res = np.sum((y - y_pred)**2)
ss_tot = np.sum((y - np.mean(y))**2)
r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
print(f"  R² = {r2:.4f}")


vmin_val = min(np.min(y), np.min(y_pred)) - 0.2
vmax_val = max(np.max(y), np.max(y_pred)) + 0.2
print(f"Hue: {vmin_val:.2f} ~ {vmax_val:.2f}")


fig, tax = ternary.figure(scale=1)


ax = tax.get_axes()


points = [(x1[i], x2[i], x3[i]) for i in range(len(x1))]


def ternary_to_cart(x1, x2, x3):
    denom = x1 + x2 + x3
    if denom == 0:
        return 0, 0
    x = 0.5 * (2 * x2 + x3) / denom
    y = 0.5 * np.sqrt(3) * x3 / denom
    return x, y

xy_points = np.array([ternary_to_cart(p[0], p[1], p[2]) for p in points])


scatter = ax.scatter(xy_points[:, 0], xy_points[:, 1], 
                     c=y, cmap='viridis', s=60,
                     edgecolor='black', linewidth=0.5,
                     vmin=vmin_val, vmax=vmax_val)


def heatmap_func(point):
    return w1_opt * point[0] + w2_opt * point[1] + w3_opt * point[2]

scale_grid = 20
grid_x1, grid_x2, grid_vals = [], [], []
for i in range(scale_grid + 1):
    for j in range(scale_grid + 1 - i):
        k = scale_grid - i - j
        gx1 = i / scale_grid
        gx2 = j / scale_grid
        gx3 = k / scale_grid
        grid_x1.append(gx1)
        grid_x2.append(gx2)
        grid_vals.append(heatmap_func([gx1, gx2, gx3]))

xy_grid = np.array([ternary_to_cart(grid_x1[i], grid_x2[i], 1 - grid_x1[i] - grid_x2[i]) 
                    for i in range(len(grid_x1))])


from scipy.spatial import Delaunay
tri = Delaunay(xy_grid)
tripcolor = ax.tripcolor(xy_grid[:, 0], xy_grid[:, 1], tri.simplices, grid_vals,
                         cmap='viridis', alpha=0.4,
                         vmin=vmin_val, vmax=vmax_val)


vertices_cart = {
    'hare': ternary_to_cart(1, 0, 0),
    'stag2': ternary_to_cart(0, 1, 0),
    'stag3': ternary_to_cart(0, 0, 1),
}

ax.scatter([vertices_cart['hare'][0]], [vertices_cart['hare'][1]], 
           color='red', s=120, marker='s', label=f'w1={w1_opt:.2f} ± {perr[0]:.2f}')
ax.scatter([vertices_cart['stag2'][0]], [vertices_cart['stag2'][1]], 
           color='blue', s=120, marker='s', label=f'w2={w2_opt:.2f} ± {perr[1]:.2f}')
ax.scatter([vertices_cart['stag3'][0]], [vertices_cart['stag3'][1]], 
           color='green', s=120, marker='s', label=f'w3={w3_opt:.2f} ± {perr[2]:.2f}')


triangle = np.array([[0, 0], [0.5, np.sqrt(3)/2], [1, 0], [0, 0]])
ax.plot(triangle[:, 0], triangle[:, 1], 'k-', linewidth=1.0)


from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

norm = Normalize(vmin=vmin_val, vmax=vmax_val)
sm = ScalarMappable(cmap='viridis', norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
cbar.set_label('Distance', fontsize=10)


ax.set_aspect('equal')
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlim(-0.05, 1.05)
ax.set_ylim(-0.05, 0.95)

stats_text = (f'$AllHareDistance={b_hare:.4f}$\n'
                f'$AllStag2Distance={b_stag2:.4f}$\n'
                f'$AllStag3Distance={b_stag3:.4f}$\n'
                )
ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
        fontsize=9, verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.7, edgecolor='none'))


ax.text(-0.08, -0.05, 'Hare', fontsize=10, ha='center')
ax.text(0.5, 0.92, 'Stag_2', fontsize=10, ha='center')
ax.text(1.08, -0.05, 'Stag_3', fontsize=10, ha='center')

ax.set_title(f'Inter-agent Distance Fit in Fixed Resources(R²={r2:.3f})', fontsize=12)


ax.legend(loc='upper right', fontsize=9)

plt.tight_layout()
plt.show()