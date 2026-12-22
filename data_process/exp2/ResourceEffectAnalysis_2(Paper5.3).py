import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import curve_fit
from scipy.stats import f_oneway, pearsonr
from scipy.interpolate import interp1d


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
                    distance = loaded_dict['Distance'][trial_key][l]

                    rows.append({
                        'FullResource': v1,
                        'SocialPreference': 2 * k2 - 1,
                        'Distance': distance,
                        'Agent1Score': loaded_dict['Agent1Score'][trial_key][l],
                        'Agent2Score': loaded_dict['Agent2Score'][trial_key][l],
                    })
    return pd.DataFrame(rows)


def custom_sigmoid_with_fixed_endpoints(x, A, B, d_defect, d_coop):
    B = max(B, 0.001)
    A = max(A, 0.001)
    exp_neg_Bx = np.exp(-B * x)
    denominator2 = 1 + A * exp_neg_Bx
    S_x = 1 / denominator2

    distance = d_defect - (d_defect - d_coop) * S_x
    return distance


def calculate_effect_size_for_distance(df):
    """
    Calculate effect size (η², Eta‑squared) for distance statistics
    Quantify the explanatory power of "resource level" over "distance"
    """
    print("=" * 80)
    print("Effect‑size analysis: influence of resource level on inter‑agent distance")
    print("=" * 80)

    resource_levels = sorted(df['FullResource'].unique())

    # --- 3.1 Inspect basic information ---
    print(f"\nResource levels: {resource_levels}")
    print(f"Number of unique social‑preference values: {len(df['SocialPreference'].unique())}")

    # --- 3.2 Group by resource level ---
    groups = []
    group_labels = []

    for res in resource_levels:
        data = df[df['FullResource'] == res]['Distance'].dropna().values
        if len(data) > 0:
            groups.append(data)
            group_labels.append(res)

    print(f"\nSample size per resource level:")
    for res, g in zip(group_labels, groups):
        print(f"  Resource {res}: n={len(g)}")

    # --- 3.3 Compute basic group statistics ---
    print("\n【1. Basic statistics per resource level】")
    print("-" * 60)

    stats_list = []
    for res, g in zip(group_labels, groups):
        stats_list.append({
            'Resource': res,
            'N': len(g),
            'Mean': np.mean(g),
            'Std': np.std(g),
            'SEM': np.std(g) / np.sqrt(len(g)),
            'Min': np.min(g),
            'Max': np.max(g)
        })

    stats_df = pd.DataFrame(stats_list)
    print(stats_df.to_string(index=False))

    # --- 3.4 Compute η² (Eta‑squared) ---
    print("\n【2. η² (Eta‑squared) — proportion of between‑group variance】")
    print("-" * 60)

    all_data = np.concatenate(groups)
    grand_mean = np.mean(all_data)
    total_n = len(all_data)

    # Between‑group sum‑of‑squares (SS_between)
    ss_between = 0
    for res, g in zip(group_labels, groups):
        mean_g = np.mean(g)
        ss_between += len(g) * (mean_g - grand_mean) ** 2

    # Within‑group sum‑of‑squares (SS_within)
    ss_within = 0
    for g in groups:
        ss_within += np.sum((g - np.mean(g)) ** 2)

    ss_total = ss_between + ss_within
    eta_squared = ss_between / ss_total if ss_total != 0 else 0

    # Adjusted η² (Omega‑squared)
    df_between = len(groups) - 1
    df_within = total_n - len(groups)
    ms_between = ss_between / df_between if df_between > 0 else 0
    ms_within = ss_within / df_within if df_within > 0 else 0
    omega_squared = (ss_between - df_between * ms_within) / (ss_total + ms_within) if ss_total > 0 else 0

    # Correlation ratio η
    eta = np.sqrt(eta_squared)

    print(f"η² (Eta‑squared): {eta_squared:.6f}")
    print(f"ω² (Omega‑squared): {omega_squared:.6f}")
    print(f"η (Correlation Ratio): {eta:.6f}")
    print(f"Between‑group sum of squares (SS_between): {ss_between:.4f}")
    print(f"Within‑group sum of squares (SS_within): {ss_within:.4f}")
    print(f"Total sum of squares (SS_total): {ss_total:.4f}")

    print(f"\nInterpretation:")
    print(f"  Resource level explains {eta_squared*100:.2f}% of the variance in distance")
    if eta_squared < 0.01:
        print("  ✓ η² < 0.01: Resource level explains almost no variance (negligible effect)")
    elif eta_squared < 0.06:
        print("  ✓ η² < 0.06: Resource level explains a small fraction of variance (small effect)")
    elif eta_squared < 0.14:
        print("  ⚠ η² < 0.14: Resource level explains moderate variance (medium effect)")
    else:
        print("  ⚠ η² ≥ 0.14: Resource level explains substantial variance (large effect)")

    # --- 3.5 Stratified η² conditioned on SocialPreference ---
    print("\n【3. Stratified η² conditioned on SocialPreference】")
    print("-" * 60)

    social_prefs = sorted(df['SocialPreference'].unique())
    sp_eta_results = []

    for sp in social_prefs:
        sp_data = df[df['SocialPreference'] == sp]
        sp_groups = []
        sp_labels = []

        for res in resource_levels:
            data = sp_data[sp_data['FullResource'] == res]['Distance'].dropna().values
            if len(data) > 1:
                sp_groups.append(data)
                sp_labels.append(res)

        if len(sp_groups) >= 2:
            all_sp_data = np.concatenate(sp_groups)
            grand_mean_sp = np.mean(all_sp_data)

            ss_between_sp = 0
            ss_within_sp = 0
            for g in sp_groups:
                ss_between_sp += len(g) * (np.mean(g) - grand_mean_sp) ** 2
                ss_within_sp += np.sum((g - np.mean(g)) ** 2)

            ss_total_sp = ss_between_sp + ss_within_sp
            eta_sp = ss_between_sp / ss_total_sp if ss_total_sp != 0 else 0

            sp_eta_results.append({
                'SocialPreference': sp,
                'η²': eta_sp,
                'n_groups': len(sp_groups),
                'n_total': len(all_sp_data)
            })

    sp_eta_df = pd.DataFrame(sp_eta_results)
    print(sp_eta_df.to_string(index=False))
    print(f"\nMean stratified η²: {sp_eta_df['η²'].mean():.6f}")
    print(f"Standard deviation of stratified η²: {sp_eta_df['η²'].std():.6f}")

    # --- 3.6 Variance analysis for fitted‑curve predictions ---
    print("\n【4. Between‑resource variance of fitted‑curve predictions】")
    print("-" * 60)

    fit_results = {}
    for res in resource_levels:
        subset = df[df['FullResource'] == res]
        summary = subset.groupby('SocialPreference')['Distance'].mean().reset_index()
        x_sub = summary['SocialPreference'].values
        y_sub = summary['Distance'].values

        # Determine endpoints
        mask_0 = np.isclose(x_sub, 0.0)
        mask_1 = np.isclose(x_sub, 1.0)
        d_defect = float(np.mean(y_sub[mask_0])) if np.any(mask_0) else float(y_sub[np.argmin(x_sub)])
        d_coop = float(np.mean(y_sub[mask_1])) if np.any(mask_1) else float(y_sub[np.argmax(x_sub)])

        try:
            p0 = [1.0, 3.0]
            popt, _ = curve_fit(
                lambda x, A, B: custom_sigmoid_with_fixed_endpoints(x, A, B, d_defect, d_coop),
                x_sub, y_sub, p0=p0, bounds=([0.001, 0.001], [200, 60.0]), maxfev=50000
            )
            fit_results[res] = {
                'A': popt[0],
                'B': popt[1],
                'd_defect': d_defect,
                'd_coop': d_coop
            }
        except Exception:
            fit_results[res] = None

    # Compute prediction variance over fixed x points
    x_fixed = np.linspace(0, 1, 50)
    predictions = []

    for res in resource_levels:
        if fit_results[res] is not None:
            A, B = fit_results[res]['A'], fit_results[res]['B']
            d_defect = fit_results[res]['d_defect']
            d_coop = fit_results[res]['d_coop']
            y_pred = custom_sigmoid_with_fixed_endpoints(x_fixed, A, B, d_defect, d_coop)
            predictions.append(y_pred)

    cv_across_res = None
    if len(predictions) >= 2:
        predictions = np.array(predictions)
        mean_across_res = np.mean(predictions, axis=0)
        std_across_res = np.std(predictions, axis=0)

        # Coefficient of variation CV = std / mean
        cv_across_res = std_across_res / mean_across_res
        cv_across_res = cv_across_res[~np.isinf(cv_across_res)]
        cv_across_res = cv_across_res[~np.isnan(cv_across_res)]

        print(f"Prediction variance across resource levels:")
        print(f"  Mean CV: {np.mean(cv_across_res):.6f}")
        print(f"  Max CV: {np.max(cv_across_res):.6f}")
        print(f"  Min CV: {np.min(cv_across_res):.6f}")

        if np.mean(cv_across_res) < 0.05:
            print("  ✓ CV < 0.05: Fitted curves under different resource levels are highly consistent")
        elif np.mean(cv_across_res) < 0.10:
            print("  ⚠ CV < 0.10: Fitted curves show moderate differences across resource levels")
        else:
            print("  ⚠ CV ≥ 0.10: Fitted curves show substantial differences across resource levels")

    # --- 3.7 ANOVA test ---
    print("\n【5. One‑way ANOVA】")
    print("-" * 60)

    f_stat = None
    p_value = None
    try:
        f_stat, p_value = f_oneway(*groups)
        print(f"F‑statistic: {f_stat:.4f}")
        print(f"p‑value: {p_value:.6f}")

        if p_value < 0.05:
            print("  ⚠ p < 0.05: Significant differences exist across resource levels")
        else:
            print("  ✓ p ≥ 0.05: No significant difference across resource levels")
    except Exception:
        print("ANOVA computation failed")

    # --- 3.8 Summary conclusion ---
    print("\n" + "=" * 80)
    print("【Summary Conclusion】")
    print("=" * 80)

    evidence_score = 0

    # Criterion 1: η² < 0.06
    if eta_squared < 0.06:
        evidence_score += 1
        print(f"✓ η² = {eta_squared:.4f} < 0.06: Resource level explains only a small fraction of variance")
    else:
        print(f"⚠ η² = {eta_squared:.4f} ≥ 0.06: Resource level explains moderate‑to‑large variance")

    # Criterion 2: mean stratified η² < 0.06
    avg_eta_sp = sp_eta_df['η²'].mean()
    if avg_eta_sp < 0.06:
        evidence_score += 1
        print(f"✓ Mean stratified η² = {avg_eta_sp:.4f} < 0.06: Resource effect remains small under each SocialPreference")
    else:
        print(f"⚠ Mean stratified η² = {avg_eta_sp:.4f} ≥ 0.06")

    # Criterion3: mean CV of fitted curves <0.05
    if cv_across_res is not None and np.mean(cv_across_res) < 0.05:
        evidence_score += 1
        print(f"✓ Mean fitted‑curve CV = {np.mean(cv_across_res):.4f} < 0.05: Curves are highly consistent across resources")
    else:
        print(f"⚠ Mean fitted‑curve CV = {np.mean(cv_across_res):.4f} ≥ 0.05")

    # Criterion4: correlation ratio η <0.3
    if eta < 0.3:
        evidence_score += 1
        print(f"✓ Correlation ratio η = {eta:.4f} < 0.3: Weak association between resource level and distance")
    else:
        print(f"⚠ Correlation ratio η = {eta:.4f} ≥ 0.3")

    print(f"\nAggregated evidence score: {evidence_score}/4")

    if evidence_score >= 3:
        print("\n✅ Conclusion: Strong evidence that distance fitting patterns are independent of total resource")
        print("    The influence of resource level on distance is negligible; pooling data is recommended.")
    elif evidence_score >= 2:
        print("\n✅ Conclusion: Moderate evidence that distance fitting patterns are independent of total resource")
        print("    Resource effects are small; pooling is acceptable but should be noted.")
    else:
        print("\n⚠ Conclusion: Insufficient evidence; resource level may affect inter‑agent distance")
        print("    Keep resource level as a controlled variable in further analysis.")

    return {
        'eta_squared': eta_squared,
        'omega_squared': omega_squared,
        'eta': eta,
        'avg_eta_sp': avg_eta_sp,
        'f_stat': f_stat,
        'p_value': p_value,
        'evidence_score': evidence_score
    }


# --- 4. Visual comparison ---
def plot_distance_comparison(df):
    """Plot distance‑distribution comparison across resource levels"""
    resource_levels = sorted(df['FullResource'].unique())

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 4.1 Boxplot
    ax1 = axes[0]
    data_to_plot = [df[df['FullResource'] == res]['Distance'].dropna().values
                    for res in resource_levels]
    bp = ax1.boxplot(data_to_plot, labels=[f'R{res}' for res in resource_levels],
                     patch_artist=True, showmeans=True)
    colors = sns.color_palette("husl", len(resource_levels))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax1.set_xlabel('Resource Level')
    ax1.set_ylabel('Distance')
    ax1.set_title('Distance Distribution by Resource Level')
    ax1.grid(True, linestyle=':', alpha=0.5)

    # 4.2 Scatter plot: Distance vs Social Preference
    ax2 = axes[1]
    for idx, res in enumerate(resource_levels):
        subset = df[df['FullResource'] == res]
        ax2.scatter(subset['SocialPreference'], subset['Distance'],
                    alpha=0.3, s=5, color=colors[idx], label=f'R{res}')
    ax2.set_xlabel('Social Preference')
    ax2.set_ylabel('Distance')
    ax2.set_title('Distance vs Social Preference')
    ax2.legend(loc='best', ncol=2, fontsize=8)
    ax2.grid(True, linestyle=':', alpha=0.5)

    # 4.3 Mean value with 95% confidence interval
    ax3 = axes[2]
    means = []
    ci_lower = []
    ci_upper = []
    for res in resource_levels:
        data = df[df['FullResource'] == res]['Distance'].dropna()
        means.append(data.mean())
        sem = data.sem()
        ci_lower.append(data.mean() - 1.96 * sem)
        ci_upper.append(data.mean() + 1.96 * sem)

    x_pos = np.arange(len(resource_levels))
    ax3.errorbar(x_pos, means, yerr=[np.array(means) - np.array(ci_lower),
                                      np.array(ci_upper) - np.array(means)],
                 fmt='o', capsize=5, capthick=2, elinewidth=2,
                 color='black', ecolor='gray', markersize=10)
    ax3.axhline(y=np.mean(means), color='red', linestyle='--', alpha=0.5, label='Overall Mean')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f'R{res}' for res in resource_levels])
    ax3.set_xlabel('Resource Level')
    ax3.set_ylabel('Distance (Mean ± 95% CI)')
    ax3.set_title('Mean with 95% Confidence Interval')
    ax3.legend()
    ax3.grid(True, linestyle=':', alpha=0.5)

    plt.tight_layout()
    plt.savefig("Distance_Resource_Comparison.png", dpi=300, bbox_inches='tight')
    plt.savefig("Distance_Resource_Comparison.pdf", bbox_inches='tight')
    plt.show()


# --- 5. Main entry ---
if __name__ == "__main__":
    print("Loading data ...")
    df = load_data()
    print(f"Data loaded, total records: {len(df)}")
    print(f"Resource levels: {sorted(df['FullResource'].unique())}")

    results = calculate_effect_size_for_distance(df)

    plot_distance_comparison(df)

    print("\nAnalysis finished!")
