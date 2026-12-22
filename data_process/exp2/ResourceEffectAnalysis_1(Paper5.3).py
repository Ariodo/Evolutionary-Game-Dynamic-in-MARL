import os
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import f_oneway
import matplotlib.pyplot as plt
import seaborn as sns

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

def calculate_effect_sizes(df):

    print("=" * 80)
    print("=" * 80)
    
    resource_levels = sorted(df['FullResource'].unique())
    
    # ===== 1. Eta-squared (η²) =====
    print("\n【1. Eta-squared (η²) 】")
    print("-" * 60)
    
    groups = [df[df['FullResource'] == res]['CooperateRatio'].dropna().values 
              for res in resource_levels]
    
    # ANOVA
    f_stat, p_value = f_oneway(*groups)
    
    # η² = SS_between / SS_total
    all_data = np.concatenate(groups)
    grand_mean = np.mean(all_data)
    
    ss_between = 0
    for i, res in enumerate(resource_levels):
        n_i = len(groups[i])
        mean_i = np.mean(groups[i])
        ss_between += n_i * (mean_i - grand_mean)**2

    ss_within = 0
    for i, res in enumerate(resource_levels):
        ss_within += np.sum((groups[i] - np.mean(groups[i]))**2)
    
    ss_total = ss_between + ss_within
    eta_squared = ss_between / ss_total if ss_total != 0 else 0
    
    # η² (Omega-squared)
    df_between = len(resource_levels) - 1
    df_within = len(all_data) - len(resource_levels)
    ms_between = ss_between / df_between if df_between > 0 else 0
    ms_within = ss_within / df_within if df_within > 0 else 0
    omega_squared = (ss_between - df_between * ms_within) / (ss_total + ms_within) if ss_total > 0 else 0
    
    print(f"η² (Eta-squared): {eta_squared:.6f}")
    print(f"ω² (Omega-squared): {omega_squared:.6f}")
    print(f"F-statistic: {f_stat:.4f}")
    print(f"p-value: {p_value:.6f}")
    
    if eta_squared < 0.01:
        print("✓ η² < 0.01: extremely small effect")
    elif eta_squared < 0.06:
        print("✓ η² < 0.06: small effect)")
    elif eta_squared < 0.14:
        print("⚠ η² < 0.14: medium effect")
    else:
        print("⚠ η² ≥ 0.14: large effect")
    
    # ===== 2. 按SocialPreference分层的η² =====
    print("\n【2. SocialPreference η²】")
    print("-" * 60)
    
    social_prefs = sorted(df['SocialPreference'].unique())
    sp_eta_results = []
    
    for sp in social_prefs:
        sp_data = df[df['SocialPreference'] == sp]
        sp_groups = [sp_data[sp_data['FullResource'] == res]['CooperateRatio'].dropna().values 
                    for res in resource_levels]
        sp_groups = [g for g in sp_groups if len(g) > 1]
        
        if len(sp_groups) >= 2:
            all_sp_data = np.concatenate(sp_groups)
            grand_mean_sp = np.mean(all_sp_data)
            
            ss_between_sp = 0
            ss_within_sp = 0
            for g in sp_groups:
                ss_between_sp += len(g) * (np.mean(g) - grand_mean_sp)**2
                ss_within_sp += np.sum((g - np.mean(g))**2)
            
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
    print(f"\nη mean²: {sp_eta_df['η²'].mean():.6f}")
    print(f"η² std: {sp_eta_df['η²'].std():.6f}")
    
    # ===== 3. =====
    print("\n【3. (Correlation Ratio, η)】")
    print("-" * 60)
    
    # η = sqrt(η²) 
    eta = np.sqrt(eta_squared)
    print(f" η = {eta:.6f}")
    print(f" r (Pearson) : η = {eta:.4f}")
    
    if eta < 0.1:
        print("✓ η < 0.1: barely no correlation")
    elif eta < 0.3:
        print("✓ η < 0.3: weak correlation")
    elif eta < 0.5:
        print("⚠ η < 0.5: medium correlation")
    else:
        print("⚠ η ≥ 0.5: strong correlation")
    
    print("\n【4. ")
    print("-" * 60)
    
    def custom_sigmoid_func(x, A, B):
        if B == 0:
            return x
        exp_neg_Bx = np.exp(-B * x)
        denominator2 = 1 + A * exp_neg_Bx
        return 1/denominator2
        
    from scipy.optimize import curve_fit
    
    fit_results = {}
    for res in resource_levels:
        subset = df[df['FullResource'] == res]
        summary = subset.groupby('SocialPreference')['CooperateRatio'].mean().reset_index()
        x_data = summary['SocialPreference'].values
        y_data = summary['CooperateRatio'].values
        
        try:
            p0 = [1.0, 3.0]
            popt, _ = curve_fit(custom_sigmoid_func, x_data, y_data, 
                               p0=p0, bounds=([0.001, 0.001], [np.inf, np.inf]), 
                               maxfev=10000)
            fit_results[res] = popt
        except:
            fit_results[res] = None
    
    x_fixed = np.linspace(0, 1, 50)
    predictions = []
    
    for res in resource_levels:
        if fit_results[res] is not None:
            A, B = fit_results[res]
            y_pred = custom_sigmoid_func(x_fixed, A, B)
            predictions.append(y_pred)
    
    if len(predictions) >= 2:
        predictions = np.array(predictions)
        
        mean_across_res = np.mean(predictions, axis=0)
        std_across_res = np.std(predictions, axis=0)
        
        #  (CV = std/mean)
        cv_across_res = std_across_res / mean_across_res
        cv_across_res = cv_across_res[~np.isinf(cv_across_res)]
        cv_across_res = cv_across_res[~np.isnan(cv_across_res)]
        
        print(f" (CV):")
        print(f"  avg_CV: {np.mean(cv_across_res):.6f}")
        print(f"  max_CV: {np.max(cv_across_res):.6f}")
        print(f"  min_CV: {np.min(cv_across_res):.6f}")
        

        mad_relative = np.mean(np.abs(std_across_res) / mean_across_res)
        print(f"  avg_bias: {mad_relative:.6f}")
        
        if np.mean(cv_across_res) < 0.02:
            print("✓ CV < 0.02: curves almost the same")
        elif np.mean(cv_across_res) < 0.05:
            print("✓ CV < 0.05: highly consistent curves")
        elif np.mean(cv_across_res) < 0.10:
            print("⚠ CV < 0.10: exist some difference between curves")
        else:
            print("⚠ CV ≥ 0.10: exist large difference between curves")
    
    # ===== 5. Relative Between-group Variance =====
    print("=" * 60)
    
    print(f"""
    ┌─────────────────────────────────────────────────────────────┐
    │  metrics                value        meaning                │
    ├─────────────────────────────────────────────────────────────┤
    │  η² (Eta-squared)         {eta_squared:.6f}            │
    │  ω² (Omega-squared)       {omega_squared:.6f}      │
    │  η (Correlation Ratio)    {eta:.6f}                │
    │  η² (layer)            {sp_eta_df['η²'].mean():.6f}   │
    │  CV             {np.mean(cv_across_res):.6f}       │
    └─────────────────────────────────────────────────────────────┘
    """)
    
    # ===== 6. =====
    print("\n【Conclusion】")
    print("-" * 60)
    

    evidence_score = 0
    
    # η² < 0.06
    if eta_squared < 0.06:
        evidence_score += 1
        print("✓ η² < 0.06: resource hardly explains things")
    else:
        print(f"⚠ η² = {eta_squared:.4f} ≥ 0.06: resource explains something")
    
    # η² < 0.06 
    avg_eta_sp = sp_eta_df['η²'].mean()
    if avg_eta_sp < 0.06:
        evidence_score += 1
        print(f"✓ Layerη² = {avg_eta_sp:.4f} < 0.06")
    else:
        print(f"⚠ Layerη² = {avg_eta_sp:.4f} ≥ 0.06")
    
    # CV < 0.05
    if np.mean(cv_across_res) < 0.05:
        evidence_score += 1
        print(f"✓ CV = {np.mean(cv_across_res):.4f} < 0.05: Consistent across resources")
    else:
        print(f"⚠ CV = {np.mean(cv_across_res):.4f} ≥ 0.05")
    
    # η < 0.3 
    if eta < 0.3:
        evidence_score += 1
        print(f"✓ η = {eta:.4f} < 0.3: weak correlation")
    else:
        print(f"⚠ η = {eta:.4f} ≥ 0.3")
    
    print(f"\nScore: {evidence_score}/4")
    
    if evidence_score >= 3:
        print("\n✅ No relationship between the function and resources")
        print("   Data should be merged")
    elif evidence_score >= 2:
        print("\n✅ Small relationship between the function and resources")
        print("  Data can be merged ")
    else:
        print("\n⚠ Some relationship between the function and resources")
        print("   Data should not be merged ")
    
    return {
        'eta_squared': eta_squared,
        'omega_squared': omega_squared,
        'eta': eta,
        'avg_eta_sp': avg_eta_sp,
        'avg_cv_predictions': np.mean(cv_across_res),
        'f_stat': f_stat,
        'p_value': p_value,
        'evidence_score': evidence_score
    }

if __name__ == "__main__":
    df = load_data()
    results = calculate_effect_sizes(df)