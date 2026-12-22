# Supplementary Archive README
This archive contains Python source code, pre‑generated experimental data, and plotting scripts for reproducing all figures, tables, and statistical results presented in the paper and supplementary material.

Note: Unity simulation project/build files are NOT included in this blind‑review archive. The Unity‑based simulation environment will be released upon paper acceptance. All raw output data from Unity experiments are already provided, so readers can reproduce figures without executing the Unity simulator.

## Estimated utility induces stag‑hunt choices

### Unity Experiments (Experiment 1 & 2)
Pre‑computed experimental data are provided:
- Main data: `data_process/data`
- Score‑difference heatmap data: `data_process/data/heatmap`
- Additional metrics (score, food reward, distance, food consumption): `data_process/s3_ext`

Data pre‑processing: (Already have so you don't need to run)
Run `data_process/exp2/Statistic4JsonGeneration.py` to generate processed JSON outputs under `data_process/json`.

Ablation study for Resource‑16 Unity setting: (Already have so you don't need to run)
Related scripts and frozen datasets are available at
`data_process/freeze_data`, `data_process/json_freeze`, and `data_process/exp2/Statistic4JsonGenerationFixed.py`.

Generate figures for Unity experiments:
Run plotting scripts located in `data_process/exp1/` and `data_process/exp2/`.

### PettingZoo Experiment (Experiment 3)
Pre‑computed experiment data are stored under `CaseStudy/data`.

Reproduce figures:
1. Main ternary‑map figures: run `CaseStudy/HuntRatio3dFit(Fig.3a,b).py`
2. Inter‑agent distance ternary phase map (Figure S2): run `CaseStudy/Inter‑agentDistance3PhaseFit(Fig.S2).py`

To generate ablation‑study figures:
Modify the data path inside `CaseStudy/HuntRatio3dFit(Fig.3a,b).py` to point to ablation datasets:
- `CaseStudy/data/RandomF_agent1` (2 fixed agents)
- `CaseStudy/data/RandomF_agent2` (1 fixed agent)

Retrain and re‑test the PettingZoo model:
Execute `CaseStudy/train.py` for training and `CaseStudy/test.py` for evaluation.

## Environment Requirements
Python 3.10 or higher.
Required packages are listed in `requirements.txt`.
Install dependencies via:
> pip install -r requirements.txt

Note: ml‑agents packages are only required if you want to retrain Unity‑based Experiment 1 & 2.
Reproducing figures from provided pre‑computed data does NOT require ml‑agents.
