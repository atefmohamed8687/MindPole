# MindPole · The Curious CartPole

**Computational Cognitive Science | Fall 2026**

Do curiosity and selective memory help a neural agent learn balance? We trained four controllers on Gymnasium CartPole-v1 and evaluated each on the same held-out resets. The repository includes the trained models, raw experiment logs and a Streamlit lab.

[دليل الفريق بالعربي](docs/TEAM_AR.md) · [Report](docs/MindPole_Report.pdf) · [Executed notebook](docs/MindPole.ipynb) · [Watch the demo](results/demo.mp4) · [Results](results/ablation.csv)

## Eight workstreams

| Member | Branch | Entry point | Owns |
|---|---|---|---|
| 01 | task/01-environment | [Environment](task01_environment/) | Resets, actions, random control, rendering |
| 02 | task/02-dqn | [DQN](task02_dqn/) | Network, action selection, Bellman update, load |
| 03 | task/03-memory | [Memory](task03_memory/) | Circular replay, priorities, weights |
| 04 | task/04-curiosity | [Curiosity](task04_curiosity/) | Dynamics prediction, error, bonus |
| 05 | task/05-cognition | [Cognition](task05_cognition/) | Gradient sensitivities and uncertainty |
| 06 | task/06-training | [Training](task06_training/) | Target sync, splits, four agents, experiments |
| 07 | task/07-dashboard | [Dashboard](task07_dashboard/) | Simulation, viewers and interactive runs |
| 08 | task/08-integration | [Integration](task08_integration/) | Integration, notebook, report and demo |

![Each dot shows one training seed](results/comparison.png)

| Controller | Curiosity | Prioritized replay | Mean return | 500-step finishes |
|---|---|---|---:|---:|
| A · Baseline | No | No | 254.3 | 1/90 |
| B · Curious | Yes | No | 382.6 | 38/90 |
| C · Prioritized | No | Yes | 353.0 | 31/90 |
| D · MindPole | Yes | Yes | 318.0 | 26/90 |

Curiosity alone led this experiment. Combined performance varied from 219.2 to 463.7 by training seed. Each row covers three trained policies and thirty paired test resets per policy. See the report for variability and the separate architecture sweep.

## Launch the lab

Use Python 3.12 and Git. On Windows run the following in PowerShell.

```powershell
git clone https://github.com/atefmohamed8687/MindPole.git
cd MindPole
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run task07_dashboard/dashboard.py
```

On macOS or Linux, clone and enter the same directory, then run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run task07_dashboard/dashboard.py
```

Open the local URL shown in the terminal. Choose D and seed 23, press Start, then Pause to inspect close decisions. Reset and select A for the same starting state. In Experiments, compare the full sample. In Train & evaluate, short trials demonstrate the pipeline and do not replace the published weights. An internet connection is needed to install packages. No API key or cloud account is needed to run.

## Reproduce and check

Run from this directory in the environment above. Windows users can substitute .\.venv\Scripts\python.exe for python.

```bash
python -m pytest -q
python -m task06_training.training --workers 2 --folder runs
```

The second command trains 20 models from scratch in a separate ignored directory. Use one worker on low-memory machines. To rebuild the published results in a fresh checkout, use --folder results instead, then run the following commands. These overwrite generated outputs, so keep experimental changes on a branch.

```bash
python -m task08_integration.analysis
python -m task08_integration.demo
```

Video generation additionally needs FFmpeg with libx264 and the DejaVu Sans font. Viewing the included MP4 does not. Open docs/MindPole.ipynb in VS Code or Jupyter, select the same environment, and run all cells. For a local notebook server install jupyterlab separately.

Reference run used Python 3.12, CPU PyTorch 2.15.0, Gymnasium 1.4.0, NumPy 2.3.5, pandas 2.2.3 and Streamlit 1.68.0. Different numerical libraries can diverge during training.

## Reading the files

- Each results directory has a selected model.pt, completed episodes, validation history, 30 test scores, a summary and a final memory sample. Selected models are inference checkpoints. Optimizer and replay state are not saved for resuming training.
- The main study uses 30,000 steps per run. Three seeds are shared across agents. Validation uses five fixed resets every 2,000 steps. The first best checkpoint is retained. first475 is empty if no validation check reaches 475. Training logs omit the unfinished last episode.
- The [one-factor sweep](results/sweep.csv) reuses A7 as its reference and changes one setting at a time. The architecture comparison includes 128-128, 256-128-64 and 512. Do not treat the single-seed sweep as a population estimate.
- The final buffer snapshot shows up to 30 updated records. Episode-end sensitivity and the Q-margin proxy are diagnostics. Neither modifies actions. The demo uses training seed 23 and reset 600000 at half speed.

![Learning curves for seed 23](results/curves.png)
