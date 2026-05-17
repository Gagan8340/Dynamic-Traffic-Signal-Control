# Traffic Signal Control with Reinforcement Learning

Conference-paper support repository for adaptive traffic signal optimization using four RL algorithms:

- Q-Learning
- SARSA
- Standard DQN
- Double DQN

The repository contains:

- A reproducible offline comparison pipeline (training + metrics + figures)
- A live web dashboard (Flask + Leaflet + Chart.js) with real-time Double DQN simulation across seven Tamil Nadu intersections

## 1. Abstract

This project studies reinforcement learning for traffic signal control under a unified experimental protocol. Four algorithms are trained on the same synthetic dataset, with matched episode count, action space, state design, and reward structure. The system reports per-episode reward, waiting time, queue length, throughput, and convergence behavior, and exports publication-ready visualizations and summary tables.

In parallel, a live dashboard demonstrates Double DQN behavior in a dynamic multi-city simulation that includes scenario injection (emergency, accident, festival), heatmap visualization, and multi-cluster coordinated control.

## 2. Research Objective

The objective is to evaluate whether neural Q-learning methods improve traffic efficiency relative to tabular baselines under controlled conditions, and to provide reproducible artifacts suitable for conference reporting.

## 3. Contributions

- Unified benchmark of 4 RL algorithms in one codebase
- Common training protocol for fair comparison (500 episodes, 100 steps/episode)
- End-to-end artifact generation: CSV, JSON, summary tables, and publication figures
- Real-time simulation dashboard with model checkpointing and streaming metrics
- Scenario-driven and corridor-style coordinated signal control in the live demo

## 4. Algorithms

| Algorithm | Learning Type | Policy Type | Core Update Idea |
|---|---|---|---|
| Q-Learning | Tabular TD | Off-policy | Uses max next-state action value |
| SARSA | Tabular TD | On-policy | Uses value of actual next selected action |
| DQN | Deep Q-learning | Off-policy | Single network for value selection/evaluation (more overestimation risk) |
| Double DQN | Deep Q-learning | Off-policy | Policy network selects action, target network evaluates it |

## 5. Environment and Formulation

### 5.1 Action Space

- `0`: Hold current phase
- `1`: Switch to next phase

### 5.2 State Design

For deep agents, the state is 9-dimensional:

- 4 normalized directional vehicle features (`N,S,E,W`)
- 4 one-hot phase indicators
- 1 normalized phase-duration feature

For tabular agents, state is discretized into bins:

- Discretized `N,S,E,W` vehicle counts
- Current phase index
- Discretized phase duration

### 5.3 Reward Function

The project uses the same penalty-based reward function across training pipelines:

$$
R = -\left(\alpha \cdot \text{wait\_time} + \beta \cdot \text{remaining\_queue} + \gamma \cdot \text{switch}\right)
$$

with:

- $\alpha=0.6$
- $\beta=0.3$
- $\gamma=0.1$

### 5.4 Deep Network

Both DQN variants use:

- MLP: `9 -> 128 -> 128 -> 2`
- ReLU activations
- Replay buffer: `10000`
- Batch size: `32`
- Gradient clipping enabled

Double DQN target formation follows:

$$
a^* = \arg\max_a Q_{\text{policy}}(s', a), \quad
y = r + \gamma Q_{\text{target}}(s', a^*)
$$

## 6. Dataset

Dataset file: `data/traffic_dataset.csv`

Generation module: `src/dataset_generator.py`

Default generation profile:

- 7 Tamil Nadu cities
- 30 simulated days
- 16 samples/intersection/day
- Time-of-day traffic multipliers
- Multi-direction vehicle counts and synthetic reward fields

Core schema columns:

- `intersection_id`
- `city`
- `timestamp`
- `north_vehicle_count`, `south_vehicle_count`, `east_vehicle_count`, `west_vehicle_count`
- `vehicle_type_distribution`
- `avg_wait_time`
- `queue_length`
- `signal_phase`
- `reward`

## 7. Experimental Protocol (Offline Comparison)

Main orchestrator: `src/rl_comparison.py`

Entry point: `run_rl_comparison.py`

Fixed configuration used in code:

- Episodes: `500`
- Steps/episode: `100`
- Epsilon: `1.0 -> 0.01`
- Epsilon decay: `0.99065`
- Tabular LR / gamma: `0.1 / 0.95`
- DQN LR / gamma: `0.001 / 0.99`
- Target update frequency: every `10` episodes
- Random seed: `42`

Metrics collected per episode:

- Total reward
- Average waiting time
- Average queue length
- Throughput
- Training loss (DQN variants)

Final comparison is computed over the last 50 episodes.

Convergence episode is estimated with sliding-window reward variance (`src/metrics_collector.py`).

## 8. Current Reported Results (From Saved Artifacts)

Source: `results/rl_comparison/final_comparison_table.csv`

| Algorithm | Final Reward | Final Avg Waiting Time (s) | Final Queue Length | Final Throughput | Convergence Episode |
|---|---:|---:|---:|---:|---:|
| DQN | -1948.6140 | 24.3270 | 16.1292 | 1929.72 | 1 |
| Double DQN | -1959.0380 | 24.3720 | 16.4080 | 1934.70 | 1 |
| SARSA | -2629.2860 | 28.9140 | 29.7308 | 2200.00 | 79 |
| Q-Learning | -2653.1540 | 29.2290 | 29.8912 | 2200.00 | 1 |

Waiting-time reduction is computed in `src/final_bar_graph.py` using worst model as baseline:

$$
	ext{Reduction}(\%) = \frac{\text{WorstWait} - \text{ModelWait}}{\text{WorstWait}} \times 100
$$

Using the current saved results (worst wait = Q-Learning, 29.229s):

- Q-Learning: `0.00%`
- SARSA: `1.08%`
- DQN: `16.77%`
- Double DQN: `16.62%`

## 9. Generated Outputs

Output directory: `results/rl_comparison/`

Important files:

- `all_algorithms_metrics.csv`
- `q_learning_episode_metrics.csv`
- `sarsa_episode_metrics.csv`
- `dqn_episode_metrics.csv`
- `double_dqn_episode_metrics.csv`
- `final_comparison_table.csv`
- `comparison_summary.json`
- `unified_comparison.png`
- `final_efficiency_bar_graph.png`

## 10. Live Dashboard System

Main service: `app.py`

Frontend: `templates/index.html`

### 10.1 Features

- Real-time simulation of 7 intersections
- Side-by-side AI vs traditional controller metrics
- Training trend mini-charts (reward/loss/epsilon)
- Congestion heatmap overlay
- Scenario injection:
    - Emergency
    - Accident
    - Festival
- Multi-cluster coordinated adaptive control with directional wave settings
- Historical episode summary modal
- Streaming updates via Server-Sent Events
- Periodic checkpoint autosave and simulation CSV logging

### 10.2 API Endpoints

- `GET /api/state`
- `GET /api/stream`
- `GET /api/cities`
- `POST /api/scenario`
- `GET /api/history`
- `POST /api/coordinated` (legacy toggle behavior)
- `POST /api/coordination/cluster`
- `GET /api/coordination/metrics`

### 10.3 Runtime Logs and Checkpoints

- Checkpoints: `checkpoints/agent.pt`, `checkpoints/engine.pkl`
- Live simulation log: `data/simulation_log.csv`

## 11. Project Structure

```
traffic_dqn/
|-- app.py
|-- run_rl_comparison.py
|-- START_DASHBOARD.bat
|-- requirements.txt
|-- README.md
|-- checkpoints/
|-- data/
|   |-- traffic_dataset.csv
|   `-- simulation_log.csv
|-- models/
|   `-- comparison/
|-- results/
|   `-- rl_comparison/
|-- src/
|   |-- comparison_visualizer.py
|   |-- dataset_generator.py
|   |-- dqn_training.py
|   |-- final_bar_graph.py
|   |-- metrics_collector.py
|   |-- q_learning.py
|   |-- rl_comparison.py
|   |-- sarsa.py
|   |-- standard_dqn.py
|   |-- traffic_api.py
|   `-- traffic_environment.py
|-- static/
`-- templates/
        `-- index.html
```

## 12. Reproducibility Guide

### 12.1 Environment Setup (Windows PowerShell)

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 12.2 Generate Dataset (Optional Regeneration)

```powershell
python src/dataset_generator.py
```

### 12.3 Run Full RL Comparison

```powershell
python run_rl_comparison.py
```

### 12.4 Run Final Efficiency Bar Graph Only

```powershell
python src/final_bar_graph.py
```

### 12.5 Launch Live Dashboard

```powershell
python app.py
```

or on Windows:

```powershell
./START_DASHBOARD.bat
```

Dashboard URL: `http://127.0.0.1:5000`

## 13. Notes for Conference Writing

Suggested sections to map directly from this repo:

- Problem setup and motivation: Sections 1-3
- Methodology: Sections 4-7
- Experimental results: Section 8 + figures in `results/rl_comparison/`
- System demonstration: Section 10
- Reproducibility statement: Section 12

If reporting numerical outcomes in the paper, cite values from generated files (CSV/JSON) rather than hardcoding manually.

## 14. Limitations and Scope

- Dataset is synthetic, not from live detector infrastructure
- Environment dynamics are simplified and not full microscopic traffic simulation
- Throughput and waiting-time behavior depend on current reward shaping and phase logic assumptions
- Real-world deployment would require sensor integration, robust safety constraints, and hardware-in-the-loop validation

## 15. Technology Stack

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Flask
- Flask-CORS
- Leaflet.js
- Chart.js

## 16. License / Usage

Academic research project. Use with attribution in research and educational contexts.
