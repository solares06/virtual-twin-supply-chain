# Virtual Twin for Supply Chain Resilience & Macro-Financial Risk

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Machine%20Learning-orange)
![Simulation](https://img.shields.io/badge/Simulation-Discrete%20Event-success)
![Finance](https://img.shields.io/badge/Finance-OpVaR%20Modeling-yellow)

## 📌 Executive Summary
The **Virtual Twin for Supply Chain Resilience** is an advanced stochastic simulation engine built to quantify the financial fragility of multi-echelon supply networks. Moving beyond standard deterministic models, this engine integrates Object-Oriented Discrete Event Simulation (DES) with PyTorch-based Bayesian Neural Networks (BNNs) to dynamically inject macroeconomic shocks. 

The system maps physical operational bottlenecks directly to a corporate P&L, calculating critical tail-risk metrics such as **99% Operational Value at Risk (OpVaR)** and **Conditional Value at Risk (CVaR)**.

## 🏗️ Core Architecture

This project is separated into four distinct, interlocking layers:

1. **`twin_core` (The Digital Sandbox):** An Object-Oriented Python simulation defining the physical reality of the network. It models interconnected `Supplier`, `Warehouse`, and `Retailer` nodes operating on stochastic demand and dynamic (s, S) inventory policies. 
2. **`quant_layer` (The Stochastic Brain):** Replaces static lead times with a PyTorch BNN that ingests macroeconomic data to predict and inject realistic supply chain shocks (e.g., port closures, extreme freight delays, and cost multipliers).
3. **`finance_layer` (The Business Translation):** A dynamic ledger that records daily holding costs, stockout penalties, and transit rate fluctuations. It converts physical inventory starvation into precise net profit and working capital metrics.
4. **`analysis_layer` (The Optimization Engine):** Runs 1,000+ path Monte Carlo simulations to plot the Efficient Risk Frontier, proving the optimal balance between trapped working capital and systemic tail-risk.

## 🚀 Getting Started

### Prerequisites
Install the required dependencies from the `requirements.txt` file:

```bash
pip install -r requirements.txt
```

### Execution
Due to the modular architecture, ensure the `src` directory is in your Python path before executing the CLI scripts.

**1. Run a Single Operational Year (Trace Daily Mechanics):**
Executes a 365-day deterministic or single-stochastic path and returns the end-of-year P&L, total lost sales, and working capital footprint.

```bash
PYTHONPATH=src python scripts/run_simulation.py --days 365 --seed 42
```

**2. Run the Full Monte Carlo Risk Engine (Calculate OpVaR):**
Spins up thousands of parallel simulation paths to calculate the 99% Value at Risk (VaR) and Conditional Value at Risk (CVaR) caused by structural and macroeconomic shocks.

```bash
PYTHONPATH=src python scripts/run_monte_carlo.py --days 365 --paths 1000
```

**3. Generate the Resilience Premium Distribution Plot:**
Runs a comparative Monte Carlo experiment to visualize the financial advantage of a resilient network vs. a lean network under heavy macro-shocks.

```bash
PYTHONPATH=src python scripts/run_experiments.py
```


## 📊 Strategic Research & Application
This repository is engineered to bridge the gap between heavy operations research and corporate finance. By solving the "Newsvendor Problem" at a multi-echelon scale under extreme stochastic uncertainty, this engine demonstrates how machine learning can prescribe actionable capital allocation strategies for resilient network design.

---
**Developed by:** Souranil Sen  
**Focus:** Operations Management, Quantitative Finance, Data Science, Agentic AI
