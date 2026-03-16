from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import seaborn as sns


def plot_pnl_distribution(
    results: np.ndarray,
    var: Optional[float] = None,
    cvar: Optional[float] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Plot a single P&L distribution with optional VaR/CVaR markers.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(results, kde=True, stat="density", ax=ax)
    ax.set_xlabel("End-of-year P&L")
    ax.set_ylabel("Density")
    if var is not None:
        ax.axvline(-var, color="red", linestyle="--", label=f"VaR ({var:.2f})")
    if cvar is not None:
        ax.axvline(-cvar, color="orange", linestyle=":", label=f"CVaR ({cvar:.2f})")
    if var is not None or cvar is not None:
        ax.legend()
    return ax


def plot_scenario_comparison(
    lean_pnl: np.ndarray,
    resilient_pnl: np.ndarray,
    alpha: float = 0.99,
    output_path: Optional[Path] = None,
) -> None:
    """
    Overlay P&L distributions for Lean vs Resilient scenarios.
    """
    plt.figure(figsize=(8, 5))
    sns.kdeplot(lean_pnl, label="Lean", fill=True, alpha=0.3)
    sns.kdeplot(resilient_pnl, label="Resilient", fill=True, alpha=0.3)
    plt.xlabel("End-of-year P&L")
    plt.ylabel("Density")
    plt.title(f"Resilience Premium (alpha={alpha:.2f})")
    plt.legend()
    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)
    else:
        plt.show()


def plot_working_capital_frontier(
    df,
    output_path: Optional[Path] = None,
) -> None:
    """
    Scatter plot of average working capital vs OpVaR from a DataFrame with
    columns ['avg_working_capital', 'opvar'].
    """
    wc = np.asarray(df["avg_working_capital"], dtype=float)
    opvar = np.asarray(df["opvar"], dtype=float)

    plt.figure(figsize=(6, 5))
    plt.scatter(wc, opvar, c="tab:blue")
    plt.xlabel("Average Working Capital")
    plt.ylabel("OpVaR (99% loss)")
    plt.title("Working Capital vs OpVaR")
    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)
    else:
        plt.show()


def visualize_network_risk(
    risk_by_node: Dict[str, float],
    output_path: Optional[Path] = None,
) -> None:
    """
    Visualize a supply chain network as a risk heatmap over nodes.
    """
    graph = nx.DiGraph()
    for node_id, risk in risk_by_node.items():
        graph.add_node(node_id, risk=risk)

    node_ids = list(risk_by_node.keys())
    for i in range(len(node_ids) - 1):
        graph.add_edge(node_ids[i], node_ids[i + 1])

    risks = np.array([graph.nodes[n]["risk"] for n in graph.nodes()])
    norm_risks = (risks - risks.min()) / (risks.ptp() + 1e-9)
    colors = plt.cm.Reds(norm_risks)

    pos = nx.spring_layout(graph, seed=42)
    plt.figure(figsize=(6, 5))
    nx.draw(graph, pos, with_labels=True, node_color=colors, cmap="Reds", node_size=800, arrows=True)
    sm = plt.cm.ScalarMappable(cmap="Reds", norm=plt.Normalize(vmin=risks.min(), vmax=risks.max()))
    sm.set_array([])
    plt.colorbar(sm, label="Risk score")
    plt.title("Network Risk Heatmap")
    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)
    else:
        plt.show()

