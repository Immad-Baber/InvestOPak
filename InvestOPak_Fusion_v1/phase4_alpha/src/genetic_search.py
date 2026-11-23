"""Symbolic Genetic Programming Algorithm for Alpha Factor Discovery.

Implements:
1. Random tree generator with depth bounds.
2. Mutation (point, parameter, subtree) and Crossover operators.
3. Tournament selection with elitism and parsimony penalty.
4. Redundancy filter (correlation threshold < 0.65 vs existing features).
5. Strict training-window evaluation (zero test data exposure).
"""
from __future__ import annotations

import copy
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from .symbolic_engine import (
    BinaryOpNode,
    ConstantNode,
    Node,
    TERMINAL_FEATURES,
    UnaryOpNode,
    VariableNode,
    evaluate_factor_fitness,
)

logger = logging.getLogger("phase4.ga_search")

UNARY_OPS = ["Cs_Rank", "Sign", "Abs", "Log", "Ts_Delta", "Ts_Mean", "Ts_Std", "Ts_Rank"]
BINARY_OPS = ["Add", "Sub", "Mul", "ProtectedDiv"]
WINDOW_PARAMS = [5, 10, 20, 60]


def generate_random_tree(max_depth: int, current_depth: int = 1, rng: np.random.Generator = None) -> Node:
    """Generate random expression tree using full/grow method."""
    if rng is None:
        rng = np.random.default_rng()

    if current_depth >= max_depth or (current_depth > 1 and rng.random() < 0.35):
        # Leaf node
        var_name = rng.choice(TERMINAL_FEATURES)
        return VariableNode(var_name)

    # Internal node
    if rng.random() < 0.45:
        # Unary
        op = rng.choice(UNARY_OPS)
        param = rng.choice(WINDOW_PARAMS) if "Ts_" in op else None
        child = generate_random_tree(max_depth, current_depth + 1, rng)
        return UnaryOpNode(op, child, param)
    else:
        # Binary
        op = rng.choice(BINARY_OPS)
        left = generate_random_tree(max_depth, current_depth + 1, rng)
        right = generate_random_tree(max_depth, current_depth + 1, rng)
        return BinaryOpNode(op, left, right)


def mutate_tree(node: Node, max_depth: int, rng: np.random.Generator) -> Node:
    """Apply mutation to expression tree."""
    if rng.random() < 0.25 or node.depth() >= max_depth:
        # Replace node with random subtree
        return generate_random_tree(max_depth=2, rng=rng)

    if isinstance(node, VariableNode):
        var_name = rng.choice(TERMINAL_FEATURES)
        return VariableNode(var_name)
    elif isinstance(node, UnaryOpNode):
        if rng.random() < 0.4:
            # Change operator
            new_op = rng.choice(UNARY_OPS)
            new_param = rng.choice(WINDOW_PARAMS) if "Ts_" in new_op else None
            return UnaryOpNode(new_op, copy.deepcopy(node.child), new_param)
        else:
            return UnaryOpNode(node.op_name, mutate_tree(node.child, max_depth, rng), node.param)
    elif isinstance(node, BinaryOpNode):
        if rng.random() < 0.3:
            new_op = rng.choice(BINARY_OPS)
            return BinaryOpNode(new_op, copy.deepcopy(node.left), copy.deepcopy(node.right))
        else:
            if rng.random() < 0.5:
                return BinaryOpNode(node.op_name, mutate_tree(node.left, max_depth, rng), copy.deepcopy(node.right))
            else:
                return BinaryOpNode(node.op_name, copy.deepcopy(node.left), mutate_tree(node.right, max_depth, rng))
    return node


def crossover_trees(parent1: Node, parent2: Node, rng: np.random.Generator) -> Node:
    """Subtree crossover between two expression trees."""
    p1 = copy.deepcopy(parent1)
    p2 = copy.deepcopy(parent2)

    if isinstance(p1, BinaryOpNode):
        if rng.random() < 0.5:
            p1.left = p2
        else:
            p1.right = p2
        return p1
    elif isinstance(p1, UnaryOpNode):
        p1.child = p2
        return p1
    return p2


def run_symbolic_alpha_search(
    df_train: pd.DataFrame,
    pop_size: int = 40,
    generations: int = 8,
    max_depth: int = 4,
    top_k_select: int = 4,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Execute symbolic genetic programming search strictly within training window."""
    logger.info("Initializing AlphaGen-inspired Symbolic Factor Discovery (Pop=%d, Gen=%d, MaxDepth=%d)...", pop_size, generations, max_depth)
    rng = np.random.default_rng(seed)

    # 1. Seed initial population with core financial patterns + random trees
    population: List[Node] = []
    seeds = [
        UnaryOpNode("Cs_Rank", UnaryOpNode("Ts_Delta", VariableNode("close"), 5)),
        BinaryOpNode("Mul", UnaryOpNode("Cs_Rank", VariableNode("ret_5d")), UnaryOpNode("Cs_Rank", VariableNode("vol_ratio_20d"))),
        UnaryOpNode("Cs_Rank", BinaryOpNode("ProtectedDiv", VariableNode("close"), UnaryOpNode("Ts_Mean", VariableNode("close"), 20))),
        UnaryOpNode("Cs_Rank", UnaryOpNode("Ts_Std", VariableNode("ret_1d"), 20)),
        BinaryOpNode("Sub", VariableNode("cs_rank_ret_20d"), VariableNode("cs_rank_volatility")),
    ]
    population.extend(seeds)

    while len(population) < pop_size:
        population.append(generate_random_tree(max_depth=3, rng=rng))

    best_individuals: List[Dict[str, Any]] = []

    for gen in range(generations):
        # Evaluate fitness of each individual
        eval_results = []
        for ind in population:
            res = evaluate_factor_fitness(ind, df_train, max_depth=max_depth)
            eval_results.append((ind, res))

        # Filter valid and sort by fitness descending
        valid_results = [(ind, res) for ind, res in eval_results if res["valid"]]
        valid_results.sort(key=lambda x: x[1]["fitness"], reverse=True)

        if not valid_results:
            logger.warning("Generation %d: No valid individuals found! Regrowing population.", gen)
            population = [generate_random_tree(max_depth=3, rng=rng) for _ in range(pop_size)]
            continue

        best_ind, best_res = valid_results[0]
        logger.info(
            "Gen %d/%d: Best Formula: %s | Daily IC: %+.4f | IR: %.2f | Fitness: %.4f",
            gen + 1,
            generations,
            best_res["formula"],
            best_res["mean_daily_ic"],
            best_res["ic_ir"],
            best_res["fitness"],
        )

        # Selection & Reproduction
        elites = [copy.deepcopy(ind) for ind, _ in valid_results[:4]]
        new_pop: List[Node] = elites.copy()

        # Tournament selection
        def _tournament():
            cand_indices = rng.choice(len(valid_results), size=min(3, len(valid_results)), replace=False)
            best_c = min(cand_indices)  # lower index = higher fitness
            return valid_results[best_c][0]

        while len(new_pop) < pop_size:
            r = rng.random()
            if r < 0.45:
                # Crossover
                p1 = _tournament()
                p2 = _tournament()
                child = crossover_trees(p1, p2, rng)
            elif r < 0.85:
                # Mutation
                p = _tournament()
                child = mutate_tree(copy.deepcopy(p), max_depth, rng)
            else:
                # Random immigration
                child = generate_random_tree(max_depth=3, rng=rng)

            if child.depth() <= max_depth:
                new_pop.append(child)

        population = new_pop

    # Final evaluation of all unique expressions
    logger.info("Search complete. Filtering top factors for redundancy (< 0.65 correlation)...")
    final_evals = []
    seen_formulas = set()
    for ind in population:
        f_str = ind.to_formula()
        if f_str in seen_formulas:
            continue
        seen_formulas.add(f_str)
        res = evaluate_factor_fitness(ind, df_train, max_depth=max_depth)
        if res["valid"] and res["fitness"] > 0:
            final_evals.append((ind, res))

    final_evals.sort(key=lambda x: abs(x[1]["mean_daily_ic"]), reverse=True)

    # Diversity & Redundancy Filter
    selected_factors: List[Dict[str, Any]] = []
    selected_series_list: List[pd.Series] = []

    for ind, res in final_evals:
        if len(selected_factors) >= top_k_select:
            break

        f_vals = ind.evaluate(df_train).fillna(0)

        # Check correlation with already selected factors
        is_redundant = False
        for prev_s in selected_series_list:
            r, _ = stats.spearmanr(f_vals, prev_s)
            if not np.isnan(r) and abs(r) > 0.65:
                is_redundant = True
                break

        if not is_redundant:
            selected_factors.append({
                "formula": res["formula"],
                "mean_daily_ic": res["mean_daily_ic"],
                "ic_ir": res["ic_ir"],
                "pct_positive": res["pct_positive"],
                "fitness": res["fitness"],
                "depth": res["depth"],
                "nodes": res["nodes"],
                "node_obj": ind,
            })
            selected_series_list.append(f_vals)
            logger.info("Selected Factor #%d: %s (Daily IC: %+.4f)", len(selected_factors), res["formula"], res["mean_daily_ic"])

    return selected_factors
