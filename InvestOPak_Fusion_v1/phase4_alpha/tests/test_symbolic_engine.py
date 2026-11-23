"""Unit tests for Phase 4 Symbolic AST and Genetic Search."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from InvestOPak_Fusion_v1.phase4_alpha.src.symbolic_engine import (
    BinaryOpNode,
    UnaryOpNode,
    VariableNode,
    evaluate_factor_fitness,
)
from InvestOPak_Fusion_v1.phase4_alpha.src.genetic_search import (
    generate_random_tree,
    mutate_tree,
    crossover_trees,
)


def test_symbolic_ast_evaluation():
    dates = ["2023-01-01", "2023-01-02", "2023-01-03"] * 3
    tickers = ["TK_A"] * 3 + ["TK_B"] * 3 + ["TK_C"] * 3
    df = pd.DataFrame({
        "effective_ticker": tickers,
        "trading_date": dates,
        "close": [10.0, 11.0, 12.0, 20.0, 21.0, 22.0, 30.0, 31.0, 32.0],
        "volume": [1000] * 9,
        "ret_1d": [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        "fwd_ret_20d": [5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0],
    })

    # Test formula: Mul(Cs_Rank(close), VariableNode(volume))
    tree = BinaryOpNode("Mul", UnaryOpNode("Cs_Rank", VariableNode("close")), VariableNode("volume"))
    assert tree.depth() == 3
    assert tree.node_count() == 4
    assert tree.to_formula() == "Mul(Cs_Rank(close), volume)"

    res = tree.evaluate(df)
    assert len(res) == len(df)
    assert res.notna().all()


def test_genetic_operators():
    rng = np.random.default_rng(42)
    tree1 = generate_random_tree(max_depth=3, rng=rng)
    tree2 = generate_random_tree(max_depth=3, rng=rng)

    assert tree1.depth() <= 3
    assert tree2.depth() <= 3

    mutated = mutate_tree(tree1, max_depth=4, rng=rng)
    assert mutated.depth() <= 4

    crossed = crossover_trees(tree1, tree2, rng)
    assert crossed is not None
