from backend.eval_regime import is_hit

def test_hit_rule():
 assert is_hit('Bullish',.001) and not is_hit('Bullish',-.001)
 assert is_hit('Bearish',-.001) and not is_hit('Bearish',.001)
 assert is_hit('Sideways',.029) and not is_hit('Sideways',.031)
