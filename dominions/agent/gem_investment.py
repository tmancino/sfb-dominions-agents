"""Smooth marginal gem opportunity prices for explicit investment comparisons."""
import math


def marginal_price(stock, income, base_price, horizon, committed=0, *, surplus_exponent=1.0, minimum_price_fraction=0.0):
    """Preserve near-term funding; surplus progressively lowers opportunity cost.

    This is a policy utility heuristic, not a market price or forced spend quota.
    The horizon is a rolling funding window, never a turn-based phase deadline.
    """
    values = (stock, income, base_price, horizon, committed, surplus_exponent, minimum_price_fraction)
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('finite nonnegative gem investment inputs required')
    if minimum_price_fraction > 1:
        raise ValueError('minimum price fraction must lie in [0, 1]')
    reserve = committed + income * horizon
    fraction = min(1.0, (reserve + 1) / (stock + 1)) ** surplus_exponent
    return base_price * max(minimum_price_fraction, fraction)


def current_path_price(state, path, base, config):
    """Price current surplus; national income conservatively bounds path income.

    Without observed income or stock, keep the full opportunity price. This
    changes valuation only; it neither creates spendable gems nor mandates a buy.

    `gem_stock_by_path` is PRESENT and None whenever perception could not decode the
    .trn gem block (perception.py; obs_registry.toml records None as the unreadable
    sentinel), so a `{}` dict default never fires there -- `or {}` is what reads it.
    """
    stock = (state.get('gem_stock_by_path') or {}).get(path)
    income = state.get('gem_income')
    if stock is None or income is None:
        return base
    return marginal_price(stock, income, base, config.get('funding_window_turns', 6),
                          surplus_exponent=config.get('surplus_exponent', 1.0),
                          minimum_price_fraction=config.get('minimum_price_fraction', 0.0))


def current_earth_price(state, config):
    return current_path_price(state, 'earth', config['earth_gem_gold'], config)


def current_replacement_prices(obs):
    """Verified 9-earth/15-Clockwork recipe; no invented prices for other summons."""
    from pathlib import Path

    from omegaconf import OmegaConf

    state = obs.nation_state or {}
    if obs.nation_id != 60 or 'earth' not in (state.get('gem_stock_by_path') or {}):
        return {}
    config = OmegaConf.to_container(OmegaConf.load(
        Path(__file__).resolve().parents[1] / 'configs/ritual_investments.yaml'), resolve=True)
    return {982: 9 * current_earth_price(state, config) / 15}
