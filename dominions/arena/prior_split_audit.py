"""Check whether a fixed prior is independent of outcome-validation games."""


def audit(prior, evaluation_games):
    raw = prior.get('source_game_ids')
    evaluation = {str(g) for g in evaluation_games}
    if not isinstance(raw, list) or not raw or any(not isinstance(g, (str, int)) or isinstance(g, bool) for g in raw):
        return dict(status='unknown', evaluation_games=len(evaluation), overlap_game_ids=None,
                    reason='Prior lacks explicit source game identities; count and shuffle seed do not prove disjointness')
    source = {str(g) for g in raw}
    overlap = sorted(source & evaluation)
    return dict(status='overlap' if overlap else 'disjoint', prior_games=len(source),
                evaluation_games=len(evaluation), overlap_game_ids=overlap,
                reason='Fixed prior overlaps held-out games' if overlap else 'Explicit prior source identities are disjoint',
                scope='Identity comparison only; does not verify source manifest truth or combat calibration')
