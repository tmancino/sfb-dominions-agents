"""Pre-battle province observations; no outcome fields or inferred neutrality."""
SCALES = ('order', 'productivity', 'heat', 'growth', 'luck', 'magic')


def encode(environment, *, turn, province):
    """Caller must establish pre-host provenance; exact snapshot stamps required."""
    if type(turn) is not int:
        raise ValueError('valid snapshot identity required')
    if province is not None and (type(province) is not int or province <= 0):
        raise ValueError('valid snapshot identity required')
    if environment is not None and (
            province is None or
            not isinstance(environment, dict)
            or type(environment.get('turn')) is not int
            or type(environment.get('province')) is not int
            or environment.get('turn') != turn or environment.get('province') != province):
        raise ValueError('environment snapshot mismatch')
    environment = environment or {}
    scales = environment.get('scales')
    if scales is not None and not isinstance(scales, dict):
        raise ValueError('province scales must be a mapping or unknown')
    scales = scales or {}
    result = {}
    for key in SCALES:
        value = scales.get(key)
        if value is not None and type(value) is not int:
            raise ValueError('integer province scale required')
        result['scale:'+key] = value if value is not None else 0
        result['scale:'+key+':unknown'] = int(value is None)
    terrain = environment.get('terrain')
    if terrain is not None and (type(terrain) is not int or not 0 <= terrain < 2**64):
        raise ValueError('unsigned terrain mask required')
    result['terrain:unknown'] = int(terrain is None)
    for bit in range(64):
        result[f'terrain:bit:{bit}'] = ((terrain or 0) >> bit) & 1
    return result
