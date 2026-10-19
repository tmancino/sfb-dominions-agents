"""Interchangeable research policies over current lane playbooks and typed tools.

Callbacks receive JSON data, never the environment, belief DB or writable context.
No model weights are trained here. Network inference is explicit and opt-in.
"""
import json
import math
import urllib.request
from copy import deepcopy
from dataclasses import asdict

from dominions.agent.deployment_planning import MAP_VERBS
from dominions.agent.isolation import assert_fog_limited
from dominions.agent.tools import TOOLS
from dominions.agent.types import Alternative, Lane, LaneResult, Proposal
from dominions.arena.diary import plain

MODES = ('graph_selector', 'llm_strategist', 'graph_composer', 'adaptive_graph',
         'direct_orders')


class InvalidPolicy(ValueError):
    pass


class JSONModel:
    """OpenAI-compatible chat transport; also supports local inference servers.

    Endpoint/model are explicit. Keys are supplied by the caller, never logged.
    Network faults or malformed responses fail the turn before any orders write.
    """
    needs_network = True

    def __init__(self, *, endpoint, model, api_key=None, timeout=60, max_tokens=4096,
                 assistant_prefill=None, disable_thinking=False):
        self.endpoint, self.model, self.api_key = endpoint, model, api_key
        self.timeout, self.max_tokens = timeout, max_tokens
        self.assistant_prefill, self.disable_thinking = assistant_prefill, disable_thinking
        self.last_usage = {}

    def __call__(self, request):
        payload = dict(model=self.model, temperature=0, max_tokens=self.max_tokens,
                       messages=[{'role': 'system', 'content':
                           'Return one JSON object matching response_contract. Use only supplied '
                           'observations and tools. Unknown evidence is not certainty. All orders '
                           'are proposals and remain subject to execution checks.'},
                           {'role': 'user', 'content': json.dumps(request, allow_nan=False)}])
        if self.assistant_prefill is not None:
            payload['messages'].append({'role': 'assistant', 'content': self.assistant_prefill})
        if self.disable_thinking:
            payload['thinking'] = {'type': 'disabled'}
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        req = urllib.request.Request(self.endpoint, data=json.dumps(payload).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            result = json.load(response)
        self.last_usage = dict(result.get('usage') or {})
        return json.loads(result['choices'][0]['message']['content'])


def catalog(ctx):
    result = {}
    for lane, lr in ctx.lane_results.items():
        if lane in (Lane.PERCEPTION, Lane.SYNTHESIS):
            continue
        alts = lr.proposal.alternatives if lr.proposal and not lr.orders else [Alternative(orders=lr.orders, plan=lr.plan)]
        for i, alt in enumerate(alts):
            result[f'{lane.value}:{i}'] = (lane, alt)
    return result


def condition(spec, observation):
    """Small declarative vocabulary; missing evidence never satisfies a condition."""
    if not isinstance(spec, dict):
        raise InvalidPolicy('condition must be an object')
    kind = spec.get('kind')
    if kind == 'always':
        return True
    if kind == 'province_owner':
        return any(p.get('province_id') == spec.get('province') and 'owner' in p
                   and p['owner'] == spec.get('owner') for p in observation.provinces)
    if kind == 'commander_at':
        return any(u.get('instance_id') == spec.get('commander')
                   and u.get('nation') == observation.nation_id
                   and u.get('province') == spec.get('province')
                   and u.get('current_hp', 0) > 0 for u in observation.commanders)
    if kind == 'building_present':
        field = {'fort': 'has_fort', 'lab': 'has_lab', 'temple': 'has_temple'}.get(spec.get('building'))
        if field is None:
            raise InvalidPolicy('unknown building')
        return any(p.get('province_id') == spec.get('province') and p.get(field) is True
                   for p in observation.provinces)
    raise InvalidPolicy(f'unknown condition {kind!r}')


def graph_choices(nodes, obs, candidates):
    """Evaluate a bounded DAG anew each turn. Dependencies require observed completion.

    Forks use guards, joins require ALL predecessors complete. A completed node
    unlocks successors; selecting an action does not count as completing it.
    Model must rebind action IDs to the current turn's candidate catalog.
    """
    if not isinstance(nodes, list) or len(nodes) > 128:
        raise InvalidPolicy('graph requires at most 128 nodes')
    by_id = {n['id']: n for n in nodes}
    if len(by_id) != len(nodes):
        raise InvalidPolicy('duplicate graph node')
    visiting, visited, ordered = set(), set(), []

    def visit(identity):
        if identity in visiting or identity not in by_id:
            raise InvalidPolicy('cycle or unknown predecessor')
        if identity in visited:
            return
        visiting.add(identity)
        for dep in by_id[identity].get('after', []):
            visit(dep)
        visiting.remove(identity)
        visited.add(identity)
        ordered.append(identity)
    for identity in by_id:
        visit(identity)
    states, selected = {}, []
    for identity in ordered:
        node = by_id[identity]
        action = node.get('candidate')
        if action is not None and action not in candidates:
            raise InvalidPolicy('graph references unknown current candidate')
        if action is not None and node.get('complete', {}).get('kind') == 'always':
            raise InvalidPolicy('action nodes cannot be unconditionally complete; omit complete for immediate actions')
        if node.get('complete') is not None and condition(node['complete'], obs):
            states[identity] = 'completed_observed'
        elif any(states[d] != 'completed_observed' for d in node.get('after', [])):
            states[identity] = 'waiting'
        elif not condition(node.get('when', {'kind': 'always'}), obs):
            states[identity] = 'guard_false'
        elif action is None:
            states[identity] = 'waiting'
        else:
            states[identity] = 'selected'
            selected.append(action)
    return selected, states


class ResearchPolicy:
    """One policy serves strategy selection before allocation and orders afterwards.

    graph_selector callback returns finite scores keyed by candidate ID.
    Other modes return {'turn': n, 'selected': [ids]}, {'turn': n, 'nodes': [...]},
    or {'turn': n, 'orders': [{'method': ..., 'commander_iid': ..., 'args': {...}}]}.
    The strategy stage always chooses IDs (or scores) from strategy candidates.
    """
    def __init__(self, mode, infer, *, max_queries=4):
        if mode not in MODES or not callable(infer):
            raise InvalidPolicy('unknown mode or missing inference callable')
        if type(max_queries) is not int or not 0 <= max_queries <= 32:
            raise InvalidPolicy('max_queries must be between 0 and 32')
        self.mode, self.infer, self.max_queries = mode, infer, max_queries
        self.previous = {}
        self.needs_network = bool(getattr(infer, 'needs_network', False))

    def apply(self, obs, ctx, *, stage):
        from dominions.agent.item_tools import ITEM_QUERY_SCHEMA
        from dominions.agent.rules_tools import SCHEMAS, SKILL, invoke

        assert_fog_limited(obs)
        candidates = {k: v for k, v in catalog(ctx).items()
                      if (v[0] == Lane.STRATEGY) == (stage == 'strategy')}
        from dominions.agent.tools import DEFAULT_TOOL_CATALOG
        tool_catalog = ctx.features.get('strategy_tool_catalog') or DEFAULT_TOOL_CATALOG
        tool_scope = ctx.features.get('strategy_tool_scope')
        bundles = tuple((tool_scope or {}).get('bundles') or ())
        tools = tuple((tool_scope or {}).get('tools') or ())
        active_tools = (tool_catalog.resolve(bundles=bundles, tools=tools)
                        if bundles or tools else TOOLS)
        observation = plain(asdict(obs))
        request = dict(turn=obs.turn, stage=stage, mode=self.mode,
                       previous_plan=deepcopy(self.previous.get(stage)),
                       candidates={k: plain(v[1]) for k, v in candidates.items()},
                       observation=observation,
                       tool_schemas=[t.schema() for t in active_tools.values()] + [ITEM_QUERY_SCHEMA] + SCHEMAS,
                       skills=[SKILL],
                       tool_call_contract={'turn': obs.turn, 'tool_call': {'name': 'rules_rows', 'arguments': {'table': 'BaseI', 'filters': {'id': '374'}}}},
                       response_contract=("{turn: integer, scores: {candidate_id: finite number}}"
                           if self.mode == 'graph_selector' else
                           "{turn: integer, selected: [candidate_id]}" if stage == 'strategy' or self.mode == 'llm_strategist' else
                           "{turn: integer, nodes: [{id, candidate, after: [node_id], when: condition, complete: condition}]}"
                           if self.mode == 'graph_composer' else
                           "{turn: integer, orders: [{method, commander_iid, args}]}"),
                       graph_semantics='when gates execution; complete suppresses execution. Omit complete for immediate actions. Never use complete:always on a candidate node. after requires observed predecessor completion, not merely selection.',
                       condition_kinds=['always', 'province_owner', 'commander_at', 'building_present'],
                       rules_data_help='Discover tables with rules:tables, inspect schema:true, then filter actual columns. All fields are returned; numeric values may be strings. Use next_offset for pagination. Static item benefits do not establish current forge/equip eligibility. Recheck paths, research, inventory, ownership and funding this turn. See documents/rules-data-interface.md.',
                       query_contract={'query': 'observation section name, candidate ID, item:<id>, item:<name>, rules:tables, or rules:{"table":"BaseU","schema":true} / rules:{"table":"BaseI","filters":{"id":"374"},"limit":50,"offset":0}', 'turn': obs.turn})
        if self.mode == 'adaptive_graph' and stage != 'strategy':
            from dominions.agent.adaptive_strategy import StrategyComposer, graph_definition_dict
            from dominions.agent.strategy_portfolio import SHARED_STRATEGY, ULM_STRATEGY

            operations = ctx.features.get('national_strategy_candidates') or ()
            graph_library = dict(ctx.features.get('strategy_graph_library') or {
                SHARED_STRATEGY.id: SHARED_STRATEGY,
                ULM_STRATEGY.id: ULM_STRATEGY})
            if len(graph_library) > 128:
                raise InvalidPolicy('strategy graph library exceeds 128 definitions')
            request['strategy_graphs'] = [graph_definition_dict(graph)
                                         for graph in graph_library.values()]
            composer = StrategyComposer(graph_library)
            expanded = {identity: composer.expanded(identity) for identity in graph_library}
            request['strategy_operations'] = [{
                'id': operation.id, 'node_id': operation.node_id,
                'ready_turn': operation.ready_turn, 'deadline': operation.deadline,
                'value': operation.value_at(obs.turn),
                'bindings': plain(dict(operation.bindings)),
                'basis': operation.basis, 'evidence': list(operation.evidence),
                'reasoning': expanded[operation.graph_id].nodes[
                    operation.node_id].reasoning.as_dict(),
            } for operation in operations]
            request['reasoning_policy'] = (
                'Resolve each graph piece at its lowest verified allowed layer. '
                'Treat lower-layer evidence as input; escalate only on abstention or failure.')
            request['response_contract'] = (
                '{turn: integer, graph: generated strategy graph, '
                'selected_operations: [current operation id], '
                'selected: [current lane candidate id]}')
        transcript = []
        for _ in range(self.max_queries + 1):
            answer = self.infer(deepcopy(request))
            if not isinstance(answer, dict) or type(answer.get('turn')) is not int or answer['turn'] != obs.turn:
                raise InvalidPolicy('response must identify current turn')
            transcript.append(deepcopy(answer))
            if 'tool_call' in answer:
                call = answer['tool_call']
                db = ctx.features.get('gamedata_db')
                if not db or not isinstance(call, dict):
                    raise InvalidPolicy('rules tool requires database and structured call')
                try:
                    result = invoke(db, call.get('name'), call.get('arguments', {}))
                except ValueError as error:
                    raise InvalidPolicy(str(error)) from error
                request.setdefault('query_results', []).append({'tool_call': call, 'result': result})
                continue
            if 'query' not in answer:
                break
            query = answer['query']
            if query in observation:
                result = observation[query]
            elif query in request['candidates']:
                result = request['candidates'][query]
            elif isinstance(query, str) and query.startswith('rules:'):
                from dominions.formats.rules_catalog import request as rules_request
                db = ctx.features.get('gamedata_db')
                if not db:
                    raise InvalidPolicy('rules query requires a gamedata database')
                try:
                    result = rules_request(db, query)
                except ValueError as error:
                    raise InvalidPolicy(str(error)) from error
            elif isinstance(query, str) and query.startswith('item:'):
                from dominions.agent.item_tools import query_request
                db = ctx.features.get('gamedata_db')
                if not db:
                    raise InvalidPolicy('item query requires a gamedata database')
                try:
                    result = query_request(db, query)
                except ValueError as error:
                    raise InvalidPolicy(str(error)) from error
            else:
                raise InvalidPolicy('unknown read-only query')
            request.setdefault('query_results', []).append({'query': query, 'result': result})
        else:
            raise InvalidPolicy('policy query budget exceeded')
        states = {}
        adaptive_proposal = None
        direct = stage != 'strategy' and self.mode == 'direct_orders'
        if self.mode == 'graph_selector':
            scores = answer.get('scores', {})
            if not isinstance(scores, dict) or set(scores) != set(candidates):
                raise InvalidPolicy('scores must cover the exact current catalog')
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in scores.values()):
                raise InvalidPolicy('scores must be finite numbers')
            selected = []
            for lane in sorted({v[0] for v in candidates.values()}, key=lambda lane: lane.value):
                ids = [k for k, v in candidates.items() if v[0] == lane]
                selected.append(max(ids, key=lambda k: scores[k]))
        elif self.mode == 'graph_composer' and stage != 'strategy':
            selected, states = graph_choices(answer.get('nodes'), obs, candidates)
        elif self.mode == 'adaptive_graph' and stage != 'strategy':
            from dominions.agent.adaptive_strategy import (
                validate_generated_graph,
                validate_generated_selection,
            )
            from dominions.agent.strategy_portfolio import SHARED_STRATEGY, ULM_STRATEGY

            try:
                graph_library = dict(ctx.features.get('strategy_graph_library') or {
                    SHARED_STRATEGY.id: SHARED_STRATEGY,
                    ULM_STRATEGY.id: ULM_STRATEGY})
                generated = validate_generated_graph(
                    answer.get('graph') or {},
                    library=graph_library)
                operation_catalog = {
                    operation.id: operation for operation in
                    (ctx.features.get('national_strategy_candidates') or ())}
                proposed = validate_generated_selection(
                    answer.get('selected_operations'), operation_catalog)
            except (ValueError, TypeError) as error:
                raise InvalidPolicy(str(error)) from error
            authorized = set((ctx.features.get('national_strategy_portfolio') or {}).get('selected') or ())
            if any(operation.id not in authorized for operation in proposed):
                raise InvalidPolicy('adaptive graph operations must remain inside the feasible portfolio')
            adaptive_proposal = {
                'turn': obs.turn, 'graph': graph_definition_dict(generated),
                'selected_operations': [operation.id for operation in proposed],
                'status': 'validated proposal; deterministic portfolio and synthesis remain authoritative',
            }
            selected = answer.get('selected')
        elif direct:
            selected = []
        else:
            selected = answer.get('selected')
        if not isinstance(selected, list) or any(type(k) is not str or k not in candidates for k in selected):
            raise InvalidPolicy('selected IDs must belong to the current catalog')
        if len(set(selected)) != len(selected):
            raise InvalidPolicy('duplicate selected candidate')
        if stage == 'strategy' and len(selected) != 1:
            raise InvalidPolicy('select exactly one strategy')
        grouped = {}
        for identity in selected:
            lane, alt = candidates[identity]
            grouped.setdefault(lane, []).append(alt)
        if direct:
            orders = []
            raw_orders = answer.get('orders')
            if not isinstance(raw_orders, list) or len(raw_orders) > 4096:
                raise InvalidPolicy('orders must be a bounded list')
            for raw in raw_orders:
                if set(raw) - {'method', 'commander_iid', 'args'} or raw.get('method') not in active_tools:
                    raise InvalidPolicy('invalid direct tool')
                cid = raw.get('commander_iid')
                if cid is not None and type(cid) is not int:
                    raise InvalidPolicy('commander ID must be an integer')
                orders.append(active_tools[raw['method']].propose(
                    commander_iid=cid, **raw.get('args', {})))
            grouped[Lane.MILITARY] = [Alternative(orders=orders, plan='direct research policy orders')]
        # Reject conflicts as a whole before mutating the turn context.
        claimed, troop_claims = {}, set()
        for alts in grouped.values():
            for alt in alts:
                local_troops = set()
                for order in alt.orders:
                    if order.method in MAP_VERBS and order.commander_iid is not None:
                        cid = order.commander_iid
                        if cid in claimed:
                            raise InvalidPolicy('conflicting commander map duties')
                        claimed[cid] = order
                    local_troops.update(order.args.get('unit_ids', []))
                if local_troops & troop_claims:
                    raise InvalidPolicy('overlapping troop packages')
                troop_claims |= local_troops
        affected = {Lane.STRATEGY} if stage == 'strategy' else set(ctx.lane_results) - {Lane.STRATEGY, Lane.PERCEPTION, Lane.SYNTHESIS}
        replacements = {}
        for lane in affected:
            alts = grouped.get(lane, [])
            deployments = [a.features['deployment_plan'] for a in alts if a.features.get('deployment_plan')]
            if len(deployments) > 1:
                raise InvalidPolicy('multiple deployment plans in one lane require a multi-plan tactics adapter')
            features = deepcopy(alts[0].features) if len(alts) == 1 else {}
            if deployments:
                features['deployment_plan'] = deepcopy(deployments[0])
            merged = Alternative(orders=[o for a in alts for o in a.orders],
                                 plan='; '.join(a.plan or '' for a in alts) or 'policy hold', features=features)
            replacements[lane] = LaneResult(lane=lane, decider=f'research.{self.mode}',
                                            proposal=Proposal(alternatives=[merged]))
        ctx.lane_results.update(replacements)
        if adaptive_proposal is not None:
            ctx.features['adaptive_graph_proposal'] = adaptive_proposal
        if stage == 'strategy':
            alt = next(iter(grouped.values()))[0]
            route = alt.features.get('route')
            if route is not None:
                _, _, target = route.partition(':')
                ctx.features['trajectory'] = dict(turn=obs.turn, route=route, target=int(target) if target.isdigit() else None,
                                                 goal_provinces=alt.features.get('goals', []))
                ctx.lane_results[Lane.STRATEGY].stance = route
                store = ctx.features.get('beliefs')
                if store is not None:
                    from dominions.agent.lanes.strategy import TRAJECTORY
                    store.register(TRAJECTORY)
                    store.write('trajectory', [dict(turn=obs.turn, turn_seen=obs.turn,
                        confidence=1.0, basis=f'research policy {self.mode} selected {selected[0]}',
                        route=route, target=ctx.features['trajectory']['target'], score=alt.score,
                        trigger='research selection', goals=json.dumps(alt.features.get('goals', [])))])
        self.previous[stage] = {'turn': obs.turn, 'response': deepcopy(answer)}
        ctx.features.setdefault('research_policy', {})[stage] = dict(
            turn=obs.turn, mode=self.mode, selected=selected, graph_states=states,
            transcript=transcript,
            inference_trace=plain(deepcopy(getattr(self.infer, 'last_trace', {}))),
            inference_usage=plain(deepcopy(getattr(self.infer, 'last_usage', {}))),
            status='proposed; deterministic gates still apply')


class LinearGraphScorer:
    """Small local inference baseline; weights can be exported by a trainer.

    Features are alternative score/value/horizon or scalar `features.<name>`.
    Missing/non-numeric features contribute zero; invalid weights fail at load.
    Scores are only compared within a lane, never interpreted as probabilities.
    """
    needs_network = False

    def __init__(self, weights):
        if not isinstance(weights, dict) or any(type(v) not in (int, float) or not math.isfinite(v) for v in weights.values()):
            raise InvalidPolicy('finite weight mapping required')
        self.weights = dict(weights)

    def __call__(self, request):
        scores = {}
        for identity, alt in request['candidates'].items():
            score = 0.0
            for path, weight in self.weights.items():
                value = alt
                for part in path.split('.'):
                    value = value.get(part) if isinstance(value, dict) else None
                if type(value) in (int, float) and math.isfinite(value):
                    score += value * weight
            scores[identity] = score
        return {'turn': request['turn'], 'scores': scores}


def from_config(config):
    """Accept a Hydra-compatible mapping or a YAML file, without global Hydra state."""
    import os
    from pathlib import Path

    if isinstance(config, (str, Path)):
        import yaml
        with Path(config).open() as stream:
            config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise InvalidPolicy('policy config must be a mapping')
    config = dict(config)
    mode = config['mode']
    provider = config.get('provider', 'default')
    if provider not in ('default', 'jev_enriched_local'):
        raise InvalidPolicy(f'unknown inference provider {provider!r}')
    if provider == 'jev_enriched_local':
        from dominions.agent.jev_enrichment import JevDecisions, JevEvidenceComposer

        local = dict(config.get('local_model', {}))
        if not local.get('endpoint') or not local.get('model'):
            raise InvalidPolicy('Jev enrichment requires an explicit local_model endpoint and model')
        local_key_env = local.pop('api_key_env', None)
        if local_key_env:
            local['api_key'] = os.environ[local_key_env]
        jev = dict(config.get('jev', {}))
        key_env = jev.pop('api_key_env', 'OPENROUTER_API_KEY')
        try:
            key = os.environ[key_env]
        except KeyError as error:
            raise InvalidPolicy(f'Jev enrichment requires {key_env}') from error
        client = JevDecisions(
            key, endpoint=jev.pop('endpoint', 'https://openrouter.ai/api/alpha/decisions'),
            timeout=jev.pop('timeout', 30), retries=jev.pop('retries', 2))
        infer = JevEvidenceComposer(
            JSONModel(**local), client, model=jev.pop('model', 'typesafe/jev-1.13'),
            confidence_threshold=jev.pop('confidence_threshold', .8),
            workers=jev.pop('workers', 8),
            context_selection=jev.pop('context_selection', True),
            batch_size=jev.pop('batch_size', 8),
            batch_bytes=jev.pop('batch_bytes', 28 * 1024))
        if jev:
            raise InvalidPolicy(f'unknown Jev settings: {sorted(jev)}')
    elif mode == 'graph_selector':
        infer = LinearGraphScorer(config.get('weights', {'score': 1.0}))
    else:
        settings = dict(config.get('model', {}))
        if not settings.get('endpoint') or not settings.get('model'):
            raise InvalidPolicy('LLM modes require explicit endpoint and model')
        key_env = settings.pop('api_key_env', None)
        if key_env:
            settings['api_key'] = os.environ[key_env]
        infer = JSONModel(**settings)
    return ResearchPolicy(mode, infer, max_queries=config.get('max_queries', 4))
