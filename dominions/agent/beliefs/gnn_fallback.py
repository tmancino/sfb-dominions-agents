"""Experimental independent-army hypotheses evaluated by a pinned combat GNN."""
import hashlib
import json
import math
import sqlite3
from pathlib import Path

from dominions.arena.gnn_inference import Ensemble
from dominions.arena.live_graph_features import Encoder


def persist_assessment(destination, assessment, *, detail="full"):
    """Keep full training inputs on disk and a verifiable reference in live traces.

    Dense node features can be megabytes per hypothetical army. Repeating them
    in every ritual option and diary is unnecessary; the original assessment
    artifact remains complete in full mode. Summary mode retains model outputs
    and lineage but explicitly records that training inputs were discarded.
    """
    if detail not in {"full", "summary"}:
        raise ValueError("evidence detail must be full or summary")
    if detail == "summary":
        summary = {key: value for key, value in assessment.items()
                   if key not in {"feature_nodes", "input_scenario", "feature_nodes_ref"}}
        summary["retention"] = {"detail": "summary",
                                "feature_node_count": len(assessment.get("feature_nodes", [])),
                                "training_inputs_retained": False}
        Path(destination).write_text(json.dumps(summary, sort_keys=True, allow_nan=False))
        return summary
    payload = json.dumps(assessment, sort_keys=True, allow_nan=False).encode()
    destination = Path(destination)
    destination.write_bytes(payload)
    summary = {key: value for key, value in assessment.items() if key != 'feature_nodes'}
    if 'feature_nodes' in assessment:
        summary['feature_nodes_ref'] = {
            'path': str(destination.resolve()), 'sha256': hashlib.sha256(payload).hexdigest(),
            'field': 'feature_nodes', 'count': len(assessment['feature_nodes']),
        }
    return summary


def display_name_ambiguities(counts, names):
    """Possible same-name IDs, not inferred mixture weights or extra troops."""
    groups = {}
    for tid, name in names.items():
        if name:
            groups.setdefault(name, []).append(int(tid))
    return {int(tid): {"display_name": names[int(tid)],
                       "reported_count": count,
                       "candidate_type_ids": sorted(groups[names[int(tid)]])}
            for tid, count in counts.items()
            if int(tid) in names and len(groups.get(names[int(tid)], [])) > 1}


def apply_display_name_mixtures(counts, names, mixtures):
    """Allocate a grouped report count once; no commanders or extra soldiers."""
    result = {}
    for tid, count in counts.items():
        weights = mixtures.get(names.get(tid))
        if weights is None:
            result[tid] = result.get(tid, 0) + count
            continue
        weights = {int(k): float(v) for k, v in weights.items()}
        if (not weights or any(not math.isfinite(v) or v < 0 for v in weights.values())
                or not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-6)
                or any(names.get(k) != names.get(tid) for k in weights)):
            raise ValueError('invalid display-name mixture')
        for variant, fraction in weights.items():
            result[variant] = result.get(variant, 0) + count * fraction
    return result


def soldier_loss_values(army, prices, share):
    """Summary soldier fraction applies to living riders/foot troops, not mounts.

    Native witness: 50 soldiers plus seven separate mounts produced a 50-soldier
    summary in /tmp/astra-clockwork-roi-native-20260911/control-stage2/returned.trn.
    Mounts remain combat feature nodes; mounted troop recruitment prices already
    represent their package. Commander losses remain outside this soldier quote.
    """
    soldiers = [u for u in army if u.get('current_hp', 0) > 0
                and not u.get('is_commander') and not u.get('is_mount')]
    gold = sum(prices.get(u['type_id'], 0) for u in soldiers)
    return share * len(soldiers), share * gold, gold


class Fallback:
    def __init__(self, config, gamedata):
        settings = json.loads(Path(config).read_text())
        self.model = Ensemble([(x['path'], x['sha256']) for x in settings['checkpoints']])
        self.encoder = Encoder(gamedata, settings['reference_database'])
        source_root = Path(__file__).resolve().parents[2]
        sources = [Path(__file__).resolve(),
                   *sorted((source_root / 'arena').glob('*.py')),
                   source_root / 'agent/beliefs/unit_capabilities.py',
                   source_root / 'agent/beliefs/mount_hypothesis.py']
        self.lineage = {
            'source_sha256': {str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sources},
            'gamedata_sha256': hashlib.sha256(Path(gamedata).read_bytes()).hexdigest(),
            'reference_sha256': hashlib.sha256(Path(settings['reference_database']).read_bytes()).hexdigest(),
        }
        with sqlite3.connect(gamedata) as db:
            self.hp = {int(t): float(h) for t, h in db.execute('SELECT id,hp FROM BaseU') if h}
            self.names = {int(t): n for t, n in db.execute('SELECT id,name FROM BaseU')}
        self.nominal_mounts = settings.get('experimental_nominal_mounts', False)
        if type(self.nominal_mounts) is not bool:
            raise ValueError('experimental_nominal_mounts must be boolean')
        self.lineage['experimental_nominal_mounts'] = self.nominal_mounts
        self.gamedata = gamedata
        self.display_name_mixtures = settings.get('experimental_display_name_mixtures', {})
        self.lineage['experimental_display_name_mixtures'] = self.display_name_mixtures
        self.last_assessment = None
        self.evidence_detail = settings.get('evidence_detail', 'full')
        if self.evidence_detail not in {'full', 'summary'}:
            raise ValueError('evidence_detail must be full or summary')
        self.evidence_dir = Path(settings.get('evidence_directory', Path(config).parent / 'gnn-evidence'))
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self._cache = {}
        self._cache_turn = None

    def defensive_scenario(self, attackers, defenders, province_defense, *, turn, assumptions, environment=None, battle_province=None):
        """Conditional battle forecast, not the probability an enemy will attack.

        Callers supply current, explicit combatants, with generated PD separate
        from standing troops. Unknown enemy roles remain unknown. No teacher
        state is read and no movement is authorized by this research interface.
        """
        self.last_assessment = None
        attackers, defenders, province_defense = map(list, (attackers, defenders, province_defense))
        if type(turn) is not int or turn < 0 or any(
                u.get('turn') != turn for u in attackers + defenders + province_defense):
            raise ValueError('all combatants must describe the current turn')
        if not attackers or not defenders + province_defense:
            raise ValueError('both combat sides require explicit combatants')
        for side in (attackers, defenders + province_defense):
            ids = [u['instance_id'] for u in side]
            if len(ids) != len(set(ids)):
                raise ValueError('duplicate combatant within battle side')
        payload = dict(turn=turn, attackers=attackers, defenders=defenders,
                       province_defense=province_defense, assumptions=list(assumptions),
                       environment=environment, battle_province=battle_province,
                       runtime_lineage=self.lineage)
        nodes = [self.encoder.node(u, side=side, turn=turn,
                                  vocabulary=self.model.feature_names, generated_pd=pd,
                                  environment=environment, battle_province=battle_province)
                 for side, pd, army in ((0, False, attackers), (1, False, defenders),
                                       (1, True, province_defense)) for u in army]
        result = self.model.predict(nodes, turn=turn)
        result.update(defender_win=1 - result['estimates']['attacker_win'],
                      assumptions=payload['assumptions'], feature_nodes=nodes,
                      input_scenario=payload,
                      scope='conditional on this battle occurring; not attack intent')
        key = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
        result['assessment_sha256'] = key
        self.last_assessment = persist_assessment(
            self.evidence_dir / f'defense-{turn:04d}-{key}.json', result, detail=self.evidence_detail)
        return self.last_assessment

    def independent(self, army, turn, belief, prices):
        if self._cache_turn != turn:
            self._cache.clear()
            self._cache_turn = turn
        payload = dict(turn=turn, army=army, belief=belief, prices=prices, runtime_lineage=self.lineage,
                       checkpoints=[m["sha256"] for m in self.model.members])
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        if key in self._cache:
            estimate, self.last_assessment = self._cache[key]
            return estimate
        self.last_assessment = None
        lines = json.loads(belief['lines'])
        if not lines or any(not str(k).isdigit() for k in lines):
            return None
        counts = {int(k): float(v) for k, v in lines.items()}
        reported_counts = dict(counts)
        mixture_applied = False
        mixtures = getattr(self, 'display_name_mixtures', {})
        # Nation estimates and explicit teacher rosters use exact IDs instead.
        if mixtures and str(belief.get('basis', '')).startswith('garrison@'):
            counts = apply_display_name_mixtures(counts, self.names, mixtures)
            mixture_applied = counts != reported_counts
        total = float(belief['est_total'])
        if not math.isfinite(total) or total <= 0 or sum(counts.values()) <= 0:
            return None
        # The two reported lines are a mixture hypothesis for unobserved troops.
        desired = max(1, math.ceil(total))
        weights = {t: n / sum(counts.values()) * desired for t, n in counts.items()}
        sizes = {t: math.floor(n) for t, n in weights.items()}
        for t in sorted(weights, key=lambda t: (-(weights[t] - sizes[t]), t))[:desired-sum(sizes.values())]:
            sizes[t] += 1
        environment = belief.get('battle_environment')
        battle_province = belief.get('province')
        nodes = []
        for u in army:
            if u.get('current_hp', 0) > 0:
                nodes.append(self.encoder.node({**u, 'turn': turn}, side=0, turn=turn,
                                               vocabulary=self.model.feature_names,
                                                environment=environment, battle_province=battle_province))
        enemies = []
        for tid, n in sizes.items():
            for index in range(n):
                pd_n = (belief.get('pd_type_counts') or {}).get(tid, 0)
                pd_cmds = (belief.get('pd_commander_counts') or {}).get(tid, 0)
                generated = index < pd_n + pd_cmds
                enemy = dict(instance_id=len(nodes) + len(enemies), type_id=tid, turn=turn,
                             current_hp=self.hp[tid], full_hp=self.hp[tid])
                standing_cmds = ((belief.get('standing_commander_counts') or {}).get(tid, 0)
                                 + (belief.get('generated_fort_commander_counts') or {}).get(tid, 0))
                if generated:
                    enemy['is_commander'] = index < pd_cmds
                elif standing_cmds:
                    enemy['is_commander'] = index - pd_n - pd_cmds < standing_cmds
                enemy['generated_pd'] = generated
                enemies.append(enemy)
        mount_hypothesis = None
        if getattr(self, 'nominal_mounts', False):
            from dominions.agent.beliefs.mount_hypothesis import expand_nominal_mount_hypothesis

            mount_hypothesis = expand_nominal_mount_hypothesis(enemies, self.gamedata)
            enemies = mount_hypothesis['units']
            by_id = {u['instance_id']: u for u in enemies}
            for enemy in enemies:
                if enemy.get('nominal_mount'):
                    enemy['generated_pd'] = by_id[enemy['rider_iid']].get('generated_pd', False)
        for enemy in enemies:
            nodes.append(self.encoder.node(enemy, side=1, turn=turn,
                                           generated_pd=enemy.get('generated_pd', False),
                                           vocabulary=self.model.feature_names,
                                           environment=environment, battle_province=battle_province))
        result = self.model.predict(nodes, turn=turn)
        estimate = result['estimates']
        share = estimate['attacker_soldier_losses']
        self.last_assessment = dict(result, enemy_type_counts=sizes,
                                    assumptions=['reported types extrapolated to estimated total',
                                                 'enemy full base HP; unknown commander roles, items and scripts'],
                                    input_army=army, input_belief=belief,
                                    nominal_mount_hypothesis=mount_hypothesis)
        # Native garrison records aggregate counts by display name. A type ID
        # in that record is a representative, not proof of a homogeneous army.
        ambiguities = display_name_ambiguities(reported_counts, getattr(self, 'names', {}))
        self.last_assessment['display_name_ambiguities'] = ambiguities
        self.last_assessment['composition_scope'] = 'conditional point hypothesis; not a resolved enemy roster'
        self.last_assessment['experimental_mixture_applied'] = mixture_applied
        if mixture_applied:
            self.last_assessment['assumptions'].append('experimental learned display-name mixture; residual uncertainty uncalibrated')
        elif ambiguities:
            self.last_assessment['assumptions'].append(
                'same-name unit variants unresolved; representative ID used without calibrated mixture weights')
        values = (estimate['attacker_win'], *soldier_loss_values(army, prices, share))
        self.last_assessment['loss_scope'] = 'native soldier denominator; excludes separate mounts and commanders'
        self.last_assessment['runtime_lineage'] = self.lineage
        self.last_assessment['input_sha256'] = key
        self.last_assessment['feature_nodes'] = nodes
        destination = self.evidence_dir / f'turn-{turn:04d}-{key}.json'
        self.last_assessment = persist_assessment(destination, self.last_assessment, detail=self.evidence_detail)
        self._cache[key] = values, self.last_assessment
        return values
