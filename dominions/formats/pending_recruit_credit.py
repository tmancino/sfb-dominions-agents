"""Experimental matching of a carried commander to its prior queue cost."""

from dominions.formats import province_orders as p
from dominions.formats.recruitment_progress import read


def credit(orders, trn, province, marker=None):
    """Credit only the same first commander with measured carried progress.

    Accounting primitive for the measured first carried commander only.
    No cancellation refund or unstarted queue credit is inferred. Native tests
    must establish treasury acceptance before this affects submitted orders.
    """
    import struct

    before = read(trn, province, marker)
    after = read(orders, province, marker)
    if (before['carried_commander_points'] != 1
            or after['carried_commander_points'] != 1
            or not before['commander_types'] or not after['commander_types']
            or before['commander_types'][0] != after['commander_types'][0]):
        return 0

    def first_cost(data):
        anchor = p._locate_recruit_queue(data, province, marker)
        nc, nt = p.read_recruit_queue_depth(data, province, marker)
        start = p._recruit_ids_start(data, anchor)
        return struct.unpack_from('<H', data, start + 2 * (nc + nt))[0]

    old_cost, new_cost = first_cost(trn), first_cost(orders)
    return old_cost if old_cost == new_cost else 0


def verified_credit(orders, trn, province, nation_id, marker=None):
    """Require current matching native sources and ownership before queue matching.

    Limited to the Ulm/native-build evidence used in the credit experiments.
    Invalid source structure raises; mismatched or unsupported identity yields
    no credit. Unsupported cases retain their full charge in treasury reconciliation.
    """
    from dominions.formats import decode_2h as d
    from dominions.formats.trn_provinces import read_provinces

    a, b = d.read_header(orders), d.read_header(trn)
    if (nation_id != 60 or not a.known_build or not b.known_build
            or a.game_id is None or a.game_id != b.game_id or a.turn != b.turn):
        return 0
    sites = [r for r in read_provinces(trn) if r.province_id == province]
    if len(sites) != 1 or sites[0].owner != nation_id:
        return 0
    return credit(orders, trn, province, marker)
