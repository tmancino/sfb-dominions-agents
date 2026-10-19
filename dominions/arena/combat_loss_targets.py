"""Separate observed attrition targets; no inferred prices or automatic promotion."""

from math import isfinite


def build(deployment, casualties, loss_costs=None):
    """Costs are explicit marginal losses per instance, not raw recruitment prices.

    The caller must allocate linked rider/mount costs without double counting.
    Unknown labels and costs remain unknown; generated PD is not in deployment.
    """
    units = deployment["units"]
    keys = [(u["nation"], u["instance_id"]) for u in units]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate deployed identity")
    labels = {}
    for label in casualties["units"]:
        key = (label["nation"], label["instance_id"])
        if key in labels:
            raise ValueError("duplicate casualty identity")
        labels[key] = label
    groups = {
        k: {"total": 0, "dead": 0, "unknown": 0} for k in ("soldiers", "commanders", "mounts")
    }
    by_type = {}
    cost = 0.0
    cost_known = True
    unknown_cost = 0.0
    bounds_known = True
    for unit, key in zip(units, keys, strict=True):
        if type(unit.get("is_mount")) is not bool or type(unit.get("is_commander")) is not bool:
            raise ValueError("explicit participant categories required")
        category = (
            "mounts" if unit["is_mount"] else "commanders" if unit["is_commander"] else "soldiers"
        )
        group = groups[category]
        group["total"] += 1
        typed = by_type.setdefault((category, unit["type_id"]),
                                   {"total": 0, "dead": 0, "unknown": 0})
        typed["total"] += 1
        label = labels.get(key)
        known = (
            label is not None
            and label.get("type_id") == unit["type_id"]
            and label.get("label_mask") is True
            and not label.get("conflict")
            and label.get("status") in {"dead", "survived"}
        )
        if not known:
            group["unknown"] += 1
            typed["unknown"] += 1
            cost_known = False
            price = (loss_costs or {}).get(key)
            if type(price) not in (int, float) or not isfinite(price) or price < 0:
                bounds_known = False
            else:
                unknown_cost += price
        elif label["status"] == "dead":
            group["dead"] += 1
            typed["dead"] += 1
            price = (loss_costs or {}).get(key)
            if type(price) not in (int, float) or not isfinite(price) or price < 0:
                cost_known = False
                bounds_known = False
            else:
                cost += price
    for group in [*groups.values(), *by_type.values()]:
        # Identification bounds, not confidence intervals: unresolved identities
        # may all survive or all die. Never impute them to either outcome.
        group["death_count_bounds"] = [group["dead"], group["dead"] + group["unknown"]]
        group["death_fraction_bounds"] = (
            [n / group["total"] for n in group["death_count_bounds"]]
            if group["total"] else None
        )
        group["death_fraction"] = (
            group["dead"] / group["total"] if group["total"] and not group["unknown"] else None
        )
    return {
        "schema": "combat_loss_targets_v1",
        "groups": groups,
        "by_type": [dict(category=category, type_id=type_id, **counts)
                    for (category, type_id), counts in sorted(by_type.items())],
        "loss_cost": cost if cost_known else None,
        "loss_cost_bounds": [cost, cost + unknown_cost] if bounds_known else None,
        "training_ready": False,
    }
