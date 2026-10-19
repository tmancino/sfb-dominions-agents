"""Resolve observed mount membership through selected riders, not horse squad IDs."""


def with_ridden_mounts(selected, available):
    riders={u['instance_id']:u for u in selected if not u.get('is_mount')}
    mounts=[u for u in available if u.get('is_mount') and u.get('rider_iid') in riders
            and u.get('province')==riders[u['rider_iid']].get('province')
            and u.get('nation')==riders[u['rider_iid']].get('nation')]
    return list(riders.values())+mounts
