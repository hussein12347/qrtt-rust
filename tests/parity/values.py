"""Exact comparison of JSON values: no tolerance, key order ignored."""


def leaves(a, b, path="", out=None):
    """Every (path, python value, rust value) that differs. Empty or null keys may be left out."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a.keys() | b.keys():
            if k == "recovery_time_seconds":  # wall-clock time
                continue
            if k in a and k in b:
                leaves(a[k], b[k], f"{path}/{k}", out)
            elif (a if k in a else b)[k] not in (None, False, []):
                out.append((f"{path}/{k}", a.get(k, "<missing>"), b.get(k, "<missing>")))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path + "#len", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            leaves(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append((path, a, b))
    return out
