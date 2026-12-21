"""Solver throughput, TTFT and TPOT. Judge traffic stays out of these numbers."""


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def solver_metrics(records):
    solver = [record for record in records if record.get("phase", "solver") == "solver"]
    submitted = [
        record["submit"] for record in solver if record.get("submit") is not None
    ]
    completed = [
        record["completed"] for record in solver if record.get("completed") is not None
    ]
    tokens = sum(
        record.get("output_tokens") or 0
        for record in solver
        if record.get("status") == "ok"
    )
    duration = max(completed) - min(submitted) if submitted and completed else None
    ttft = [
        record["first_token"] - record["submit"]
        for record in solver
        if record.get("first_token") is not None and record.get("submit") is not None
    ]
    tpot = []
    undefined = 0
    for record in solver:
        count = record.get("output_tokens")
        if record.get("status") != "ok" or count is None:
            continue
        if count <= 1 or record.get("first_token") is None:
            undefined += 1
            continue
        tpot.append((record["completed"] - record["first_token"]) / (count - 1))
    return {
        "solver_requests": len(solver),
        "output_tokens": tokens,
        "wall_seconds": duration,
        "throughput": (tokens / duration) if duration and duration > 0 else None,
        "ttft_mean": (sum(ttft) / len(ttft)) if ttft else None,
        "ttft_n": len(ttft),
        "ttft_p95": percentile(ttft, 0.95),
        "tpot_mean": (sum(tpot) / len(tpot)) if tpot else None,
        "tpot_n": len(tpot),
        "tpot_undefined": undefined,
        "tpot_p95": percentile(tpot, 0.95),
    }
