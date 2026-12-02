"""Task-stream experiments and ablation runner."""


def scripted_prediction_payload(request, make_payload):
    """Explicit joint support for synthetic fixtures; no extra model calls."""
    from or_harness.world_model.strategy_prediction import candidate_request_projection
    if request.get("prediction_protocol") != "wm-so-joint/1":
        return make_payload(request)
    return {"predictions": [{"candidate_id": row["candidate_id"],
        "candidate_digest": row["candidate_digest"],
        **make_payload(candidate_request_projection(request, row["candidate_id"]))}
        for row in request["candidates"]]}
