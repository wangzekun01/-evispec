from __future__ import annotations


def guard_decision(
    base_objective: dict,
    recovered_objective: dict | None,
    *,
    tau_h: float,
    gamma_h: float,
    recovered_available: bool,
    disabled: bool = False,
) -> dict:
    if disabled:
        return {"decision": "keep_base", "accepted": False, "reason": "guard_disabled"}
    if not recovered_available or recovered_objective is None:
        return {"decision": "keep_base", "accepted": False, "reason": "recovered_unavailable"}
    base_j = float(base_objective.get("J_H", 0.0))
    rec_j = float(recovered_objective.get("J_H", 0.0))
    rec_m = float(recovered_objective.get("M_H", 0.0))
    if rec_j > base_j + tau_h and rec_m >= gamma_h:
        return {"decision": "accept_recovered", "accepted": True, "reason": "margin_and_support_met", "margin": rec_j - base_j, "support": rec_m}
    if rec_j <= base_j + tau_h:
        reason = "insufficient_margin"
    else:
        reason = "insufficient_support"
    return {"decision": "keep_base", "accepted": False, "reason": reason, "margin": rec_j - base_j, "support": rec_m}
