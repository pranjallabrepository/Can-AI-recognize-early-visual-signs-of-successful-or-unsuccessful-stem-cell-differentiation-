"""Mode 1 (Fail-Fast Triage), Mode 2 (In-Run Adaptive CHIR99021 Rescue), and COGS simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass
class OperationalDecision:
    well_id: str
    setting: Literal["rd_screen", "autologous_gmp"]
    mode: Literal["mode1_triage", "mode2_adaptive_rescue", "continue_nominal"]
    action: str
    failure_probability: float
    under_caudalized_prob: float
    optimal_prob: float
    over_caudalized_prob: float
    recommended_chir_boost_delta_um: float
    recommended_fgf18_shift_days: float
    rationale: str

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_operational_policy(
    well_id: str,
    competence_prob: float,
    tier2_probs: tuple[float, float, float],
    setting: Literal["rd_screen", "autologous_gmp"] = "autologous_gmp",
    rd_failure_threshold: float = 0.50,
    gmp_failure_threshold: float = 0.85,
) -> OperationalDecision:
    """Map calibrated model trajectory probabilities into bounded closed-loop actions.

    Enforces the operational specificity asymmetry between high-throughput R&D screening
    (discarding poor lines early to reclaim incubator well-days) and n=1 autologous GMP
    manufacturing (triggering confirmatory FACS / chemical rescue instead of blind discard).
    """
    p_fail = float(max(0.0, min(1.0, 1.0 - competence_prob)))
    p_under, p_opt, p_over = [float(x) for x in tier2_probs]

    if setting == "rd_screen" and p_fail >= rd_failure_threshold:
        return OperationalDecision(
            well_id=well_id,
            setting=setting,
            mode="mode1_triage",
            action="TERMINATE_EARLY_RND_TRIAGE",
            failure_probability=p_fail,
            under_caudalized_prob=p_under,
            optimal_prob=p_opt,
            over_caudalized_prob=p_over,
            recommended_chir_boost_delta_um=0.0,
            recommended_fgf18_shift_days=0.0,
            rationale=(
                f"Predicted neuralization failure probability {p_fail:.2f} >= R&D threshold "
                f"{rd_failure_threshold:.2f}; terminate before Day 16 maturation cytokines."
            ),
        )

    if setting == "autologous_gmp" and p_fail >= gmp_failure_threshold:
        return OperationalDecision(
            well_id=well_id,
            setting=setting,
            mode="mode1_triage",
            action="CONFIRMATORY_APCDD1_FACS_AND_RESCUE_REVIEW",
            failure_probability=p_fail,
            under_caudalized_prob=p_under,
            optimal_prob=p_opt,
            over_caudalized_prob=p_over,
            recommended_chir_boost_delta_um=0.0,
            recommended_fgf18_shift_days=0.0,
            rationale=(
                f"High-specificity GMP drift alert (p_fail={p_fail:.2f} >= {gmp_failure_threshold:.2f}); "
                "escalate for Quality Unit review and confirmatory APCDD1/EN1 check rather than blind discard."
            ),
        )

    # Mode 2: Bounded adaptive CHIR99021 / FGF18+IWP2 chemical rescue (Days 2-6 signal)
    if p_under > max(p_opt, p_over) and p_under >= 0.45:
        # Under-caudalized rostral STN drift: bounded increase of Day 4-9 CHIR99021 boost (+0.5 to +1.5 uM)
        delta_chir = round(min(1.5, 0.5 + 1.5 * (p_under - 0.45)), 2)
        return OperationalDecision(
            well_id=well_id,
            setting=setting,
            mode="mode2_adaptive_rescue",
            action="INCREASE_CHIR99021_BOOST",
            failure_probability=p_fail,
            under_caudalized_prob=p_under,
            optimal_prob=p_opt,
            over_caudalized_prob=p_over,
            recommended_chir_boost_delta_um=delta_chir,
            recommended_fgf18_shift_days=0.0,
            rationale=(
                f"Under-caudalized rostral drift detected (p_under={p_under:.2f}); recommend bounded "
                f"+{delta_chir:.2f} uM CHIR99021 Days 4-9 boost adjustment."
            ),
        )

    if p_over > max(p_opt, p_under) and p_over >= 0.45:
        # Over-caudalized hindbrain TPH2+ risk: step down CHIR boost and advance FGF18 + IWP2 onset
        delta_chir = round(-min(1.5, 0.5 + 1.5 * (p_over - 0.45)), 2)
        fgf18_shift = -1.5
        return OperationalDecision(
            well_id=well_id,
            setting=setting,
            mode="mode2_adaptive_rescue",
            action="ATTENUATE_CHIR_AND_ADVANCE_FGF18_IWP2",
            failure_probability=p_fail,
            under_caudalized_prob=p_under,
            optimal_prob=p_opt,
            over_caudalized_prob=p_over,
            recommended_chir_boost_delta_um=delta_chir,
            recommended_fgf18_shift_days=fgf18_shift,
            rationale=(
                f"Over-caudalized trajectory detected (p_over={p_over:.2f}); recommend {delta_chir:.2f} uM "
                f"CHIR99021 adjustment and advancing FGF18 + IWP2 neurogenesis switch by {abs(fgf18_shift):.1f} days."
            ),
        )

    return OperationalDecision(
        well_id=well_id,
        setting=setting,
        mode="continue_nominal",
        action="CONTINUE_NOMINAL_PROTOCOL",
        failure_probability=p_fail,
        under_caudalized_prob=p_under,
        optimal_prob=p_opt,
        over_caudalized_prob=p_over,
        recommended_chir_boost_delta_um=0.0,
        recommended_fgf18_shift_days=0.0,
        rationale=f"Trajectory nominal (p_optimal={p_opt:.2f}, p_fail={p_fail:.2f}).",
    )


def simulate_operational_economics(
    base_batch_cost_usd: float = 120_000.0,
    baseline_fail_rate: float = 0.12,
    post_day10_cost_fraction: float = 0.65,
    passive_triage_sensitivity: float = 0.80,
    rescued_fail_rate: float = 0.04,
) -> dict[str, float]:
    """Compute first-principles autologous GMP COGS savings under passive triage and active rescue."""
    cogs_base = base_batch_cost_usd / (1.0 - baseline_fail_rate)
    avoided_frac = passive_triage_sensitivity * post_day10_cost_fraction
    cogs_triage = base_batch_cost_usd * (
        1.0 + (1.0 - avoided_frac) * (baseline_fail_rate / (1.0 - baseline_fail_rate))
    )
    cogs_rescue = base_batch_cost_usd / (1.0 - rescued_fail_rate)
    return {
        "cogs_baseline_usd": round(cogs_base, 2),
        "cogs_passive_triage_usd": round(cogs_triage, 2),
        "savings_passive_triage_usd": round(cogs_base - cogs_triage, 2),
        "cogs_active_rescue_usd": round(cogs_rescue, 2),
        "savings_active_rescue_usd": round(cogs_base - cogs_rescue, 2),
    }
