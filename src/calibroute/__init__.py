"""CalibRoute: uncertainty-aware evaluation and decision control."""

from .bounds import clopper_pearson_lower, clopper_pearson_upper
from .comparison import compare_policies
from .conformal import conformal_sets
from .costs import ActionCosts
from .metrics import audit_records
from .models import Action, Decision, PredictionRecord
from .monitor import monitor_outcomes
from .policy import GatePolicy, InfeasiblePolicyError, fit_policy, route_batch
from .shift import calibrate_js_threshold, confidence_histogram, js_divergence
from .stopping import (
    StoppingPolicy,
    Trajectory,
    check_stopping_policy,
    fit_stopping_policy,
)
from .validation import validate_policy

__all__ = [
    "Action",
    "ActionCosts",
    "Decision",
    "GatePolicy",
    "InfeasiblePolicyError",
    "PredictionRecord",
    "StoppingPolicy",
    "Trajectory",
    "audit_records",
    "calibrate_js_threshold",
    "check_stopping_policy",
    "clopper_pearson_lower",
    "clopper_pearson_upper",
    "compare_policies",
    "confidence_histogram",
    "conformal_sets",
    "fit_policy",
    "fit_stopping_policy",
    "js_divergence",
    "monitor_outcomes",
    "route_batch",
    "validate_policy",
]

__version__ = "0.12.0"
