"""Write $G1_OUT/summary.json (same statistics as analyze.py) so progress is visible on HF."""
import os
from analyze import compute
from common import OUT, write_json
r = compute(OUT, int(os.environ.get("G1_SMOKE_LIMIT", 0)) if os.environ.get("G1_SMOKE") else 0)
write_json(os.path.join(OUT, "summary.json"), r)
print("summary:", {k: r[k] for k in ("n_prompts", "D_mean", "D_ci95", "decision_rule_outcome") if k in r})
