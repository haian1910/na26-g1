"""Astra review v3 P0: a FINALIZED checks report with pass=false must never count as done (on resume or after exit).
In a temporary LP_OUT: write the report + a valid sidecar with matching args, then
  pass=false -> Stage.done() False; run() relaunches preflight (here forced to fail) -> False; required matrix flags it
  pass=true  -> Stage.done() True; run() returns True without relaunch
  wrong model name in a passing report -> not done"""
import json
import os
import sys
import tempfile

os.environ.update(LP_OUT=tempfile.mkdtemp(prefix="verdict_"), LP_SMOKE="1", LP_SMOKE_LIMIT="3", LP_CPU="1",
                  LP_JUDGE_BACKEND="fake", LP_TEST_FAIL="ouro26/checks")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import queue_run as q  # noqa: E402
from common import OUT, finalize, write_json, write_jsonl  # noqa: E402

inputs = [os.path.join(OUT, "prompts", f) for f in ("popqa.jsonl", "wildchat300.jsonl", "protoqa_scraped.jsonl")]
for p in inputs:
    write_jsonl(p, [{"x": 1}])
st = q.checks_stage("ouro26")
args = {"model": "ouro26", "device": "cpu", "no_bench": True}


def report(passed, model="ouro26"):
    write_json(st.outputs[0], {"model": model, "pass": passed})
    finalize(st.outputs[0], inputs, args)


ok = True
report(False)
r1, r2 = st.done(), q.run(st, None)
bad = q.required_matrix(["ouro26"], "")
ok &= (r1 is False) and (r2 is False) and ("ouro26/checks" in bad)
print(f"pass=false: done={r1} run={r2} required_matrix flags checks={'ouro26/checks' in bad}")
report(True)
r3, r4 = st.done(), q.run(st, None)
ok &= r3 is True and r4 is True
print(f"pass=true : done={r3} run={r4}")
report(True, model="ouro14")
r5 = st.done()
ok &= r5 is False
print(f"wrong model: done={r5}")
print("VERDICT OK" if ok else "VERDICT FAIL")
sys.exit(0 if ok else 1)
