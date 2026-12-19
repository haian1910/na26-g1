"""Joint extension barrier (Astra review v2 P0.1): two lanes arrive at different simulated times; the barrier action
must decide ONCE from the maximum remaining cost at ONE timestamp (the last arrival).
  case 1: lane 0 at 16 h needs 2 h, lane 1 at 18.5 h needs 0.25 h -> 18.5 + 2 > 19 -> NO for both
  case 2: both need 0.25 h, same arrivals                        -> 18.5 + 0.25 <= 19 -> YES for both
  case 3: one lane not eligible (base block missing)              -> NO for both
  case 4: both already complete, arrivals after the stop time     -> YES (nothing to run)"""
import os
import sys
import tempfile
import threading
import time

os.environ["LP_OUT"] = tempfile.mkdtemp(prefix="gate_")
os.environ["LP_STOP_H"] = "19"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import queue_run as q  # noqa: E402

CLOCK = [0.0]
q.elapsed_h = lambda: CLOCK[0]
q.STOP_AT = time.time() + 3600  # real-time bound for the barrier wait only


def trial(v0, t0, v1, t1):
    q.VOTES.clear()
    q._AT_BARRIER.clear()
    q.EXT_BARRIER = threading.Barrier(2, action=q._barrier_action)
    out = {}
    CLOCK[0] = t0
    th = threading.Thread(target=lambda: out.__setitem__(0, q.vote_and_wait(0, v0)))
    th.start()
    time.sleep(0.3)  # lane 0 waits at the barrier while the clock moves on
    CLOCK[0] = t1
    out[1] = q.vote_and_wait(1, v1)
    th.join()
    return out


H = 3600.0
cases = [
    ("stale early vote", {"eligible": True, "done": False, "need": 2 * H}, 16, {"eligible": True, "done": False, "need": .25 * H}, 18.5, False),
    ("both fit", {"eligible": True, "done": False, "need": .25 * H}, 16, {"eligible": True, "done": False, "need": .25 * H}, 18.5, True),
    ("one ineligible", {"eligible": False, "done": False, "need": .1 * H}, 1, {"eligible": True, "done": False, "need": .1 * H}, 2, False),
    ("both complete late", {"eligible": True, "done": True, "need": 0}, 19.4, {"eligible": True, "done": True, "need": 0}, 19.6, True),
]
ok = True
for name, v0, t0, v1, t1, want in cases:
    got = trial(v0, t0, v1, t1)
    good = got[0] == got[1] == want
    ok &= good
    print(f"{name:20s} decisions {got[0]}, {got[1]} (want {want}) -> {'OK' if good else 'FAIL'}")
print("GATE OK" if ok else "GATE FAIL")
sys.exit(0 if ok else 1)
