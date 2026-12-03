"""MSCACHE harness: scenario specs, phase records, cost, and the driver against a fake Runpod."""
import json
import threading

import pytest

from mscache import cost, phases, spec
from mscache.api import LiveClient
from mscache.driver import Driver, ScenarioResult

T0 = 1_700_000_000.0


# ------------------------------------------------------------------ spec
def test_s2_arm_is_seed_then_repeats_of_teardown_gap_redeploy():
    sc = spec.s2(dc="CA-MTL-1", gpu="a40", model="m/a", gap_s=600, repeats=3)
    kinds = [type(s).__name__ for s in sc.steps]
    # a fresh endpoint per redeploy: ai-api resumes a stopped worker (same pod, same machine) before placing a new one
    assert kinds == ["Deploy"] + ["Teardown", "Recreate", "Idle", "Deploy"] * 3
    deploys = [s for s in sc.steps if isinstance(s, spec.Deploy)]
    assert deploys[0].role == "seed" and all(d.role == "measure" for d in deploys[1:])
    assert all(d.hold_s == spec.READY_HOLD_S for d in deploys)   # copy fully on disk before teardown
    assert [s.seconds for s in sc.steps if isinstance(s, spec.Idle)] == [600] * 3
    assert sc.sid == "S2" and sc.arm == "gap600"


def test_s9_keeps_workers_max_and_waits_for_idle_scale_down():
    sc = spec.s9(dc="CA-MTL-1", gpu="a40", model="m/b", repeats=3)
    kinds = [type(s).__name__ for s in sc.steps]
    assert kinds == ["Deploy"] + ["AwaitScaleDown", "Idle", "Deploy"] * 3
    deploys = [s for s in sc.steps if isinstance(s, spec.Deploy)]
    assert deploys[0].scale_up and not any(d.scale_up for d in deploys[1:])


def test_scenario_rejects_unknown_gpu_and_bad_repo():
    with pytest.raises(ValueError, match="gpu"):
        spec.s9(dc="CA-MTL-1", gpu="tpu", model="m/b")
    with pytest.raises(ValueError, match="repo"):
        spec.s9(dc="CA-MTL-1", gpu="a40", model="not a repo")


def test_endpoint_name_is_prefixed_and_short():
    sc = spec.s2(dc="CA-MTL-1", gpu="a40", model="m/a", gap_s=60)
    name = sc.endpoint_name("r1121a")
    assert name.startswith(spec.NAME_PREFIX) and "camtl1" in name and len(name) <= 60
    assert sc.endpoint_name("r1121a", 2).endswith("-2") and sc.endpoint_name("r1121a", 2) != name


# ---------------------------------------------------------------- phases
def _pod(created=T0 + 1, started=T0 + 23, machine="7c66abc", pid="pod1"):
    return {"id": pid, "machineId": machine, "desiredStatus": "RUNNING",
            "createdAt": phases.iso(created), "lastStartedAt": phases.iso(started),
            "machine": {"gpuDisplayName": "A40", "location": "CA-MTL-1"}}


def _output(container_start=T0 + 25, handler_start=T0 + 45, now=T0 + 46):
    return {"now": now, "container_age_s": now - container_start, "handler_age_s": now - handler_start,
            "snapshot": "/runpod-volume/huggingface-cache/hub/models--m--a/snapshots/abc123",
            "n_files": 10, "staged_bytes": 27_000_000_000, "first_job_on_worker": True}


def test_load_record_has_joinable_utc_phases_and_offsets():
    rec = phases.load_record(submitted=T0, status={"status": "COMPLETED", "delayTime": 46000, "executionTime": 121000,
                                                   "workerId": "pod1", "output": _output()},
                             pod=_pod(), done_seen=T0 + 170)
    assert rec["pod_id"] == "pod1" and rec["machine_id"] == "7c66abc" and rec["revision"] == "abc123"
    assert rec["staged_bytes"] == 27_000_000_000
    assert rec["phases_utc"]["submit"].endswith("Z") and rec["phases_utc"]["container_start"].endswith("Z")
    assert rec["offsets_s"] == {"pod_created": 1.0, "pod_last_started": 23.0, "container_start": 25.0,
                                "handler_ready": 45.0, "job_start": 46.0, "job_done_seen": 170.0}
    assert rec["staging_s"] == 24.0          # pod created -> container start
    assert rec["outcome"] == "unclear"       # 24 s fits a cached load and a fast pull alike


@pytest.mark.parametrize("staging,want", [(4, "cached"), (24, "unclear"), (58, "unclear"), (139, "pull")])
def test_outcome_estimate_from_staging(staging, want):
    out = _output(container_start=T0 + 1 + staging, handler_start=T0 + 2 + staging, now=T0 + 3 + staging)
    rec = phases.load_record(submitted=T0, status={"status": "COMPLETED", "workerId": "pod1", "output": out},
                             pod=_pod(), done_seen=T0 + 200)
    assert rec["outcome"] == want


def test_ai_api_floor_wait_is_flagged_so_cache_numbers_exclude_it():
    # aj82koxw08zcbp, 11-22: pod created at +0.8 s, container at +49.7 s, no transfer (local copy)
    rec = phases.load_record(submitted=T0, status={"status": "COMPLETED", "output": _output(
        container_start=T0 + 49.7, handler_start=T0 + 71, now=T0 + 72)}, pod=_pod(created=T0 + 0.8), done_seen=T0 + 200)
    assert rec["outcome"] == "unclear" and rec["floor_wait"] is True
    fast = phases.load_record(submitted=T0, status={"status": "COMPLETED", "output": _output(
        container_start=T0 + 3.9, handler_start=T0 + 25, now=T0 + 26)}, pod=_pod(created=T0 + 1), done_seen=T0 + 150)
    assert fast["floor_wait"] is False
    # kzlvbq4ht3vm26, TX-3 11-22: pod placed at +238 s, staged 23.6 s after the floor had ended
    late = phases.load_record(submitted=T0, status={"status": "COMPLETED", "output": _output(
        container_start=T0 + 261.7, handler_start=T0 + 280, now=T0 + 281)}, pod=_pod(created=T0 + 238.1),
        done_seen=T0 + 400)
    assert late["outcome"] == "unclear" and late["floor_wait"] is False


def test_staging_is_labeled_by_anchor_and_submit_to_container_is_recorded():
    # 64q5on3hbd3zjf, MO-1 11-22: new pod at +24.9 s, container at +48.3 s
    rec = phases.load_record(submitted=T0, status={"status": "COMPLETED", "output": _output(
        container_start=T0 + 48.3, handler_start=T0 + 60, now=T0 + 61)}, pod=_pod(created=T0 + 24.9),
        done_seen=T0 + 200)
    assert rec["staging_s"] == 23.4 and rec["staging_from"] == "pod_created"
    assert rec["submit_to_container_s"] == 48.3 and rec["floor_wait"] is True
    restarted = phases.load_record(submitted=T0, status={"status": "COMPLETED", "output": _output(
        container_start=T0 + 2.0, handler_start=T0 + 10, now=T0 + 11)}, pod=_pod(created=T0 - 600),
        done_seen=T0 + 100)
    assert restarted["staging_from"] == "submit" and restarted["staging_s"] == 2.0
    text = report.render([rec | {"role": "measure", "scenario": "S2", "arm": "gap60", "endpoint_id": "e",
                                 "model": "m/a", "same_machine_as_prev": None, "resumed": False}])
    assert "23.4 (from pod_created) | 48.3 |" in text and "submit->container start: median 48s" in text


def test_no_worker_and_failed_outcomes():
    nw = phases.load_record(submitted=T0, status={"status": "CANCELLED"}, pod={}, done_seen=T0 + 300, no_worker=True)
    assert nw["outcome"] == "no_worker" and nw["pod_id"] is None
    failed = phases.load_record(submitted=T0, status={"status": "FAILED", "workerId": "pod1", "error": "boom"},
                                pod=_pod(), done_seen=T0 + 60)
    assert failed["outcome"] == "failed" and failed["error"] == "boom"


# ------------------------------------------------------------------ cost
def test_cost_counts_worker_seconds_per_deploy_at_pool_price():
    sc = spec.s2(dc="CA-MTL-1", gpu="a40", model="m/a", gap_s=60, repeats=3)
    est = cost.estimate(sc, size_gb=30)
    per_s = spec.GPUS["a40"].usd_per_h / 3600
    assert est.loads == 4
    assert est.likely_usd == pytest.approx(per_s * est.likely_worker_s, rel=1e-6)
    assert est.worst_usd > est.likely_usd and est.wall_s > 3 * 60


# ---------------------------------------------------------------- driver
class FakeClock:
    def __init__(self):
        self.t = T0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeRunpod:
    """One endpoint. A submitted job gets a pod `place_after` s later and completes `run_s` after that."""

    def __init__(self, clock, place_after=5.0, run_s=60.0, machines=("7c66abc",), never_place=False,
                 start_after=2.0):
        self.clock, self.place_after, self.run_s, self.never_place = clock, place_after, run_s, never_place
        self.start_after = start_after   # pod placed -> container start (lastStartedAt)
        self.machines = list(machines)
        self.extra_machine = None
        self.workers_max = 0
        self.workers_min = 0
        self.min_calls = []
        self.jobs, self.pods_, self.deleted, self.created = {}, {}, [], []
        self.n = 0

    def create(self, name, scenario):
        self.created.append(name)
        self.ep = f"ep{len(self.created)}"
        return {"id": self.ep, "model_ref": f"huggingface.co/{scenario.model}@abc123"}

    def delete(self, ep):
        self.deleted.append(ep)
        for p in self.pods_.values():
            if p["ep"] == ep:
                p["desiredStatus"] = "GONE"

    def set_workers_max(self, ep, n):
        self.workers_max = n
        if n == 0:
            for p in self.pods_.values():
                p["desiredStatus"] = "EXITED"

    def set_workers(self, ep, min_n, max_n):
        self.workers_min = min_n
        self.min_calls.append((ep, min_n, max_n))
        self.set_workers_max(ep, max_n)

    def submit(self, ep, payload):
        self.n += 1
        jid = f"j{self.n}"
        self.jobs[jid] = {"t": self.clock.now(), "payload": payload, "status": "IN_QUEUE", "ep": ep}
        return jid

    def cancel(self, ep, jid):
        self.jobs[jid]["status"] = "CANCELLED"

    def _advance(self):
        for jid, j in self.jobs.items():
            if j["status"] in ("COMPLETED", "CANCELLED") or self.never_place or self.workers_max == 0:
                continue
            t_place = j["t"] + self.place_after
            if self.clock.now() >= t_place and "pod" not in j:
                mine = [k for k, p in self.pods_.items() if p["ep"] == j["ep"]]
                if self.reuse_pods and mine:   # ai-api resumes a stopped worker of THIS endpoint, same pod id
                    pid = mine[0]
                    self.pods_[pid] |= {"desiredStatus": "RUNNING", "lastStartedAt": phases.iso(t_place + 2)}
                    j["pod"] = pid
                    continue
                pid = f"pod{len(self.pods_) + 1}"
                machine = self.machines[min(len(self.pods_), len(self.machines) - 1)]
                self.pods_[pid] = _pod(created=t_place, started=t_place + self.start_after, machine=machine,
                                       pid=pid) | {"ep": j["ep"], "start_t": t_place + self.start_after}
                if self.exited_while_staging or self.throttled:
                    self.pods_[pid]["desiredStatus"] = "EXITED"
                j["pod"] = pid
                if self.extra_machine:   # e.g. 7vmo: an extra pod placed for the same job, killed later
                    self.pods_[f"extra{pid}"] = _pod(created=t_place, machine=self.extra_machine,
                                                     pid=f"extra{pid}") | {"ep": j["ep"]}
            if "pod" in j and self.clock.now() >= t_place + self.run_s and not self.throttled:
                j["status"] = "COMPLETED"
        for j in self.jobs.values():   # idle timeout removes the worker after its job
            done_t = j["t"] + self.place_after + self.run_s
            if j["status"] == "COMPLETED" and not self.workers_min and self.clock.now() >= done_t + spec.IDLE_TIMEOUT_S:
                self.pods_[j["pod"]]["desiredStatus"] = "EXITED"

    def status(self, ep, jid):
        self._advance()
        j = self.jobs[jid]
        running = (j["status"] == "IN_QUEUE" and "pod" in j   # the handler takes the job once the container is up
                   and self.clock.now() >= self.pods_[j["pod"]].get("start_t", 0))
        st = {"id": jid, "status": "IN_PROGRESS" if running else j["status"]}
        if running:   # live /status names the worker once the handler has the job
            st["workerId"] = j["pod"]
        if j["status"] == "COMPLETED":
            now = j["t"] + self.place_after + self.run_s
            st.update(workerId=j["pod"], delayTime=30000, executionTime=1000,
                      output=_output(container_start=j["t"] + self.place_after + 3,
                                     handler_start=j["t"] + self.place_after + 20, now=now))
        return st

    def pods(self, ep):
        self._advance()
        out = {k: dict(v) for k, v in self.pods_.items() if v["desiredStatus"] != "GONE" and v["ep"] == ep}
        for p in out.values():   # live ai-api: lastStartedAt is set at pod create, re-set at container start
            if self.clock.now() < p.get("start_t", 0):
                p["lastStartedAt"] = p["createdAt"]
        return out

    # live API (11-22 pilot): a pod staging a model or waiting for a GPU is listed desiredStatus EXITED;
    # only /health tells it is initializing or throttled
    exited_while_staging = False
    throttled = False
    reuse_pods = False

    def workers(self, ep):
        self._advance()
        busy = sum(1 for j in self.jobs.values() if "pod" in j and j["status"] not in ("COMPLETED", "CANCELLED"))
        if self.throttled:
            return {"initializing": 0, "running": 0, "idle": 0, "ready": 0, "throttled": busy}
        return {"initializing": busy, "running": 0, "idle": 0, "ready": 0, "throttled": 0}


def _run(sc, **fake_kw):
    clock = FakeClock()
    rp = FakeRunpod(clock, **fake_kw)
    lines = []
    result = Driver(rp, run_id="t1", sink=lambda rec: lines.append(json.loads(json.dumps(rec))),
                    now=clock.now, sleep=clock.sleep).run(sc)
    return rp, lines, result, clock


def test_driver_runs_s2_records_every_load_and_always_deletes():
    sc = spec.s2(dc="CA-MTL-1", gpu="a40", model="m/a", gap_s=60, repeats=2)
    rp, lines, result, _ = _run(sc)
    loads = [r for r in lines if r["kind"] == "load"]
    assert [r["role"] for r in loads] == ["seed", "measure", "measure"]
    assert all(r["outcome"] == "cached" for r in loads)
    assert [r["endpoint_id"] for r in loads] == ["ep1", "ep2", "ep3"]   # fresh endpoint per redeploy
    assert [r["resumed"] for r in loads] == [False, False, False]
    assert all(r["scenario"] == "S2" and r["arm"] == "gap60" and r["dc"] == "CA-MTL-1" for r in loads)
    assert loads[1]["same_machine_as_prev"] is True
    assert loads[0]["model_ref"].endswith("@abc123")
    assert rp.deleted == ["ep1", "ep2", "ep3"] and isinstance(result, ScenarioResult) and result.ok
    assert len(set(rp.created)) == 3


def test_driver_holds_job_for_ready_plus_two_minutes():
    sc = spec.s2(dc="CA-MTL-1", gpu="a40", model="m/a", gap_s=60, repeats=1)
    rp, _, _, _ = _run(sc)
    assert all(j["payload"]["hold_s"] == spec.READY_HOLD_S for j in rp.jobs.values())


def test_idle_gap_is_measured_from_teardown_done():
    sc = spec.s2(dc="CA-MTL-1", gpu="a40", model="m/a", gap_s=600, repeats=1)
    _, lines, _, _ = _run(sc)
    gone = next(r for r in lines if r["kind"] == "event" and r["event"] == "teardown_done")
    second = [r for r in lines if r["kind"] == "load"][1]
    assert second["submitted"] - gone["t"] >= 600


def test_no_worker_abandons_cancels_and_stops_scenario():
    sc = spec.s2(dc="CA-MTL-1", gpu="a40", model="m/a", gap_s=60, repeats=2)
    rp, lines, result, clock = _run(sc, never_place=True)
    loads = [r for r in lines if r["kind"] == "load"]
    assert len(loads) == 1 and loads[0]["outcome"] == "no_worker"
    assert all(j["status"] == "CANCELLED" for j in rp.jobs.values())
    assert rp.deleted == ["ep1"] and not result.ok and "no_worker" in result.reason
    assert clock.now() - T0 < spec.ABANDON_S + 60


def test_driver_deletes_endpoint_even_when_a_step_raises():
    sc = spec.s9(dc="CA-MTL-1", gpu="a40", model="m/a", repeats=1)
    clock = FakeClock()
    rp = FakeRunpod(clock)

    def boom(ep, jid):
        raise RuntimeError("api down")
    rp.status = boom
    with pytest.raises(RuntimeError, match="api down"):
        Driver(rp, run_id="t1", sink=lambda r: None, now=clock.now, sleep=clock.sleep).run(sc)
    assert rp.deleted == ["ep1"]


def test_pod_only_pods_are_recorded_as_taint():
    sc = spec.s9(dc="CA-MTL-1", gpu="a40", model="m/a", repeats=1)
    clock = FakeClock()
    rp = FakeRunpod(clock)
    rp.extra_machine = "25e7zzz"
    lines = []
    Driver(rp, run_id="t1", sink=lines.append, now=clock.now, sleep=clock.sleep).run(sc)
    taint = [r for r in lines if r["kind"] == "pod_only"]
    assert taint and taint[0]["pod_id"].startswith("extra") and taint[0]["machine_id"] == "25e7zzz"


def test_long_staging_listed_exited_is_not_a_stall_while_health_says_initializing():
    sc = spec.s9(dc="CA-MTL-1", gpu="a40", model="m/a", repeats=1)
    clock = FakeClock()
    rp = FakeRunpod(clock, run_s=spec.STALL_S + 300)
    rp.exited_while_staging = True
    lines = []
    result = Driver(rp, run_id="t1", sink=lines.append, now=clock.now, sleep=clock.sleep).run(sc)
    loads = [r for r in lines if r["kind"] == "load"]
    assert loads[0]["outcome"] != "failed" and loads[0]["failure"] is None, loads[0]
    assert result.ok


def test_restarted_worker_with_reused_pod_id_is_joined_and_classified():
    sc = spec.s9(dc="CA-MTL-1", gpu="a40", model="m/a", repeats=1)
    clock = FakeClock()
    rp = FakeRunpod(clock)
    rp.reuse_pods = True
    lines = []
    Driver(rp, run_id="t1", sink=lines.append, now=clock.now, sleep=clock.sleep).run(sc)
    measure = [r for r in lines if r["kind"] == "load"][1]
    assert measure["machine_id"] == "7c66abc" and measure["pod_reused"] is True
    assert measure["outcome"] == "cached", measure   # staging anchored on submit, not the old createdAt


def test_late_placement_like_tx3_470s_is_not_abandoned():
    sc = spec.s9(dc="US-TX-3", gpu="l40s", model="m/a", repeats=1)
    _, lines, result, _ = _run(sc, place_after=470.0)
    load = next(r for r in lines if r["kind"] == "load")
    assert load["failure"] is None and result.ok, load


def test_s2_redeploy_cannot_resume_the_old_worker_even_when_the_platform_would():
    sc = spec.s2(dc="CA-MTL-1", gpu="a40", model="m/a", gap_s=60, repeats=2)
    clock = FakeClock()
    rp = FakeRunpod(clock)
    rp.reuse_pods = True
    lines = []
    Driver(rp, run_id="t1", sink=lines.append, now=clock.now, sleep=clock.sleep).run(sc)
    loads = [r for r in lines if r["kind"] == "load"]
    assert len({r["pod_id"] for r in loads}) == 3 and not any(r["resumed"] for r in loads)
    events = [r["event"] for r in lines if r["kind"] == "event"]
    assert events.count("endpoint_created") == 3 and events.count("endpoint_deleted") == 3


def test_s9_resume_is_flagged_on_the_load():
    sc = spec.s9(dc="CA-MTL-1", gpu="a40", model="m/a", repeats=1)
    clock = FakeClock()
    rp = FakeRunpod(clock)
    rp.reuse_pods = True
    lines = []
    Driver(rp, run_id="t1", sink=lines.append, now=clock.now, sleep=clock.sleep).run(sc)
    seed, measure = [r for r in lines if r["kind"] == "load"]
    assert seed["resumed"] is False and measure["resumed"] is True


def test_recreate_failure_still_leaves_no_endpoint_behind():
    sc = spec.s2(dc="CA-MTL-1", gpu="a40", model="m/a", gap_s=60, repeats=1)
    clock = FakeClock()
    rp = FakeRunpod(clock)
    real = rp.create

    def create(name, scenario):
        if rp.created:
            raise RuntimeError("create failed")
        return real(name, scenario)
    rp.create = create
    lines = []
    result = Driver(rp, run_id="t1", sink=lines.append, now=clock.now, sleep=clock.sleep).run(sc)
    assert not result.ok and "create failed" in result.reason
    assert rp.deleted == ["ep1"]
    assert any(r.get("event") == "create_failed" and "create failed" in r["error"] for r in lines)


# ------------------------------------------------------- full-matrix specs
def _kinds(sc):
    return [type(s).__name__ for s in sc.steps]


def test_s1_is_one_cold_load_on_a_model_new_to_the_dc():
    sc = spec.s1(dc="CA-MTL-1", gpu="a40", model="m/a")
    assert _kinds(sc) == ["Deploy"] and sc.deploys[0].role == "cold" and sc.sid == "S1"


def test_s3_tears_down_after_pod_created_then_redeploys_on_a_fresh_endpoint():
    sc = spec.s3(dc="CA-MTL-1", gpu="a40", model="m/big", after_s=30)
    assert _kinds(sc) == ["Interrupt", "Recreate", "Deploy"] and sc.arm == "t30"
    assert sc.steps[0].after_s == 30 and sc.deploys[0].role == "measure"


def test_s7_is_a_cold_load_then_a_fresh_redeploy_per_size_class():
    sc = spec.s7(dc="CA-MTL-1", gpu="a40", model="m/a", size="large")
    assert _kinds(sc) == ["Deploy", "Teardown", "Recreate", "Idle", "Deploy"] and sc.arm == "large"
    assert [d.role for d in sc.deploys] == ["cold", "measure"]
    with pytest.raises(ValueError, match="size"):
        spec.s7(dc="CA-MTL-1", gpu="a40", model="m/a", size="huge")


def test_s10_redeploys_immediately_on_a_fresh_endpoint():
    sc = spec.s10(dc="CA-MTL-1", gpu="a40", model="m/a")
    assert _kinds(sc) == ["Deploy"] + ["Teardown", "Recreate", "Idle", "Deploy"] * 3
    assert {s.seconds for s in sc.steps if isinstance(s, spec.Idle)} == {0}


def test_s8_takes_a_bad_revision_or_unreadable_repo():
    bad_rev = spec.s8(dc="CA-MTL-1", gpu="a40", model="m/a:0000000000000000000000000000000000000000", arm="badrev")
    gated = spec.s8(dc="CA-MTL-1", gpu="a40", model="meta-llama/Llama-3.1-8B", arm="gated")
    assert _kinds(bad_rev) == ["Deploy"] and bad_rev.deploys[0].role == "failure" and gated.arm == "gated"
    with pytest.raises(ValueError, match="repo"):
        spec.s8(dc="CA-MTL-1", gpu="a40", model="m/a:", arm="badrev")


H4, P1, GONE = "S4home:m/a", "S4peer1:m/a", "S4gone:m/a"


def test_s4_forces_peer_pulls_peer1_beside_the_holder_then_two_peers_after_it_is_gone():
    holder, p1, *later = spec.s4(dc="US-MO-1", gpu="a100", model="m/a", peers=3)
    assert holder.arm == "holder" and [p.arm for p in (p1, *later)] == ["peer1", "peer2", "peer3"]
    assert _kinds(holder) == ["Deploy", "Teardown", "Signal"] and holder.steps[2].tag == GONE
    seed = holder.deploys[0]
    assert (seed.role, seed.pin, seed.hold_s) == ("seed", H4, spec.S4_HOLD_S)
    assert _kinds(p1) == ["Await", "Deploy"] and p1.steps[0].tag == H4
    d1 = p1.deploys[0]
    assert (d1.role, d1.avoid, d1.pin, d1.tries, d1.signal) == ("measure", H4, H4, spec.S4_AVOID_TRIES, P1)
    for p in later:
        assert _kinds(p) == ["Await", "Await", "Deploy"] and [p.steps[0].tag, p.steps[1].tag] == [P1, GONE]
        d = p.deploys[0]
        assert (d.role, d.avoid, d.pin, d.tries, d.signal) == ("measure", H4, H4, spec.S4_AVOID_TRIES, None)
    assert all(sc.model == "m/a" for sc in (holder, p1, *later))


def test_s4_holder_signals_gone_only_after_its_worker_has_left():
    holder, *_ = spec.s4(dc="US-MO-1", gpu="a100", model="m/a", peers=1)
    clock, signals, busy, lines = FakeClock(), {}, {}, []
    result = _driver(clock, FakeRunpod(clock, machines=("mH",)), lines, signals, busy).run(holder)
    assert result.ok and signals[H4].is_set() and signals[GONE].is_set()
    events = [r["event"] for r in lines if r["kind"] == "event"]
    assert events.index("teardown_done") < max(i for i, e in enumerate(events) if e == "signal")
    assert set(busy[H4].values()) == {"mH"}


def test_failed_holder_still_releases_the_peers_waiting_for_it_to_be_gone():
    holder, *_ = spec.s4(dc="US-MO-1", gpu="a100", model="m/a", peers=1)
    clock, signals, busy, lines = FakeClock(), {}, {}, []
    rp = FakeRunpod(clock, never_place=True)
    result = _driver(clock, rp, lines, signals, busy).run(holder)
    assert not result.ok and signals[GONE].is_set()
    events = [r["event"] for r in lines if r["kind"] == "event"]
    assert events.index("endpoint_deleted") < events.index("signal")


def test_every_planned_hold_ends_well_inside_the_job_timeout():
    """US-MO-1 12-01: a 600 s holder hold on a 600 s executionTimeout failed the holder."""
    lanes = [lane for dc in (*plan.LRU_DCS, *plan.CONTROL_DCS) for w in (1, 2) for lane in plan.matrix(dc, "a40", window=w)]
    holds = {d.hold_s for lane in lanes for batch in lane for sc in batch for d in sc.deploys}
    assert holds and max(holds) <= spec.JOB_TIMEOUT_S - spec.JOB_TIMEOUT_MARGIN_S
    assert LiveClient(rp=object())._body("n", spec.s1(dc="CA-MTL-1", gpu="a40", model="m/a"))["timeout"] == \
        spec.JOB_TIMEOUT_S * 1000


def _peer_run(machines, holding):
    """One forced peer against machines already holding the model (`holding`: pod id -> machine)."""
    _, p1, *_ = spec.s4(dc="US-MO-1", gpu="a100", model="m/a", peers=1)
    clock, signals, busy, lines = FakeClock(), _set(H4), {H4: dict(holding)}, []
    rp = FakeRunpod(clock, machines=machines)
    result = _driver(clock, rp, lines, signals, busy).run(p1)
    return rp, [r for r in lines if r["kind"] == "load"], result, signals, busy


def test_peer_placed_on_the_holder_machine_is_aborted_and_redeployed_until_it_lands_elsewhere():
    rp, loads, result, signals, busy = _peer_run(("mH", "mA"), {"hpod": "mH"})
    assert result.ok
    assert [(r["machine_id"], r["fresh_machine"], r["failure"], r["attempt"]) for r in loads] == [
        ("mH", False, "off_target", 1), ("mA", True, None, 2)]
    # the accepted peer claims its machine, so later peers avoid it too; the aborted one claims nothing
    assert sorted(busy[H4].values()) == ["mA", "mH"] and signals[P1].is_set()
    assert len(rp.created) == 2 and sorted(rp.deleted) == ["ep1", "ep2"]


def test_peer_that_only_finds_holding_machines_runs_on_its_last_try_and_says_so():
    rp, loads, result, _, _ = _peer_run(("mH",), {"hpod": "mH"})
    assert result.ok
    assert [(r["fresh_machine"], r["failure"]) for r in loads] == [
        (False, "off_target"), (False, "off_target"), (False, None)]
    assert len(rp.created) == len(rp.deleted) == spec.S4_AVOID_TRIES


def test_a_later_peer_avoids_an_earlier_peers_machine_as_well_as_the_holders():
    _, loads, result, _, busy = _peer_run(("mA", "mB"), {"hpod": "mH", "peer1pod": "mA"})
    assert result.ok
    assert [(r["machine_id"], r["fresh_machine"]) for r in loads] == [("mA", False), ("mB", True)]
    assert sorted(busy[H4].values()) == ["mA", "mB", "mH"]


def test_untargeted_loads_record_fresh_machine_as_none():
    _, lines, _, _ = _run(spec.s1(dc="CA-MTL-1", gpu="a40", model="m/a"))
    assert next(r for r in lines if r["kind"] == "load")["fresh_machine"] is None


def test_plan_gives_each_peer_dc_its_own_s4_model_never_used_before():
    m_mtl = plan.s4_model("CA-MTL-1")
    m_mo1 = plan.s4_model("US-MO-1")
    assert m_mtl != m_mo1 and plan.M["S4"]["default"] not in (m_mtl, m_mo1)
    assert all(m in plan.SIZE_GB for m in (m_mtl, m_mo1))
    s4 = [s for lane in plan.matrix("US-MO-1", "a100", window=2) for b in lane for s in b if s.sid == "S4"]
    assert {s.model for s in s4} == {m_mo1}


def test_s5_arms_and_models():
    scs = spec.s5(dc="US-TX-3", gpu="l40s", cold=["m/c1", "m/c2"], warm="m/w")
    warm, *cold = scs
    assert warm.arm == "warm" and [c.arm for c in cold] == ["cold1", "cold2"]
    assert all(c.deploys[0].role == "cold" for c in cold)
    assert len({s.model for s in scs}) == 3
    assert [c.arm for c in spec.s5(dc="US-TX-3", gpu="l40s", cold=["m/c1", "m/c2", "m/c3"])] == \
        ["cold1", "cold2", "cold3"]


# ------------------------------------------------------ full-matrix driver
def test_interrupt_records_whether_the_container_started_before_teardown():
    sc = spec.s3(dc="CA-MTL-1", gpu="a40", model="m/big", after_s=10)
    rp, lines, result, _ = _run(sc, start_after=200.0)
    cut = next(r for r in lines if r["kind"] == "interrupt")
    assert cut["container_started_before_teardown"] is False and cut["after_s"] == 10
    assert 10 <= cut["teardown_after_pod_s"] < 10 + 3
    assert cut["pod_id"] and cut["machine_id"] and cut["teardown_utc"].endswith("Z")
    load = next(r for r in lines if r["kind"] == "load")
    assert load["endpoint_id"] == "ep2" and result.ok and rp.deleted == ["ep1", "ep2"]


def test_interrupt_after_container_start_is_flagged_so_the_round_counts_as_s2():
    sc = spec.s3(dc="CA-MTL-1", gpu="a40", model="m/big", after_s=60)
    _, lines, _, _ = _run(sc, start_after=2.0)
    cut = next(r for r in lines if r["kind"] == "interrupt")
    assert cut["container_started_before_teardown"] is True


def test_s3_measure_records_whether_it_landed_on_the_interrupted_pods_machine():
    # placement ignores the cache (DD 11-25 join), so every S3 redeploy must say where it landed
    sc = spec.s3(dc="CA-MTL-1", gpu="a40", model="m/big", after_s=10)
    _, lines, _, _ = _run(sc, start_after=200.0, machines=("7c66abc", "9zzz111"))
    load = next(r for r in lines if r["kind"] == "load")
    assert load["machine_id"] == "9zzz111" and load["same_machine_as_prev"] is False
    _, lines, _, _ = _run(sc, start_after=200.0)
    load = next(r for r in lines if r["kind"] == "load")
    assert load["same_machine_as_prev"] is True


def test_interrupt_with_no_worker_stops_and_cleans_up():
    sc = spec.s3(dc="US-TX-3", gpu="l40s", model="m/big", after_s=10)
    rp, lines, result, _ = _run(sc, never_place=True)
    assert not result.ok and "no_worker" in result.reason and rp.deleted == ["ep1"]


def test_create_rejected_is_a_result_not_a_crash():
    sc = spec.s8(dc="CA-MTL-1", gpu="a40", model="m/a:0000000000000000000000000000000000000000", arm="badrev")
    clock = FakeClock()
    rp = FakeRunpod(clock)

    def create(name, scenario):
        raise RuntimeError("modelReferences not saved")
    rp.create = create
    lines = []
    result = Driver(rp, run_id="t1", sink=lines.append, now=clock.now, sleep=clock.sleep).run(sc)
    assert not result.ok and "modelReferences not saved" in result.reason and rp.deleted == []
    ev = next(r for r in lines if r.get("event") == "create_failed")
    assert ev["error"] == "modelReferences not saved"


def test_await_times_out_cleanly_when_the_signal_never_comes():
    _, peer, *_ = spec.s4(dc="US-TX-3", gpu="l40s", model="m/a", peers=1)
    rp, lines, result, clock = _run(peer)
    assert not result.ok and "await_timeout" in result.reason and rp.deleted == ["ep1"]
    assert clock.now() - T0 >= spec.AWAIT_TIMEOUT_S


def test_deploy_signal_fires_once_the_job_is_running_and_releases_the_waiter():
    holder, peer = spec.s4(dc="US-TX-3", gpu="l40s", model="m/a", peers=1)
    clock = FakeClock()
    signals = {}
    rp = FakeRunpod(clock, run_s=spec.S4_HOLD_S)
    Driver(rp, run_id="t1", sink=lambda r: None, now=clock.now, sleep=clock.sleep, signals=signals).run(holder)
    assert signals[H4].is_set()
    rp2 = FakeRunpod(clock)
    lines = []
    result = Driver(rp2, run_id="t1", sink=lines.append, now=clock.now, sleep=clock.sleep,
                    signals=signals).run(peer)
    assert result.ok and [r["role"] for r in lines if r["kind"] == "load"] == ["measure"]


def test_throttled_worker_ends_load_as_throttled_after_limit():
    sc = spec.s9(dc="US-TX-3", gpu="l40s", model="m/a", repeats=1)
    clock = FakeClock()
    rp = FakeRunpod(clock)
    rp.throttled = True
    lines = []
    result = Driver(rp, run_id="t1", sink=lines.append, now=clock.now, sleep=clock.sleep).run(sc)
    load = next(r for r in lines if r["kind"] == "load")
    assert load["failure"] == "throttled" and not result.ok
    assert spec.THROTTLE_S <= clock.now() - T0 < spec.THROTTLE_S + 120
    assert rp.deleted == ["ep1"]


# ------------------------------------------------------------ plan/report
from mscache import plan, report  # noqa: E402


def test_pilot_uses_a_distinct_model_per_scenario_so_arms_cannot_taint_each_other():
    scs = plan.pilot("CA-MTL-1", "a40")
    assert [(s.sid, s.arm) for s in scs] == [("S2", "gap60"), ("S2", "gap600"), ("S9", "")]
    assert len({s.model for s in scs}) == len(scs)
    assert all(s.dc == "CA-MTL-1" and s.gpu == "a40" for s in scs)


def test_plan_total_states_likely_worst_and_wall():
    scs = plan.pilot("CA-MTL-1", "a40")
    tot = plan.total(scs)
    assert tot["likely_usd"] < tot["worst_usd"] and tot["loads"] == 12
    assert tot["wall_s"] == max(cost.estimate(s, size_gb=plan.SIZE_GB[s.model]).wall_s for s in scs)


def test_report_summarizes_measure_loads_median_and_worst():
    sc = spec.s2(dc="CA-MTL-1", gpu="a40", model="m/a", gap_s=60, repeats=3)
    _, lines, _, _ = _run(sc)
    text = report.render(lines)
    assert "S2 gap60" in text and "measure loads: 3" in text
    assert "median" in text and "worst" in text and "ep1" in text
    assert "outcomes: cached (est.)=3" in text


def test_report_keeps_ai_api_floor_loads_out_of_staging_and_counts_resumes():
    sc = spec.s2(dc="CA-MTL-1", gpu="a40", model="m/a", gap_s=60, repeats=3)
    _, lines, _, _ = _run(sc)
    loads = [r for r in lines if r["kind"] == "load"]
    measure = [r for r in loads if r["role"] == "measure"]
    measure[0] |= {"floor_wait": True, "staging_s": 49.0}
    for r in measure[1:]:
        r["staging_s"] = 4.0
    measure[2]["resumed"] = True
    text = report.render(lines)
    assert "staging_s (excl. ai-api floor): median 4s, worst 4s" in text
    assert "cached behind ai-api floor: 1" in text
    assert "new pod=2 resumed (same pod id)=1" in text
    assert ", ".join(dict.fromkeys(r["endpoint_id"] for r in loads)) in text
    assert len({r["endpoint_id"] for r in loads}) == 4
    assert "cached (est.) (ai-api floor)" in text


# ------------------------------------------------------------- matrix plan
def _scs(lanes):
    return [s for lane in lanes for batch in lane for s in batch]


@pytest.mark.parametrize("dc", plan.LRU_DCS)
def test_matrix_covers_the_required_scenarios_per_lru_dc(dc):
    w1, w2 = _scs(plan.matrix(dc, "a40", window=1)), _scs(plan.matrix(dc, "a40", window=2))
    keys = {f"{s.sid}{s.arm}" for s in w1}
    assert {"S1", "S2gap60", "S2gap600", "S2gap3600", "S9", "S10", "S7small", "S7medium", "S7large",
            "S3t10", "S3t30", "S3t60"} <= keys
    assert any(s.sid == "S4" for s in w2) == (dc in plan.PEER_LIVE)
    assert any(s.sid == "S8" for s in w2) == (dc == "CA-MTL-1")


@pytest.mark.parametrize("window", [1, 2])
def test_matrix_models_are_distinct_within_a_window_except_s4_arms(window):
    scs = [s for s in _scs(plan.matrix("CA-MTL-1", "a40", window=window)) if s.sid != "S4"]
    models = [s.model.split(":")[0] for s in scs if s.sid != "S8"]
    assert len(models) == len(set(models))
    pilot_models = {s.model for s in plan.pilot("CA-MTL-1", "a40")}
    assert not pilot_models & set(models)          # pilot DCs already hold those copies


def test_matrix_core_lane_is_serial_and_every_model_has_a_size():
    lanes = plan.matrix("US-MO-1", "a100", window=1)
    assert all(len(batch) == 1 for batch in lanes[1])
    for s in _scs(lanes) + _scs(plan.matrix("US-MO-1", "a100", window=2)) + _scs(plan.control("EUR-IS-2", "4090")):
        assert plan.size_gb(s) > 0


def test_s3_models_are_100_gb_plus_and_s7_sizes_match_their_class():
    assert all(plan.SIZE_GB[m] >= 100 for m in plan.M["S3"].values())
    s7 = plan.M["S7"]
    assert plan.SIZE_GB[s7["small"]] < 10 and 20 <= plan.SIZE_GB[s7["medium"]] <= 40
    assert plan.SIZE_GB[s7["large"]] >= 100


def test_lanes_total_wall_is_longest_lane_of_serial_batches():
    lanes = plan.matrix("CA-MTL-1", "a40", window=1)
    tot = plan.lanes_total(lanes)
    core = sum(plan.total(b)["wall_s"] for b in lanes[1])
    assert tot["wall_s"] == max(core, plan.total(lanes[0][0])["wall_s"])
    assert tot["likely_usd"] < tot["worst_usd"]
    assert plan.lanes_total([])["loads"] == 0


def test_cli_only_filters_the_matrix_and_drops_empty_batches():
    import argparse
    from mscache.__main__ import _lanes, _scenarios
    args = argparse.Namespace(dc="CA-MTL-1", gpu="a40", window=1, control=False, only="S3t10,S2gap3600")
    lanes = _lanes(args)
    assert [[[s.sid + s.arm for s in b] for b in lane] for lane in lanes] == [[["S2gap3600"]], [["S3t10"]]]
    pilot = _lanes(argparse.Namespace(dc="CA-MTL-1", gpu="a40", window=None, control=False, only=None, serial=True))
    assert len(pilot) == 1 and len(_scenarios(pilot)) == 3


def test_cli_execute_runs_lanes_in_parallel_and_batches_in_order():
    from mscache.__main__ import _execute
    order = []

    class Rec:
        def run(self, s):
            order.append(s.sid + s.arm)
            return ScenarioResult(ok=True)
    lanes = plan.matrix("US-TX-3", "l40s", window=2)
    out = _execute(lanes, Rec)
    assert len(out) == len(_scs(lanes)) and all(r.ok for _, r in out)
    s4 = [k for k in order if k.startswith("S4")]
    assert order.index(s4[-1]) < order.index("S5warm")   # S5 batch starts after the S4 batch is done


# ------------------------------------------- 11-24 fixes before the v4.9.0 run
@pytest.mark.parametrize("staging,want", [(4, "cached"), (139, "pull")])
def test_cutoff_outcome_is_marked_as_an_estimate_for_the_host_join(staging, want):
    # 73y4 16:54 (11-22): a 24 s origin pull read as cached by the cutoff; only the host join can tell
    out = _output(container_start=T0 + 1 + staging, handler_start=T0 + 2 + staging, now=T0 + 3 + staging)
    rec = phases.load_record(submitted=T0, status={"status": "COMPLETED", "workerId": "pod1", "output": out},
                             pod=_pod(), done_seen=T0 + 200)
    assert rec["outcome"] == want and rec["outcome_estimated"] is True
    assert rec["outcome_rule"] == phases.OUTCOME_RULE


def test_failure_outcomes_are_observed_not_estimated():
    nw = phases.load_record(submitted=T0, status={"status": "CANCELLED"}, pod={}, done_seen=T0 + 300, no_worker=True)
    assert nw["outcome_estimated"] is False and nw["outcome_rule"] is None


def test_report_labels_cutoff_outcomes_as_estimates():
    sc = spec.s2(dc="CA-MTL-1", gpu="a40", model="m/a", gap_s=60, repeats=1)
    _, lines, _, _ = _run(sc)
    text = report.render(lines)
    assert "| cached (est.) |" in text and "outcomes: cached (est.)=1" in text


def test_leftovers_are_scoped_to_the_runs_dc():
    class Rp:
        def list_endpoints(self):
            return [{"id": "a", "name": "msc-camtl1-s2gap600-a40-11241200"},
                    {"id": "b", "name": "msc-mo1-s4holder-l40s-11241200"},
                    {"id": "c", "name": "other-endpoint"}]
    live = LiveClient(Rp())
    assert [e["id"] for e in live.leftovers("CA-MTL-1")] == ["a"]
    assert [e["id"] for e in live.leftovers("US-MO-1")] == ["b"]
    assert [e["id"] for e in live.leftovers()] == ["a", "b"]


def test_dc_prefix_is_the_start_of_every_endpoint_name_in_that_dc():
    sc = spec.s1(dc="US-MO-1", gpu="l40s", model="m/a")
    assert spec.dc_prefix("US-MO-1") == "msc-mo1-"
    assert sc.endpoint_name("r1").startswith(spec.dc_prefix("US-MO-1"))


HOME, BUSY = "S5home:m/w", "S5:m/w"


def test_s5_seeds_warm_first_then_cold_pulls_and_warm_measure_co_land_on_its_machine():
    warm, *cold = spec.s5(dc="CA-MTL-1", gpu="a40", cold=["m/c1", "m/c2"], warm="m/w")
    assert _kinds(warm) == ["Deploy", "Teardown", "Recreate", "Await", "Idle", "Deploy"]
    seed, measure = warm.deploys
    assert (seed.role, seed.pin, seed.co_land, seed.tries) == ("seed", HOME, None, 1)
    assert warm.steps[3].tag == BUSY
    assert (measure.role, measure.co_land, measure.tries) == ("measure", BUSY, spec.S5_CO_LAND_TRIES)
    for c in cold:
        assert _kinds(c) == ["Await", "Deploy"] and c.steps[0].tag == HOME
        d = c.deploys[0]
        assert (d.role, d.co_land, d.busy, d.tries) == ("cold", HOME, BUSY, spec.S5_CO_LAND_TRIES)
    # 11-25 MO-1: a cold 72B pull and the queued warm load both hit the 30 min round timeout
    assert all(d.timeout_s == spec.S5_ROUND_TIMEOUT_S > spec.ROUND_TIMEOUT_S
               for sc in (warm, *cold) for d in sc.deploys)


def test_cost_counts_the_worst_case_aborted_co_land_tries():
    warm, *_ = spec.s5(dc="CA-MTL-1", gpu="a40", cold=["m/c1"], warm="m/w")
    one_try = spec.Scenario(warm.sid, warm.arm, warm.dc, warm.gpu, warm.model,
                            tuple(spec.Deploy(s.role, s.hold_s, co_land=s.co_land) if isinstance(s, spec.Deploy)
                                  else s for s in warm.steps))
    three, one = cost.estimate(warm, size_gb=64), cost.estimate(one_try, size_gb=64)
    extra = spec.S5_CO_LAND_TRIES - 1
    assert three.likely_worker_s - one.likely_worker_s == pytest.approx(extra * cost.ABORTED_TRY_S)
    assert three.worst_worker_s - one.worst_worker_s == pytest.approx(extra * cost.ABORTED_TRY_S)
    assert three.wall_s - one.wall_s == pytest.approx(extra * (cost.ABORTED_TRY_S + cost.TEARDOWN_WALL_S))
    assert three.loads == one.loads + extra


def _driver(clock, rp, lines, signals, busy):
    return Driver(rp, run_id="t1", sink=lines.append, now=clock.now, sleep=clock.sleep, signals=signals,
                  busy=busy)


def _set(tag):
    ev = threading.Event()
    ev.set()
    return {tag: ev}


def test_warm_seed_pins_its_machine_and_signals_once_its_copy_is_staged():
    seed = spec.Scenario("S5", "warm", "CA-MTL-1", "a40", "m/w", (spec.Deploy("seed", 60, pin=HOME),))
    clock, signals, busy, lines = FakeClock(), {}, {}, []
    result = _driver(clock, FakeRunpod(clock, machines=("mH",)), lines, signals, busy).run(seed)
    assert result.ok and signals[HOME].is_set()
    # the pin outlives the seed load: cold pulls target this machine after the seed is torn down
    assert set(busy[HOME].values()) == {"mH"}


def _cold_run(machines):
    _, *cold = spec.s5(dc="CA-MTL-1", gpu="a40", cold=["m/c1"], warm="m/w")
    clock, signals, busy, lines = FakeClock(), _set(HOME), {HOME: {"seedpod": "mH"}}, []
    rp = FakeRunpod(clock, machines=machines)
    result = _driver(clock, rp, lines, signals, busy).run(cold[0])
    loads = [r for r in lines if r["kind"] == "load"]
    marks = [(r["event"], r["machine_id"]) for r in lines if r.get("event", "").startswith("busy")]
    return rp, loads, marks, result, signals, busy


def test_cold_pull_redeploys_until_it_lands_on_the_seed_machine_and_only_then_marks_it_busy():
    rp, loads, marks, result, signals, busy = _cold_run(("mA", "mH"))
    assert result.ok
    assert [(r["machine_id"], r["co_landed"], r["failure"]) for r in loads] == [
        ("mA", False, "off_target"), ("mH", True, None)]
    assert marks == [("busy_on", "mH"), ("busy_off", "mH")]
    assert signals[BUSY].is_set() and busy[BUSY] == {}
    assert len(rp.created) == 2 and sorted(rp.deleted) == ["ep1", "ep2"]


def test_cold_pull_off_the_seed_machine_on_its_last_try_runs_but_never_marks_busy():
    rp, loads, marks, result, signals, _ = _cold_run(("mA",))
    assert result.ok
    assert [(r["co_landed"], r["failure"]) for r in loads] == [
        (False, "off_target"), (False, "off_target"), (False, None)]
    assert marks == [] and BUSY not in signals


def _warm_run(machines, cold_busy):
    warm, *_ = spec.s5(dc="CA-MTL-1", gpu="a40", cold=["m/c1"], warm="m/w")
    clock, lines = FakeClock(), []
    rp = FakeRunpod(clock, machines=machines)
    result = _driver(clock, rp, lines, _set(BUSY), {BUSY: dict(cold_busy)}).run(warm)
    return rp, [r for r in lines if r["kind"] == "load"], result


def test_warm_measure_redeploys_until_it_lands_where_a_cold_pull_is_staging():
    rp, loads, result = _warm_run(("mH", "mA", "mH"), {"coldpod": "mH"})
    assert result.ok
    assert [(r["role"], r["machine_id"], r["co_landed"], r["attempt"]) for r in loads] == [
        ("seed", "mH", None, 1), ("measure", "mA", False, 1), ("measure", "mH", True, 2)]
    assert [r["failure"] for r in loads] == [None, "off_target", None]
    assert len(rp.created) == 3 and sorted(rp.deleted) == ["ep1", "ep2", "ep3"]


def test_warm_measure_gives_up_after_three_tries_and_records_not_co_landed():
    rp, loads, result = _warm_run(("mH", "mA"), {"coldpod": "mH2"})
    assert result.ok
    assert [(r["role"], r["co_landed"], r["failure"]) for r in loads] == [
        ("seed", None, None), ("measure", False, "off_target"), ("measure", False, "off_target"),
        ("measure", False, None)]
    assert len(rp.created) == len(rp.deleted) == 4


def test_deploy_timeout_override_lets_a_long_queued_load_finish():
    def sc(**kw):
        return spec.Scenario("S5", "cold1", "CA-MTL-1", "a40", "m/c1", (spec.Deploy("cold", 60, **kw),))
    run_s = spec.ROUND_TIMEOUT_S + 300
    _, _, short, _ = _run(sc(), run_s=run_s)
    _, _, long_, _ = _run(sc(timeout_s=spec.S5_ROUND_TIMEOUT_S), run_s=run_s)
    assert not short.ok and "timeout" in short.reason
    assert long_.ok


def test_report_join_table_shows_s4_peer_attempts_and_whether_the_machine_was_fresh():
    _, loads, _, _, _ = _peer_run(("mH", "mA"), {"hpod": "mH"})
    lines = report.render(loads).splitlines()
    header = next(line for line in lines if line.startswith("| scenario"))
    cols = [c.strip() for c in header.strip("|").split("|")]
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in lines if line.startswith("| S4 peer1")]
    assert [(r[cols.index("attempt")], r[cols.index("fresh_machine")]) for r in rows] == [("1", "False"), ("2", "True")]


# ------------------------------------------------- S4L: LAN-direct peer proof (TX-3, 12-03)
H4L, D4L = "S4Lhome:m/a", "S4Ldone:m/a"


def test_s4lan_holder_stays_up_until_the_peer_endpoint_is_done():
    holder, peer = spec.s4lan(dc="US-TX-3", gpu="4090l40s", model="m/a")
    assert _kinds(holder) == ["Deploy", "Await", "Teardown"] and holder.steps[1].tag == D4L
    seed = holder.deploys[0]
    assert (seed.role, seed.pin, seed.workers_min) == ("seed", H4L, 1)
    assert _kinds(peer) == ["Await", "Deploy", "Signal"] and peer.steps[0].tag == H4L and peer.steps[2].tag == D4L
    d = peer.deploys[0]
    assert (d.workers_min, d.spread_from) == (spec.S4L_SPREAD_WORKERS, H4L)
    assert d.hold_s <= spec.JOB_TIMEOUT_S - spec.JOB_TIMEOUT_MARGIN_S


def test_s4lan_holder_worker_is_not_removed_by_idle_timeout_while_it_waits():
    holder, _ = spec.s4lan(dc="US-TX-3", gpu="4090l40s", model="m/a")
    clock, lines = FakeClock(), []
    rp = FakeRunpod(clock, machines=("mH",))
    drv = _driver(clock, rp, lines, {}, {})
    seen_live = []
    orig = drv._await

    def await_and_look(tag):
        clock.sleep(300)   # the peer endpoint is pulling meanwhile
        seen_live.append([p["desiredStatus"] for p in rp.pods("ep1").values()])
        drv._set(tag)
        orig(tag)
    drv._await = await_and_look
    result = drv.run(holder)
    assert result.ok and seen_live == [["RUNNING"]]
    assert rp.min_calls[0] == ("ep1", 1, 1) and rp.min_calls[-1] == ("ep1", 0, 0)
    assert rp.deleted == ["ep1"]


def _s4l_peer(machines, copies=None, extra_machine=None, created=None):
    _, peer = spec.s4lan(dc="US-TX-3", gpu="4090l40s", model="m/a")
    copies = copies or {"hpod": "mH"}
    busy = {H4L: copies, spec.seed_tag(H4L): {"hpod": "mH"}, spec.created_tag(H4L): created or {}}
    clock, signals, lines = FakeClock(), _set(H4L), []
    rp = FakeRunpod(clock, machines=machines)
    rp.extra_machine = extra_machine
    result = _driver(clock, rp, lines, signals, busy).run(peer)
    return rp, lines, result, signals


def test_s4lan_peer_runs_two_workers_and_marks_the_one_off_the_holder():
    rp, lines, result, signals = _s4l_peer(("mH", "mA"))
    loads = [r for r in lines if r["kind"] == "load"]
    assert result.ok and signals[D4L].is_set()
    assert [(r["machine_id"], r["same_machine_as_holder"], r["workers_min"]) for r in loads] == [
        ("mH", True, 2), ("mA", False, 2)]
    assert rp.min_calls[0] == ("ep1", 2, 2) and rp.min_calls[-1] == ("ep1", 0, 0) and rp.deleted == ["ep1"]
    assert not any(r.get("event") == "spread_extra_worker" for r in lines)


def test_s4lan_peer_adds_one_worker_once_when_both_land_on_the_holder():
    rp, lines, result, _ = _s4l_peer(("mH", "mH", "mB"))
    loads = [r for r in lines if r["kind"] == "load"]
    assert result.ok
    assert [(r["machine_id"], r["same_machine_as_holder"]) for r in loads] == [
        ("mH", True), ("mH", True), ("mB", False)]
    assert ("ep1", 3, 3) in rp.min_calls and rp.min_calls[-1] == ("ep1", 0, 0)
    assert sum(r.get("event") == "spread_extra_worker" for r in lines) == 1


def test_s4lan_peer_with_no_worker_stops_sets_min_zero_and_still_signals_done():
    _, peer = spec.s4lan(dc="US-TX-3", gpu="4090l40s", model="m/a")
    clock, signals, lines = FakeClock(), _set(H4L), []
    rp = FakeRunpod(clock, never_place=True)
    result = _driver(clock, rp, lines, signals, {H4L: {"hpod": "mH"}}).run(peer)
    assert not result.ok and "no_worker" in result.reason
    assert signals[D4L].is_set()   # the holder must not idle on min 1 until its await times out
    assert rp.min_calls[-1] == ("ep1", 0, 0) and rp.deleted == ["ep1"]
    assert all(j["status"] == "CANCELLED" for j in rp.jobs.values())


def test_tx3_pool_offers_4090_and_l40s_only():
    body = LiveClient(rp=object())._body("n", spec.s1(dc="US-TX-3", gpu="4090l40s", model="m/a"))
    assert body["gpu"]["pools"] == ["ADA_24", "ADA_48_PRO"]
    assert "NVIDIA L40" in body["gpu"]["excludedTypes"]


def test_s4lan_records_whether_each_worker_sits_on_a_peer_direct_pilot_host():
    rp, lines, result, _ = _s4l_peer(("7vmo7zjgbayu", "klaj0h4h6kp4"))
    loads = [r for r in lines if r["kind"] == "load"]
    assert [r["on_pilot"] for r in loads] == [True, False]
    assert len(spec.PEER_DIRECT_PILOT["US-TX-3"]) == 26
    assert spec.on_pilot("CA-MTL-1", "7vmo7zjgbayu") is None and spec.on_pilot("US-TX-3", None) is None


# 12-03 TX-3: the holder endpoint (max 1) also put jobless pods on no11, which staged a copy (LAN peer pull,
# DD) and drew every peer worker. Seed machine vs copy machine are separate facts; spread is judged on the
# machines that actually took the peer's jobs, so jobless off-copy pods (MO-1 b36j) do not suppress it.
def test_s4lan_holder_records_the_seed_job_machine_apart_from_its_jobless_pods():
    holder, _ = spec.s4lan(dc="US-TX-3", gpu="4090l40s", model="m/a")
    clock, lines, busy = FakeClock(), [], {}
    rp = FakeRunpod(clock, machines=("mH",))
    rp.extra_machine = "mX"
    drv = _driver(clock, rp, lines, _set(D4L), busy)
    assert drv.run(holder).ok
    assert set(busy[H4L].values()) == {"mH", "mX"}
    assert set(busy[spec.seed_tag(H4L)].values()) == {"mH"}


def test_s4lan_peer_on_a_copy_machine_is_not_the_seed_machine():
    rp, lines, result, _ = _s4l_peer(("mX", "mH", "mB"), copies={"hpod": "mH", "xpod": "mX"})
    loads = [r for r in lines if r["kind"] == "load"]
    assert result.ok
    assert [(r["machine_id"], r["same_machine_as_holder"], r["on_copy_machine"]) for r in loads] == [
        ("mX", False, True), ("mH", True, True), ("mB", False, False)]
    assert sum(r.get("event") == "spread_extra_worker" for r in lines) == 1


def test_s4lan_spread_ignores_a_jobless_pod_off_the_copy_machines():
    # the fake picks machines by pod count, so each extra (jobless) pod on mZ takes a slot
    rp, lines, result, _ = _s4l_peer(("mH", "mZ", "mH", "mZ", "mB"), extra_machine="mZ")
    loads = [r for r in lines if r["kind"] == "load"]
    assert result.ok
    assert [r["machine_id"] for r in loads] == ["mH", "mH", "mB"]
    assert sum(r.get("event") == "spread_extra_worker" for r in lines) == 1


# 12-03 Dean via DQ: MO-1 has no LAN listener, so S4L repeats run in TX-3 and MTL only, one fresh model
# per batch (serial), sizes and shard layouts spread so LAN-direct can be read against blob size and count
def test_s4lan_repeats_skip_mo1_and_run_fresh_models_serially():
    assert plan.matrix("US-MO-1", "l40s", window=3) == []
    for dc in ("US-TX-3", "CA-MTL-1"):
        [lane] = plan.matrix(dc, "h100", window=3)
        models = [b[0].model for b in lane]
        assert models == list(plan.M["S4L"]) and len(set(models)) == len(models) >= 3
        assert all([s.arm for s in b] == ["holder", "peer"] for b in lane)
    used = {"tiiuae/Falcon3-7B-Base", "ibm-granite/granite-3.1-8b-base"}   # cached in TX-3/MTL/MO-1
    assert not used & set(plan.M["S4L"])
    assert all(m in plan.SIZE_GB for m in plan.M["S4L"])


# 12-03 17:31Z: serial S4L batches in one run reused endpoint names; REST v2 rejected batch 2 with
# "endpoint template names must be unique" (the deleted endpoint's template keeps the name)
def test_s4lan_batches_of_one_run_get_distinct_endpoint_names():
    [lane] = plan.matrix("US-TX-3", "4090l40s", window=3)
    names = [s.endpoint_name("12031719") for b in lane for s in b]
    assert len(set(names)) == len(names) and all(len(n) <= 60 for n in names)


def test_only_selects_s4lan_batches_by_model():
    import argparse
    from mscache.__main__ import _lanes
    keep = "ibm-granite/granite-8b-code-base-4k,ibm-granite/granite-20b-code-base-8k"
    args = argparse.Namespace(dc="CA-MTL-1", gpu="h100", window=3, control=False, only=keep)
    [lane] = _lanes(args)
    assert [[s.model for s in b] for b in lane] == [[m, m] for m in keep.split(",")]


# 12-03 DD on MTL 4uof: the holder's jobless pod pulled the 40 GB copy from origin (done 17:52:18Z) before
# the peer's job pod was even created (17:52:27Z); the peer's 59 s staging was read as a ~300 MB/s pull
def test_s4lan_holder_records_when_each_copy_pod_was_created():
    holder, _ = spec.s4lan(dc="US-TX-3", gpu="4090l40s", model="m/a")
    clock, lines, busy = FakeClock(), [], {}
    rp = FakeRunpod(clock, machines=("mH",))
    rp.extra_machine = "mX"
    assert _driver(clock, rp, lines, _set(D4L), busy).run(holder).ok
    assert set(busy[spec.created_tag(H4L)]) == set(busy[H4L])
    assert all(v.endswith("Z") for v in busy[spec.created_tag(H4L)].values())


def test_s4lan_peer_on_a_machine_an_earlier_pod_staged_is_not_read_as_a_pull():
    rp, lines, result, _ = _s4l_peer(("mX", "mH", "mB"), copies={"hpod": "mH", "xpod": "mX"},
                                     created={"hpod": phases.iso(T0 - 300), "xpod": phases.iso(T0 - 100)})
    loads = {r["machine_id"]: r for r in lines if r["kind"] == "load"}
    assert result.ok
    assert loads["mX"]["copy_staged_by"] == "xpod"
    assert (loads["mX"]["outcome"], loads["mX"]["outcome_estimated"]) == ("staged_by_other_pod", False)
    assert loads["mB"]["copy_staged_by"] is None and loads["mB"]["outcome"] in ("cached", "pull")
    assert loads["mH"]["copy_staged_by"] is None   # the seed machine is its own, known case


def test_s4lan_copy_pod_created_after_the_peer_pod_does_not_count():
    rp, lines, _, _ = _s4l_peer(("mX", "mH", "mB"), copies={"hpod": "mH", "xpod": "mX"},
                                created={"xpod": phases.iso(T0 + 10_000)})
    load = next(r for r in lines if r["kind"] == "load" and r["machine_id"] == "mX")
    assert load["copy_staged_by"] is None


# 12-03 TX-3 thk2spz6cve3am: one worker ran two of the peer's jobs back to back; the second is no load
def test_second_job_on_a_worker_is_not_a_load_estimate():
    out = _output() | {"first_job_on_worker": False}
    rec = phases.load_record(submitted=T0, status={"status": "COMPLETED", "workerId": "pod1", "output": out},
                             pod=_pod(), done_seen=T0 + 170)
    assert (rec["outcome"], rec["outcome_estimated"], rec["outcome_rule"]) == ("repeat_job", False, None)


def test_report_staging_stats_skip_repeat_jobs_and_copies_staged_elsewhere():
    base = phases.load_record(submitted=T0, status={"status": "COMPLETED", "workerId": "pod1",
                                                    "output": _output()}, pod=_pod(), done_seen=T0 + 170)
    ctx = {"scenario": "S4L", "arm": "peer", "endpoint_id": "e", "model": "m/a", "role": "measure",
           "same_machine_as_prev": None, "attempt": 1}
    recs = [base | ctx | {"staging_s": 24.0, "copy_staged_by": None},
            base | ctx | {"staging_s": 59.0, "copy_staged_by": "xpod", "outcome": "staged_by_other_pod",
                          "outcome_estimated": False},
            base | ctx | {"staging_s": 5.0, "outcome": "repeat_job", "outcome_estimated": False}]
    text = report.render(recs)
    assert "staging_s (excl. ai-api floor): median 24s, worst 24s" in text
    header = next(line for line in text.splitlines() if line.startswith("| scenario"))
    assert "copy_staged_by" in header and "| xpod |" in text


# 12-03 DD: CA-MTL-1 10.2.6 (178 machines, every customer holder) is A40 + RTX A5000 only; H100 sits on
# 10.2.10/.11, so H100 runs only ever measured the cross-/24 block. Pools carry other types: exclude them
def test_a40a5000_requests_only_a40_and_a5000():
    body = LiveClient(rp=object())._body("n", spec.s1(dc="CA-MTL-1", gpu="a40a5000", model="m/a"))
    assert body["gpu"]["pools"] == ["AMPERE_48", "AMPERE_24"]
    assert set(body["gpu"]["excludedTypes"]) == {"NVIDIA RTX A6000", "NVIDIA GeForce RTX 3090", "NVIDIA L4",
                                                "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb"}


def test_s4peer_only_runs_workers_on_one_endpoint_with_no_holder_of_its_own():
    sc = spec.s4peer_only(dc="CA-MTL-1", gpu="a40a5000", model="m/a:abc")
    assert _kinds(sc) == ["Deploy", "Teardown"]
    d = sc.deploys[0]
    assert (d.role, d.workers_min, d.spread_from) == ("measure", spec.S4X_WORKERS, None)
    assert d.hold_s <= spec.JOB_TIMEOUT_S - spec.JOB_TIMEOUT_MARGIN_S
    clock, lines = FakeClock(), []
    rp = FakeRunpod(clock, machines=("m1", "m2", "m3"))
    result = _driver(clock, rp, lines, {}, {}).run(sc)
    loads = [r for r in lines if r["kind"] == "load"]
    assert result.ok and [r["machine_id"] for r in loads] == ["m1", "m2", "m3"]
    assert rp.min_calls[0] == ("ep1", 3, 3) and rp.min_calls[-1] == ("ep1", 0, 0) and rp.deleted == ["ep1"]


# 12-03 DD picks (7 d of daemon logs, absent in the DC, ungated, revisions pinned): window 4
def test_window4_runs_dd_picks_pinned_tx3_fresh_and_ca_fresh_then_peer_only():
    assert plan.matrix("US-MO-1", "l40s", window=4) == []
    [tx3] = plan.matrix("US-TX-3", "4090l40s", window=4)
    assert [[(s.sid, s.arm) for s in b] for b in tx3] == [[("S4L", "holder"), ("S4L", "peer")]] * 2
    [ca] = plan.matrix("CA-MTL-1", "a40a5000", window=4)
    assert [b[0].sid for b in ca] == ["S4L", "S4L", "S4X", "S4X"]
    models = {s.model for lane in (tx3, ca) for b in lane for s in b}
    assert all(":" in m and len(m.split(":")[1]) == 40 for m in models)
    assert all(m in plan.SIZE_GB for m in models)
    names = [s.endpoint_name("12031900") for lane in (tx3, ca) for b in lane for s in b]
    assert len(set(names)) == len(names) and all(len(n) <= 60 for n in names)


# 12-03 DD on W4 CA 66lp: the d3-flash holder pulled 16.8 GB fresh from origin, container 47 s after pod
# create (ai-api floor), and was labeled "cached (est.)". TX-3 no11 cached loads staged 21-27 s and 73y4
# (11-22) pulled in 24 s: below the pull cutoff, staging time cannot tell the two apart.
def test_fresh_pull_behind_the_ai_api_floor_is_unclear_not_cached():
    rec = phases.load_record(submitted=T0, status={"status": "COMPLETED", "output": _output(
        container_start=T0 + 48.5, handler_start=T0 + 60, now=T0 + 61)}, pod=_pod(created=T0 + 1.2),
        done_seen=T0 + 200)
    assert rec["staging_s"] == 47.3 and rec["floor_wait"] is True
    assert (rec["outcome"], rec["outcome_estimated"]) == ("unclear", True)


# DD on W4 TX-3 xy9u: transfer ended 22:54:59Z, container started 22:56:20Z; the in-container blob mtimes
# are the only client-side hint of when the copy landed (candidate, not yet checked against host logs)
def test_load_record_keeps_blob_mtimes_as_a_transfer_done_candidate():
    out = _output() | {"staged_mtime_min": T0 + 5.5, "staged_mtime_max": T0 + 18.25}
    rec = phases.load_record(submitted=T0, status={"status": "COMPLETED", "output": out}, pod=_pod(),
                             done_seen=T0 + 200)
    assert rec["phases_utc"]["blobs_mtime_max"] == phases.iso(T0 + 18.25)
    assert rec["blobs_mtime_min_utc"] == phases.iso(T0 + 5.5)
    assert rec["blobs_mtime_max_before_container_s"] == round(25 - 18.25, 1)
    bare = phases.load_record(submitted=T0, status={"status": "COMPLETED", "output": _output()}, pod=_pod(),
                              done_seen=T0 + 200)
    assert bare["blobs_mtime_min_utc"] is None and bare["blobs_mtime_max_before_container_s"] is None


def test_report_join_table_shows_the_blob_mtime_column():
    sc = spec.s2(dc="CA-MTL-1", gpu="a40", model="m/a", gap_s=60, repeats=1)
    _, lines, _, _ = _run(sc)
    lines[[r["kind"] for r in lines].index("load")]["phases_utc"]["blobs_mtime_max"] = "2026-12-03T22:54:59.500Z"
    text = report.render(lines)
    header = next(line for line in text.splitlines() if line.startswith("| scenario"))
    assert "blobs_mtime_max" in header and "2026-12-03T22:54:59.500Z" in text


# DD on W4 CA jzi3oee0oxkdx6: the d3-flash holder endpoint (min=max=1) placed a second pod at 22:37:04Z,
# after the seed job had ended, while the holder sat in Await; it staged a copy on 145k that peer rxs1
# then mounted. The harness never saw that pod, so rxs1's copy_staged_by named a pod it had no record of.
def test_s4lan_holder_keeps_pinning_pods_placed_while_it_waits():
    holder, _ = spec.s4lan(dc="CA-MTL-1", gpu="a40a5000", model="m/a")
    clock, lines, busy, signals = FakeClock(), [], {}, {}
    rp = FakeRunpod(clock, machines=("mH",))
    late = T0 + 400
    pods = rp.pods

    def pods_with_a_late_pod(ep):
        if clock.now() >= late and "late" not in rp.pods_:
            rp.pods_["late"] = _pod(created=clock.now(), machine="mL", pid="late") | {"ep": ep}
        if clock.now() >= late + 60:
            signals.setdefault(D4L, threading.Event()).set()
        return pods(ep)
    rp.pods = pods_with_a_late_pod
    assert _driver(clock, rp, lines, signals, busy).run(holder).ok
    assert busy[H4L]["late"] == "mL" and busy[spec.created_tag(H4L)]["late"].endswith("Z")
    assert "late" not in busy[spec.seed_tag(H4L)]
    only = [r for r in lines if r["kind"] == "pod_only" and r["pod_id"] == "late"]
    assert len(only) == 1 and only[0]["machine_id"] == "mL" and only[0]["during"] == "await"
