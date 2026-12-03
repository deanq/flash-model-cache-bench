"""Execute one Scenario on one fresh endpoint; emit one JSON record per load, pod-only pod and event.

The endpoint is deleted in `finally`, whatever happens. A load with no worker (or a stall) ends the
scenario: later steps would measure nothing and keep a paid endpoint around.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

from mscache import phases, spec

POLL_S = 5
INTERRUPT_POLL_S = 1   # S3 cuts at pod_created + 10 s; a 5 s poll would blur that
DONE = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}
GONE = {"EXITED", "TERMINATED"}
LIVE_WORKERS = ("initializing", "running", "idle", "ready")
RUNNING = ("IN_PROGRESS", "COMPLETED")   # handler up: the copy is staged on the host
OFF_TARGET = "off_target"                # S5 placed off target / S4 peer placed on a holding machine; redeployed
_BUSY_LOCK = threading.Lock()            # the busy table is shared by every Driver thread of a run


class Client(Protocol):
    def create(self, name: str, scenario: spec.Scenario) -> dict: ...
    def delete(self, ep: str) -> None: ...
    def set_workers_max(self, ep: str, n: int) -> None: ...
    def set_workers(self, ep: str, min_n: int, max_n: int) -> None: ...
    def submit(self, ep: str, payload: dict) -> str: ...
    def status(self, ep: str, job_id: str) -> dict: ...
    def cancel(self, ep: str, job_id: str) -> None: ...
    def pods(self, ep: str) -> dict[str, dict]: ...
    def workers(self, ep: str) -> dict[str, int]: ...


@dataclass
class ScenarioResult:
    ok: bool
    reason: str = ""
    loads: list[dict] = field(default_factory=list)


class _Stop(Exception):
    """A load got no worker or stalled; stop the scenario cleanly."""


def _member(machine: str | None, machines: set[str]) -> bool | None:
    """None when either side is unknown (no placement, or no holder machines recorded)."""
    return machine in machines if machine and machines else None


class _Watch:
    """One load's per-poll side effects: signals, pins, S4 avoid, S5 co-land targeting and busy marking."""

    def __init__(self, drv: "Driver", d: spec.Deploy, abort_off_target: bool):
        self.drv, self.d, self.abort = drv, d, abort_off_target
        self.marked: dict[str, str] = {}   # pod id -> machine, while this load is busy under d.busy
        self.pinned: set[str] = set()      # pod ids recorded under d.pin (never released)
        self.released = False
        self.co_landed: bool | None = None
        self.fresh: bool | None = None     # S4: placed on a machine with no copy (None: not judged)
        self.placed: dict = {}   # the pod co_landed was judged on (an aborted job has no workerId)

    def __call__(self, seen: dict[str, dict], status: dict) -> str | None:
        running = status.get("status") in RUNNING
        if self.d.signal and running:
            self.drv._set(self.d.signal)
        placed = sorted((p for p in seen.values() if p.get("machineId")),
                        key=lambda p: phases.epoch(p.get("createdAt")) or 0)
        if self.d.avoid and placed and self.fresh is None:
            self.placed = placed[0]
            if not self._claim_if_fresh() and self.abort:
                return OFF_TARGET
        if self.d.pin:
            for p in placed:
                self._pin(p["id"], p["machineId"], p.get("createdAt"))
            if running:
                self.drv._set(self.d.pin)
        if self.d.co_land and placed and self.co_landed is None:
            self.placed = placed[0]
            self.co_landed = self.placed["machineId"] in self.drv._busy_machines(self.d.co_land)
            if not self.co_landed and self.abort:
                return OFF_TARGET
        # a targeted load that missed its target (last try) stages elsewhere: not busy where it matters
        if self.d.busy and not self.released and self.co_landed is not False:
            for p in placed:
                self._mark(p["id"], p["machineId"])
            if running:
                self.release()
        return None

    def _claim_if_fresh(self) -> bool:
        """Check and claim in one step: parallel peers placed at once must not both take one machine."""
        pid, machine = self.placed["id"], self.placed["machineId"]
        with _BUSY_LOCK:
            self.fresh = machine not in set(self.drv.busy.get(self.d.avoid, {}).values())
            claim = bool(self.d.pin) and (self.fresh or not self.abort)
            if claim:
                self.drv.busy.setdefault(self.d.pin, {})[pid] = machine
        if claim:
            self.pinned.add(pid)
            self.drv._event("pin", tag=self.d.pin, pod_id=pid, machine_id=machine)
        return self.fresh

    def _pin(self, pid: str, machine: str, created: str | None) -> None:
        if pid in self.pinned:
            return
        with _BUSY_LOCK:
            self.drv.busy.setdefault(self.d.pin, {})[pid] = machine
            if created:
                self.drv.busy.setdefault(spec.created_tag(self.d.pin), {})[pid] = created
        self.pinned.add(pid)
        self.drv._event("pin", tag=self.d.pin, pod_id=pid, machine_id=machine)

    def _mark(self, pid: str, machine: str) -> None:
        if pid in self.marked:
            return
        with _BUSY_LOCK:
            self.drv.busy.setdefault(self.d.busy, {})[pid] = machine
        self.marked[pid] = machine
        self.drv._event("busy_on", tag=self.d.busy, pod_id=pid, machine_id=machine)
        self.drv._set(self.d.busy)

    def release(self) -> None:
        """Staging is over (or the load ended): the machine no longer counts as busy for this load."""
        self.released = True
        for pid, machine in self.marked.items():
            with _BUSY_LOCK:
                self.drv.busy.get(self.d.busy, {}).pop(pid, None)
            self.drv._event("busy_off", tag=self.d.busy, pod_id=pid, machine_id=machine)
        self.marked = {}


class Driver:
    def __init__(self, client: Client, *, run_id: str, sink: Callable[[dict], None],
                 now: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 signals: dict[str, threading.Event] | None = None,
                 busy: dict[str, dict[str, str]] | None = None):
        self.rp, self.run_id, self.sink, self.now, self.sleep = client, run_id, sink, now, sleep
        # both shared by every Driver of one run, so S4/S5 arms on separate endpoints can line up:
        # signals by tag; busy = tag -> {pod id: machine}: S5 cold pulls still staging, or the S5 seed's pin
        self.signals = {} if signals is None else signals
        self.busy = {} if busy is None else busy

    def _signal(self, tag: str) -> threading.Event:
        return self.signals.setdefault(tag, threading.Event())

    def _set(self, tag: str) -> None:
        if not self._signal(tag).is_set():
            self._signal(tag).set()
            self._event("signal", tag=tag)

    def _busy_machines(self, tag: str) -> set[str]:
        with _BUSY_LOCK:
            return set(self.busy.get(tag, {}).values())

    # ------------------------------------------------------------ plumbing
    def _emit(self, rec: dict) -> dict:
        rec = {**self._ctx, **rec}
        self.sink(rec)
        return rec

    def _event(self, event: str, **kw) -> None:
        self._emit({"kind": "event", "event": event, "t": self.now(), "t_utc": phases.iso(self.now()), **kw})

    # ---------------------------------------------------------------- run
    def run(self, sc: spec.Scenario) -> ScenarioResult:
        self._ctx = {"run_id": self.run_id, "scenario": sc.sid, "arm": sc.arm, "dc": sc.dc,
                     "gpu": sc.gpu, "model": sc.model}
        self._sc, self._n_eps, self._ep = sc, 0, None
        self._cut_machine: str | None = None   # S3: the interrupted pod's machine, for the redeploy
        self._pinning: spec.Deploy | None = None   # S4L holder: the pin Deploy whose endpoint stays up
        self._known_pods: set[str] = set()
        result = ScenarioResult(ok=True)
        try:
            self._create()
            for i, step in enumerate(sc.steps):
                self._step(self._ep, i, step, result)
        except _Stop as stop:
            result.ok, result.reason = False, str(stop)
        finally:
            self._cleanup()
            self._release_signals(sc)
        return result

    def _release_signals(self, sc: spec.Scenario) -> None:
        """A stopped scenario's endpoint is gone too, so set its Signal tags: waiters must not hang."""
        for step in sc.steps:
            if isinstance(step, spec.Signal):
                self._set(step.tag)

    def _create(self) -> None:
        """A rejected create (S8: bad revision, unreadable repo) is a result, not a crash."""
        try:
            created = self.rp.create(self._sc.endpoint_name(self.run_id, self._n_eps), self._sc)
        except Exception as e:   # noqa: BLE001 - recorded with its message and returned as the result
            self._event("create_failed", error=str(e), error_type=type(e).__name__)
            raise _Stop(f"create_failed: {e}") from e
        self._ep, self._n_eps = created["id"], self._n_eps + 1
        self._ctx |= {"endpoint_id": self._ep, "model_ref": created.get("model_ref")}
        self._event("endpoint_created")

    def _cleanup(self) -> None:
        ep, self._ep = self._ep, None
        if ep is None:   # a failed Recreate already deleted the old one
            return
        try:
            self.rp.set_workers(ep, 0, 0)   # min workers bill while idle: never leave one behind
        finally:
            self.rp.delete(ep)
            self._event("endpoint_deleted")

    def _step(self, ep: str, i: int, step: spec.Step, result: ScenarioResult) -> None:
        match step:
            case spec.Recreate():
                self._cleanup()
                self._create()
            case spec.Deploy():
                self._deploy_tries(i, step, result.loads)
            case spec.Teardown():
                self._teardown(ep)
            case spec.AwaitScaleDown():
                self._wait_no_live_pods(ep, "scale_down")
            case spec.Interrupt():
                self._interrupt(ep, i, step)
            case spec.Await(tag=tag):
                self._await(tag)
            case spec.Idle(seconds=s):
                self.sleep(s)
            case spec.Signal(tag=tag):
                self._set(tag)

    def _await(self, tag: str) -> None:
        ev, deadline = self._signal(tag), self.now() + spec.AWAIT_TIMEOUT_S
        while not ev.is_set():
            if self.now() > deadline:
                raise _Stop(f"await_timeout on {tag}")
            self.sleep(POLL_S)
            self._pin_late_pods()
        self._event("await_done", tag=tag)

    def _pin_late_pods(self) -> None:
        """S4L holder: a min-1 endpoint still places extra pods after its seed job (CA jzi3 12-03, 22:37Z),
        and each stages a copy. Pin them like the deploy's own pods, so peers see the copy machine."""
        if not self._pinning or not self._ep:
            return
        pods = self.rp.pods(self._ep)
        for pid, p in pods.items():
            if pid in self._known_pods or not p.get("machineId"):
                continue
            self._known_pods.add(pid)
            with _BUSY_LOCK:
                self.busy.setdefault(self._pinning.pin, {})[pid] = p["machineId"]
                if p.get("createdAt"):
                    self.busy.setdefault(spec.created_tag(self._pinning.pin), {})[pid] = p["createdAt"]
            self._event("pin", tag=self._pinning.pin, pod_id=pid, machine_id=p["machineId"])
            self._emit({"kind": "pod_only", "step": None, "during": "await", "pod_id": pid,
                        "machine_id": p["machineId"],
                        "pod_created_utc": phases.iso(phases.epoch(p.get("createdAt"))),
                        "pod_last_started_utc": phases.iso(phases.epoch(p.get("lastStartedAt")))})

    # ---------------------------------------------------------- interrupt
    def _interrupt(self, ep: str, i: int, step: spec.Interrupt) -> None:
        stale = set(self.rp.pods(ep))
        self.rp.set_workers_max(ep, 1)
        submitted = self.now()
        jid = self.rp.submit(ep, {"hold_s": spec.MEASURE_HOLD_S})
        pod = self._first_new_pod(ep, jid, submitted, stale)
        created = phases.epoch(pod.get("createdAt")) or self.now()
        cut_at = max(created, submitted) + step.after_s
        while self.now() < cut_at:
            self.sleep(min(INTERRUPT_POLL_S, cut_at - self.now()))
        # lastStartedAt is set at pod create, so only the handler taking the job proves the container is up
        job_status = self.rp.status(ep, jid).get("status")
        self.rp.set_workers_max(ep, 0)
        self.rp.cancel(ep, jid)
        cut = self.now()
        now_pod = self.rp.pods(ep).get(pod["id"]) or pod
        started = phases.epoch(now_pod.get("lastStartedAt"))
        self._cut_machine = now_pod.get("machineId") or pod.get("machineId")
        self._emit({"kind": "interrupt", "step": i, "after_s": step.after_s, "job_id": jid,
                    "pod_id": pod["id"], "machine_id": self._cut_machine,
                    "submitted_utc": phases.iso(submitted), "pod_created_utc": phases.iso(created),
                    "teardown_utc": phases.iso(cut), "pod_last_started_utc": phases.iso(started),
                    "teardown_after_pod_s": round(cut - created, 1), "job_status_at_teardown": job_status,
                    # True: the copy was already staged, so this round is an S2 round, not S3
                    "container_started_before_teardown": job_status in RUNNING})
        self._wait_no_live_pods(ep, "teardown")

    def _first_new_pod(self, ep: str, jid: str, submitted: float, stale: set[str]) -> dict:
        while True:
            new = [p for k, p in self.rp.pods(ep).items() if k not in stale]
            if new:
                return min(new, key=lambda p: phases.epoch(p.get("createdAt")) or 0)
            if self.now() - submitted > spec.ABANDON_S:
                self.rp.cancel(ep, jid)
                self._event("interrupt_no_worker")
                raise _Stop("no_worker before interrupt")
            self.sleep(INTERRUPT_POLL_S)

    def _wait_no_live_pods(self, ep: str, what: str) -> None:
        deadline = self.now() + spec.TEARDOWN_TIMEOUT_S
        while self.now() < deadline:
            if all(p["desiredStatus"] in GONE for p in self.rp.pods(ep).values()):
                self._event(f"{what}_done")
                return
            self.sleep(POLL_S)
        self._event(f"{what}_timeout", live=[k for k, p in self.rp.pods(ep).items() if p["desiredStatus"] not in GONE])

    def _teardown(self, ep: str) -> None:
        self.rp.set_workers(ep, 0, 0)
        self._wait_no_live_pods(ep, "teardown")

    # ------------------------------------------------------------- deploy
    def _deploy_tries(self, i: int, d: spec.Deploy, loads: list[dict]) -> None:
        """One load, or up to d.tries placements when it targets busy machines (S5 warm). A miss is
        aborted at placement, torn down, and redeployed on a fresh endpoint; the last try always runs."""
        if d.workers_min:
            loads.extend(self._deploy_min(self._ep, i, d, loads))
            return
        for attempt in range(1, d.tries + 1):
            rec = self._deploy(self._ep, i, d, loads, attempt=attempt, abort_off_target=attempt < d.tries)
            loads.append(rec)
            if rec["failure"] != OFF_TARGET:
                return
            self._teardown(self._ep)
            self._cleanup()
            self._create()

    def _deploy(self, ep: str, i: int, d: spec.Deploy, prev: list[dict], *,
                attempt: int = 1, abort_off_target: bool = False) -> dict:
        stale = set(self.rp.pods(ep))          # pods listed from earlier rounds are not this load's
        if d.scale_up:
            self.rp.set_workers_max(ep, 1)
        submitted = self.now()
        jid = self.rp.submit(ep, {"hold_s": d.hold_s})
        watch = _Watch(self, d, abort_off_target)
        try:
            status, seen, failure = self._poll(ep, jid, submitted, stale, watch, d.timeout_s)
        finally:
            watch.release()   # a stopped or failed cold load must not stay busy for the warm arm
        wid = status.get("workerId") or ""
        # a worker stopped by idle timeout restarts under its old pod id, so it is in `stale`
        pod = seen.get(wid) or (self.rp.pods(ep).get(wid, {}) if wid in stale else {}) or watch.placed
        rec = phases.load_record(submitted=submitted, status={"id": jid, **status}, pod=pod,
                                 done_seen=self.now(), no_worker=failure == "no_worker")
        last = next((r["machine_id"] for r in reversed(prev) if r.get("machine_id")), self._cut_machine)
        rec |= {"role": d.role, "step": i, "hold_s": d.hold_s, "failure": failure,
                # resumed = an earlier worker restarted (same pod id), not a new pod placed for this load
                "resumed": bool(rec["pod_reused"] or rec["pod_id"] in {r["pod_id"] for r in prev if r.get("pod_id")}),
                "same_machine_as_prev": (rec["machine_id"] == last) if last and rec["machine_id"] else None,
                "attempt": attempt,
                # S5 warm: placed on a machine where a cold pull was still staging (None: not targeted)
                "co_landed": watch.co_landed if d.co_land else None,
                # S4 peer: placed on a machine holding no copy (not the holder's, not an earlier peer's)
                "fresh_machine": watch.fresh if d.avoid else None}
        if failure == OFF_TARGET:
            rec |= {"outcome": OFF_TARGET, "outcome_estimated": False, "outcome_rule": None}
        rec = self._emit(rec)
        for pid, p in seen.items():
            if pid != rec["pod_id"]:
                self._emit({"kind": "pod_only", "step": i, "pod_id": pid, "machine_id": p.get("machineId"),
                            "pod_created_utc": phases.iso(phases.epoch(p.get("createdAt"))),
                            "pod_last_started_utc": phases.iso(phases.epoch(p.get("lastStartedAt")))})
        if failure and failure != OFF_TARGET:
            raise _Stop(f"{failure} at step {i} ({rec['outcome']})")
        return rec

    def _deploy_min(self, ep: str, i: int, d: spec.Deploy, prev: list[dict]) -> list[dict]:
        """workersMin = workersMax = n with n jobs, one per worker; every worker reports its copy. With
        d.spread_from, one more worker + job if all placed workers sit on machines holding the model."""
        stale = set(self.rp.pods(ep))
        self.rp.set_workers(ep, d.workers_min, d.workers_min)
        submitted = self.now()
        jids = [self.rp.submit(ep, {"hold_s": d.hold_s}) for _ in range(d.workers_min)]
        seen, finals, failure = self._poll_min(ep, d, submitted, stale, jids)
        recs = self._min_records(i, d, prev, submitted, jids, seen, finals, failure)
        failure = failure or next((r["failure"] for r in recs if r["failure"]), None)
        if failure:
            raise _Stop(f"{failure} at step {i}")
        return recs

    def _poll_min(self, ep: str, d: spec.Deploy, submitted: float, stale: set[str],
                  jids: list[str]) -> tuple[dict, dict, str | None]:
        """Poll every job until all are done (jids may grow by one spread worker). Returns
        (pods by id, job id -> (final status, done time), failure or None)."""
        watch, seen, finals, workers = _Watch(self, d, False), {}, {}, {}
        clocks, spread, failure = {"live": None, "throttled": None}, False, None
        while len(finals) < len(jids):
            self.sleep(POLL_S)
            seen |= {k: v for k, v in self.rp.pods(ep).items() if k not in stale}
            for j in jids:
                if j in finals:
                    continue
                st = self.rp.status(ep, j)
                if st.get("workerId"):
                    workers[j] = st["workerId"]
                if st.get("status") in DONE:
                    finals[j] = (st, self.now())
            watch(seen, finals[jids[0]][0] if jids[0] in finals else self.rp.status(ep, jids[0]))
            if d.spread_from and not spread and self._jobs_on_copies(seen, workers, len(jids), d.spread_from):
                spread = True
                self.rp.set_workers(ep, len(jids) + 1, len(jids) + 1)
                jids.append(self.rp.submit(ep, {"hold_s": d.hold_s}))
                self._event("spread_extra_worker", workers=len(jids))
            t = self.now()
            self._tick(clocks, t, seen, self.rp.workers(ep))
            failure = self._failure(t, submitted, clocks, d.timeout_s)
            if failure:
                for j in (j for j in jids if j not in finals):
                    self.rp.cancel(ep, j)
                    finals[j] = ({**self.rp.status(ep, j), "id": j, "status": "CANCELLED"}, t)
        return seen, finals, failure

    def _min_records(self, i: int, d: spec.Deploy, prev: list[dict], submitted: float, jids: list[str],
                     seen: dict, finals: dict, failure: str | None) -> list[dict]:
        copies = self._busy_machines(d.spread_from) if d.spread_from else set()
        seed = self._busy_machines(spec.seed_tag(d.spread_from)) if d.spread_from else set()
        prev_pods = {r["pod_id"] for r in prev if r.get("pod_id")}
        recs, used = [], set()
        for k, j in enumerate(jids):
            st, done_t = finals[j]
            wid = st.get("workerId") or ""
            used.add(wid)
            rec = phases.load_record(submitted=submitted, status={"id": j, **st}, pod=seen.get(wid) or {},
                                     done_seen=done_t, no_worker=failure == "no_worker")
            job_failure = failure or (None if st.get("status") == "COMPLETED" else f"job_{str(st.get('status')).lower()}")
            rec |= {"role": d.role, "step": i, "hold_s": d.hold_s, "failure": job_failure, "attempt": 1,
                    "job_index": k, "workers_min": len(jids),
                    "resumed": bool(rec["pod_reused"] or rec["pod_id"] in prev_pods),
                    "same_machine_as_prev": None, "co_landed": None, "fresh_machine": None,
                    # the peer proof: a worker on no copy machine had to pull it. Seed = the machine that ran
                    # the holder's job; copies add the holder endpoint's jobless pods (they stage a copy too)
                    "same_machine_as_holder": _member(rec["machine_id"], seed),
                    "on_copy_machine": _member(rec["machine_id"], copies),
                    "on_pilot": spec.on_pilot(self._sc.dc, rec["machine_id"])}
            rec |= self._staged_by(rec, d, seen)
            recs.append(self._emit(rec))
        for pid, p in seen.items():
            if pid not in used:   # a worker that took no job (e.g. still staging when the jobs ended)
                self._emit({"kind": "pod_only", "step": i, "pod_id": pid, "machine_id": p.get("machineId"),
                            "same_machine_as_holder": _member(p.get("machineId"), seed),
                            "on_copy_machine": _member(p.get("machineId"), copies),
                            "on_pilot": spec.on_pilot(self._sc.dc, p.get("machineId")),
                            "pod_created_utc": phases.iso(phases.epoch(p.get("createdAt"))),
                            "pod_last_started_utc": phases.iso(phases.epoch(p.get("lastStartedAt")))})
        if d.pin:
            with _BUSY_LOCK:
                self.busy[spec.seed_tag(d.pin)] = {r["pod_id"]: r["machine_id"] for r in recs if r["machine_id"]}
            self._pinning, self._known_pods = d, set(seen)
        return recs

    def _staged_by(self, rec: dict, d: spec.Deploy, seen: dict) -> dict:
        """Off the seed machine, the earliest other pod (holder copy pod or this endpoint's) created on the
        same machine before this load's pod: its pull staged the copy, so this load's staging_s is not a
        pull time (MTL 4uof 12-03: the holder's jobless pod pulled from origin first)."""
        if not d.spread_from or rec["same_machine_as_holder"] is not False or not rec["machine_id"]:
            return {"copy_staged_by": None}
        mine = phases.epoch(rec["phases_utc"].get("pod_created"))
        with _BUSY_LOCK:
            holder = dict(self.busy.get(d.spread_from, {}))
            created = dict(self.busy.get(spec.created_tag(d.spread_from), {}))
        pods = {pid: (m, phases.epoch(created.get(pid))) for pid, m in holder.items()}
        pods |= {pid: (p.get("machineId"), phases.epoch(p.get("createdAt"))) for pid, p in seen.items()}
        earlier = sorted((t, pid) for pid, (m, t) in pods.items()
                         if pid != rec["pod_id"] and m == rec["machine_id"] and t is not None
                         and mine is not None and t < mine)
        if not earlier:
            return {"copy_staged_by": None}
        return {"copy_staged_by": earlier[0][1], "outcome": "staged_by_other_pod",
                "outcome_estimated": False, "outcome_rule": None}

    def _jobs_on_copies(self, seen: dict[str, dict], workers: dict[str, str], n: int, tag: str) -> bool:
        """Every job has a worker and each sits on a machine with a copy: no job can measure a peer pull.
        Judged on job workers, not all pods: a jobless pod off the copies (MO-1 12-03) measures nothing."""
        machines = [seen.get(w, {}).get("machineId") for w in workers.values()]
        return len(machines) >= n and all(machines) and set(machines) <= self._busy_machines(tag)

    def _poll(self, ep: str, jid: str, submitted: float, stale: set[str],
              watch: Callable[[dict, dict], str | None],
              timeout_s: float = spec.ROUND_TIMEOUT_S) -> tuple[dict, dict, str | None]:
        """(final status, this load's pods by id, failure or None). `watch` sees every poll and may abort."""
        seen: dict[str, dict] = {}
        clocks = {"live": None, "throttled": None}   # first-seen times; live None = nothing placed yet
        while True:
            self.sleep(POLL_S)
            seen |= {k: v for k, v in self.rp.pods(ep).items() if k not in stale}
            status = self.rp.status(ep, jid)
            aborted = watch(seen, status)
            if aborted:
                self.rp.cancel(ep, jid)
                return {**status, "status": "CANCELLED"}, seen, aborted
            if status.get("status") in DONE:
                return status, seen, None if status["status"] == "COMPLETED" else "job_" + status["status"].lower()
            t = self.now()
            self._tick(clocks, t, seen, self.rp.workers(ep))
            failure = self._failure(t, submitted, clocks, timeout_s)
            if failure:
                self.rp.cancel(ep, jid)
                return {**status, "status": "CANCELLED"}, seen, failure

    @staticmethod
    def _tick(clocks: dict, t: float, seen: dict, workers: dict) -> None:
        """A staging or GPU-waiting pod is listed EXITED; /health is the truth on whether it is alive."""
        live = sum(workers.get(k, 0) for k in LIVE_WORKERS) or any(p["desiredStatus"] not in GONE for p in seen.values())
        placed = bool(seen or live or workers.get("throttled"))
        if live or (placed and clocks["live"] is None):
            clocks["live"] = t   # stall clock starts when the worker first shows up
        if workers.get("throttled") and not live:
            clocks["throttled"] = clocks["throttled"] or t
        else:
            clocks["throttled"] = None

    @staticmethod
    def _failure(t: float, submitted: float, clocks: dict, timeout_s: float) -> str | None:
        if clocks["live"] is None and t - submitted > spec.ABANDON_S:
            return "no_worker"
        if clocks["throttled"] is not None and t - clocks["throttled"] > spec.THROTTLE_S:
            return "throttled"
        if clocks["live"] is not None and clocks["throttled"] is None and t - clocks["live"] > spec.STALL_S:
            return "stall"
        if t - submitted > timeout_s:
            return "timeout"
        return None
