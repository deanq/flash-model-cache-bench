"""Scenario specs: one variable per scenario, expressed as an ordered list of steps.

A scenario runs on ONE endpoint pinned to one DC and one GPU pool, with ONE worker.
Each Deploy step is one load (one record). Steps are data; mscache.driver executes them.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

NAME_PREFIX = "msc-"
# handler ready + 2 min: the host reports the copy DEPLOYED before teardown, so LRU keeps it
READY_HOLD_S = 120
MEASURE_HOLD_S = 10
# no pod and no /health worker this long = no capacity. TX-3 placed a pod 470 s after submit on 11-22,
# and the program rule is "no workers for 15 min = stop"
ABANDON_S = 900
# a pod staging a large model is not RUNNING yet; only all-pods-exited this long counts as a stall
STALL_S = 600
# worker placed but waiting for a free GPU on its machine; the program rule is "no workers for 15 min = stop"
THROTTLE_S = 900
ROUND_TIMEOUT_S = 30 * 60
TEARDOWN_TIMEOUT_S = 600
SETTLE_S = 60
IDLE_TIMEOUT_S = 5
# endpoint executionTimeout: caps a hung job (staging is before exec). Every hold must end a margin
# inside it: 12-01 MO-1 a 600 s holder hold on a 600 s timeout failed the holder
JOB_TIMEOUT_S = 600
JOB_TIMEOUT_MARGIN_S = 60
# S4 holder keeps its worker up while peer1 places and pulls from it (placement + up to 2 aborted tries
# + a ~65 GB peer pull at the 11-22 ~110 MB/s), so peer1 measures a peer whose holder is alive
S4_HOLD_S = JOB_TIMEOUT_S - JOB_TIMEOUT_MARGIN_S
# 11-25 MO-1: all 3 peers landed on the holder's machine (a local copy, not a peer pull). Placement
# ignores the cache, so a peer placed on a machine that holds the model is aborted and redeployed
S4_AVOID_TRIES = 3
# machines with modelstore_peer_direct on (12-03 14:36Z, from the main Mac). A worker elsewhere proves
# nothing for LAN-direct: klaj0h4h6kp4 is a TX-3 host outside the pilot; wzxil4huommi silent 24 h on 12-03
PEER_DIRECT_PILOT = {"US-TX-3": frozenset(
    "05qzjj6m1fsj 0jyg8ayb8i7t 1iz12xsm03js 25e7vv8cmpt7 358f3ko027z4 4860e1ddw8zs 4mvlyoc5q63s 623znmsa5z2x "
    "6ej1wzbcjdu7 6h5xl2ssmcae 6zjmttmbj7ep 7sfcf353x00b 7vmo7zjgbayu c12ndyqrhs58 cx4ypigzuuv6 eg6sjgyd3py4 "
    "fwb8o4tcz9hl hyxm0zlqt334 ies3865j9c4m jhbq8ovdls0n kpctc9aclwu8 no11ekl9xe5x pewckdxli0pl rhtnut95583o "
    "s1ftvgwynnss wzxil4huommi".split())}


def on_pilot(dc: str, machine: str | None) -> bool | None:
    """True/False for a placed machine in a DC with a peer-direct pilot; None otherwise."""
    pilot = PEER_DIRECT_PILOT.get(dc)
    return machine in pilot if pilot is not None and machine else None


# S4L peer endpoint: one worker expected on the holder's machine (model affinity), one spread off it
S4L_SPREAD_WORKERS = 2
# S4L: the peer endpoint's jobs hold their workers this long, so the worker on the holder's machine (cached,
# up first) is still busy when the second job is queued and that job waits for the off-holder worker
S4L_PEER_HOLD_S = JOB_TIMEOUT_S - JOB_TIMEOUT_MARGIN_S
# S5+: after the first cold pull lands on the seed's machine, the others get this long before warm deploys
S5_WARM_DELAY_S = 30
# the customer path cannot pin a machine, so cold pulls and the warm measure redeploy until they land on
# the seed's machine. 3 placements bound the extra spend (a miss is aborted at its first poll)
S5_CO_LAND_TRIES = 3
# 11-25 MO-1 l40s: a cold 72B pull and the warm load queued behind it both hit the 30 min round timeout;
# the wait itself is the S5 finding, so S5 loads get longer before they count as failed
S5_ROUND_TIMEOUT_S = 45 * 60
AWAIT_TIMEOUT_S = ROUND_TIMEOUT_S
SIZES = ("small", "medium", "large")   # <10 GB, 20-40 GB, 100+ GB
# org/name, optionally :revision (S8 points one at a commit that does not exist)
_REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+(:[\w.-]+)?$")


def dc_prefix(dc: str) -> str:
    """Every endpoint name of a DC starts with this (US-MO-1 -> msc-mo1-), so leftovers scope to one DC."""
    return f"{NAME_PREFIX}{dc.lower().replace('us-', '').replace('-', '')}-"


@dataclass(frozen=True)
class Gpu:
    pool: str
    usd_per_h: float           # serverless price from GET /v2/catalog/gpus, 2026-11-21 (the dearest pool's)
    excluded: tuple[str, ...] = ()
    extra_pools: tuple[str, ...] = ()

    @property
    def pools(self) -> list[str]:
        return [self.pool, *self.extra_pools]


_L40S_SIBLINGS = ("NVIDIA L40", "NVIDIA RTX 6000 Ada Generation",
                  "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb")


# narrow pools only: one GPU type per scenario keeps placement a constant, not a variable
GPUS = {
    "a40": Gpu("AMPERE_48", 1.22),
    "l40s": Gpu("ADA_48_PRO", 1.89, _L40S_SIBLINGS),
    "4090": Gpu("ADA_24", 1.34),
    "a100": Gpu("AMPERE_80", 2.99),
    "h100": Gpu("ADA_80_PRO", 5.89),
    "l4": Gpu("AMPERE_24", 0.75),
    # US-TX-3 serverless: 4090 + L40S machines (11-16 probe placed on br-tx-4090 hosts; 11-22 l40s placed,
    # 4090-only got no worker). Both types widen placement; the GPU type is not what a peer test measures
    "4090l40s": Gpu("ADA_24", 1.89, _L40S_SIBLINGS, extra_pools=("ADA_48_PRO",)),
    # CA-MTL-1 12-03 (DD): 10.2.6, the /24 of every customer holder, is A40 + RTX A5000 only (H100 is on
    # 10.2.10/.11 and cross-/24 peer pulls are dropped). Both pools carry other types: excluded
    "a40a5000": Gpu("AMPERE_48", 1.22, ("NVIDIA RTX A6000", "NVIDIA GeForce RTX 3090", "NVIDIA L4",
                                        "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb"),
                    extra_pools=("AMPERE_24",)),
}


@dataclass(frozen=True)
class Deploy:
    role: str                  # "seed" (warms, not measured), "measure", "cold" (first pull) or "failure"
    hold_s: int
    scale_up: bool = True      # False: workersMax stays put, the job itself triggers scale-from-zero
    signal: str | None = None  # set this tag once the job is running (handler up, copy on the host)
    # S5: while this load stages, its machine is busy under the tag (and the tag is signalled at placement)
    busy: str | None = None
    # S5: target the machines busy under the tag; a load placed elsewhere is aborted and redeployed on a
    # fresh endpoint, up to `tries` placements (the last one runs whatever machine it lands on)
    co_land: str | None = None
    tries: int = 1
    # S5: record this load's machine under the tag for others to co_land on (kept after the load ends);
    # the tag is signalled once the job is running (the copy is staged on that machine)
    pin: str | None = None
    # S4: the inverse of co_land: a load placed on a machine recorded under this tag is aborted and
    # redeployed (up to `tries`); with pin set to the same tag, an accepted load claims its machine too
    avoid: str | None = None
    # >0: the endpoint runs this many workers (workersMin = workersMax = n) and gets n jobs, so every
    # worker reports its staged copy. Min workers stay up after their jobs until a Teardown (set to 0)
    workers_min: int = 0
    # with workers_min: if every placed worker lands on a machine recorded under this tag (placement
    # favours a machine assigned the model), add one more worker and job, once
    spread_from: str | None = None
    timeout_s: int = ROUND_TIMEOUT_S


@dataclass(frozen=True)
class Teardown:
    """workersMin and workersMax 0, then wait until no pod is live (the copy's last pod has left)."""


@dataclass(frozen=True)
class AwaitScaleDown:
    """Leave workersMax alone; wait until idle timeout has removed every pod."""


@dataclass(frozen=True)
class Recreate:
    """Delete the endpoint and create a fresh one (same DC, GPU pool, model). ai-api resumes a stopped
    worker (same pod id, same machine) before placing a new one, so only a new endpoint guarantees
    the next load is a NEW worker and measures LRU retention, not a resume."""


@dataclass(frozen=True)
class Interrupt:
    """S3: submit, then tear down `after_s` after pod_created (the copy is staged before the container
    starts, so container start cannot anchor a mid-download teardown). Records whether the container
    had started by then; if it had, the round is an S2 round, not S3."""
    after_s: int


@dataclass(frozen=True)
class Await:
    """Wait (endpoint at 0 workers, $0) until another scenario's Deploy sets the tag (Deploy.signal at
    job start, Deploy.busy at placement, Deploy.pin at job start); AWAIT_TIMEOUT_S ends it."""
    tag: str


@dataclass(frozen=True)
class Idle:
    seconds: int


@dataclass(frozen=True)
class Signal:
    """Set a tag for other scenarios' Await (S4: the holder's worker has left)."""
    tag: str


Step = Deploy | Teardown | AwaitScaleDown | Recreate | Interrupt | Await | Idle | Signal


@dataclass(frozen=True)
class Scenario:
    sid: str
    arm: str
    dc: str
    gpu: str
    model: str
    steps: tuple[Step, ...]
    name_tag: str = ""   # set when one run deploys the same sid/arm more than once (S4L: one per model)

    def __post_init__(self):
        if self.gpu not in GPUS:
            raise ValueError(f"unknown gpu {self.gpu!r}; one of {sorted(GPUS)}")
        if not _REPO.match(self.model):
            raise ValueError(f"model must be an HF repo id like org/name, got {self.model!r}")

    def endpoint_name(self, run_id: str, n: int = 0) -> str:
        """n > 0 names the n-th recreated endpoint of the scenario."""
        suffix = f"-{n}" if n else ""
        tag = f"-{self.name_tag}" if self.name_tag else ""
        return f"{dc_prefix(self.dc)}{self.sid.lower()}{self.arm}-{self.gpu}{tag}-{run_id}"[:60 - len(suffix)] + suffix

    @property
    def deploys(self) -> list[Deploy]:
        return [s for s in self.steps if isinstance(s, Deploy)]


def fresh_redeploy(gap_s: int, hold_s: int = READY_HOLD_S) -> list[Step]:
    """Teardown, new endpoint, gap, deploy: the redeploy is a new worker (for S2, S3, S10)."""
    return [Teardown(), Recreate(), Idle(gap_s), Deploy("measure", hold_s)]


def s2(*, dc: str, gpu: str, model: str, gap_s: int, repeats: int = 3) -> Scenario:
    """Warm reuse after teardown: seed, then [teardown, new endpoint, idle gap, redeploy] x repeats."""
    steps: list[Step] = [Deploy("seed", READY_HOLD_S)]
    for _ in range(repeats):
        steps += fresh_redeploy(gap_s)
    return Scenario("S2", f"gap{gap_s}", dc, gpu, model, tuple(steps))


def s9(*, dc: str, gpu: str, model: str, repeats: int = 3) -> Scenario:
    """Scale-from-zero on a cached model: workersMax stays 1, idle timeout removes the worker."""
    steps: list[Step] = [Deploy("seed", READY_HOLD_S)]
    for _ in range(repeats):
        steps += [AwaitScaleDown(), Idle(SETTLE_S), Deploy("measure", MEASURE_HOLD_S, scale_up=False)]
    return Scenario("S9", "", dc, gpu, model, tuple(steps))


def s1(*, dc: str, gpu: str, model: str) -> Scenario:
    """Cold first pull of a model never seen in the DC (seeds of other scenarios are S1 samples too)."""
    return Scenario("S1", "", dc, gpu, model, (Deploy("cold", READY_HOLD_S),))


def s3(*, dc: str, gpu: str, model: str, after_s: int) -> Scenario:
    """Short-round teardown at pod_created + after_s on a 100+ GB model, then an immediate redeploy on a
    new endpoint: does it wait on the first download, or pull the same bytes twice?"""
    steps = (Interrupt(after_s), Recreate(), Deploy("measure", READY_HOLD_S))
    return Scenario("S3", f"t{after_s}", dc, gpu, model, steps)


def s7(*, dc: str, gpu: str, model: str, size: str) -> Scenario:
    """Size spread: cold pull, then one cached redeploy on a new endpoint (S2 covers cached repeats)."""
    if size not in SIZES:
        raise ValueError(f"size must be one of {SIZES}, got {size!r}")
    steps = (Deploy("cold", READY_HOLD_S), *fresh_redeploy(60))
    return Scenario("S7", size, dc, gpu, model, steps)


def s10(*, dc: str, gpu: str, model: str, repeats: int = 3) -> Scenario:
    """Teardown then immediate redeploy (no gap) on a new endpoint: does the new worker start cleanly?"""
    steps: list[Step] = [Deploy("seed", READY_HOLD_S)]
    for _ in range(repeats):
        steps += fresh_redeploy(0)
    return Scenario("S10", "", dc, gpu, model, tuple(steps))


def s8(*, dc: str, gpu: str, model: str, arm: str) -> Scenario:
    """Failure path: an unreadable (gated/private) repo or a revision that does not exist.
    Measures time to failure and the error shown; a rejected create is a result too."""
    return Scenario("S8", arm, dc, gpu, model, (Deploy("failure", MEASURE_HOLD_S),))


def s4(*, dc: str, gpu: str, model: str, peers: int = 3) -> list[Scenario]:
    """Peer vs origin, with peer pulls forced. The holder pulls the model and pins its machine. peer1
    deploys once the holder's copy is staged, while the holder is still up: one peer, one holder.
    After peer1 is staged and the holder's worker has left, the other peers deploy together: the
    retained copies serve 2 peers at once. Every peer must land on a machine with no copy (not the
    holder's, not an earlier peer's), else it is aborted and redeployed. Run in peer-live DCs only;
    the host-log join says peer or origin per blob."""
    home, first, gone = f"S4home:{model}", f"S4peer1:{model}", f"S4gone:{model}"
    holder = Scenario("S4", "holder", dc, gpu, model, (Deploy("seed", S4_HOLD_S, pin=home), Teardown(), Signal(gone)))

    def peer(signal: str | None = None) -> Deploy:
        return Deploy("measure", READY_HOLD_S, avoid=home, pin=home, tries=S4_AVOID_TRIES, signal=signal)
    rest = [Scenario("S4", f"peer{n}", dc, gpu, model, (Await(first), Await(gone), peer()))
            for n in range(2, peers + 1)]
    return [holder, Scenario("S4", "peer1", dc, gpu, model, (Await(home), peer(first))), *rest]


def s5(*, dc: str, gpu: str, cold: list[str], warm: str | None = None) -> list[Scenario]:
    """Slot contention: cold pulls of different large models at once (they co-land, as in the pilot).
    S5+ (warm given): a cached model redeploys while cold pulls hold its machine's download slots.
    11-25: seeding warm after the cold pulls queued the seed behind them, so the measure came too late.
    Now the warm seed goes first and pins its machine; once its copy is staged the cold pulls redeploy
    until they land there (marking it busy while they stage), then the warm measure redeploys until it
    lands on a machine still busy. Every load records attempt + co_landed."""
    if warm is None:
        return [Scenario("S5", f"cold{n}", dc, gpu, m, (Deploy("cold", READY_HOLD_S),))
                for n, m in enumerate(cold, 1)]
    home, busy = f"S5home:{warm}", f"S5:{warm}"
    warm_sc = Scenario("S5", "warm", dc, gpu, warm,
                       (Deploy("seed", READY_HOLD_S, pin=home, timeout_s=S5_ROUND_TIMEOUT_S),
                        Teardown(), Recreate(), Await(busy), Idle(S5_WARM_DELAY_S),
                        Deploy("measure", READY_HOLD_S, co_land=busy, tries=S5_CO_LAND_TRIES,
                               timeout_s=S5_ROUND_TIMEOUT_S)))
    colds = [Scenario("S5", f"cold{n}", dc, gpu, m,
                      (Await(home), Deploy("cold", READY_HOLD_S, busy=busy, co_land=home, tries=S5_CO_LAND_TRIES,
                                           timeout_s=S5_ROUND_TIMEOUT_S)))
             for n, m in enumerate(cold, 1)]
    return [warm_sc, *colds]


def created_tag(pin: str) -> str:
    """Busy-table key for when each pinned pod was created ({pod id: ISO UTC}): a peer load on a machine
    where an earlier pod staged the copy measures that pod's pull, not its own (MTL 4uof 12-03)."""
    return f"{pin}#created"


def seed_tag(pin: str) -> str:
    """Busy-table key for the machine(s) whose pod ran the pinned seed job (the pin tag itself also holds
    the machines of the endpoint's jobless pods, which stage a copy too)."""
    return f"{pin}#seed"


def s4lan(*, dc: str, gpu: str, model: str) -> list[Scenario]:
    """LAN-direct peer proof (12-03, TX-3 pilot hosts). The holder pulls the model on a min-1 endpoint and
    STAYS UP (graphql unassigns the model when its last pod ends unless LRU covers the DC). Once its copy is
    staged, a second endpoint runs workersMin 2: placement puts one worker on the holder's machine, worker
    spread moves the other off it, and that one pulls from the holder. Both endpoints come down after the
    peer endpoint's jobs end. Host logs say lan or nebula per blob."""
    home, done = f"S4Lhome:{model}", f"S4Ldone:{model}"
    tag = hashlib.sha1(model.encode()).hexdigest()[:6]   # serial batches: one name per model
    holder = Scenario("S4L", "holder", dc, gpu, model,
                      (Deploy("seed", READY_HOLD_S, pin=home, workers_min=1), Await(done), Teardown()), tag)
    peer = Scenario("S4L", "peer", dc, gpu, model,
                    (Await(home), Deploy("measure", S4L_PEER_HOLD_S, workers_min=S4L_SPREAD_WORKERS,
                                         spread_from=home), Signal(done)), tag)
    return [holder, peer]


S4X_WORKERS = 3   # more workers, better odds one lands off the customer holders' machines


def s4peer_only(*, dc: str, gpu: str, model: str) -> Scenario:
    """Peer pull from a real customer holder (CA-MTL-1 12-03): a model customers already hold on the DC's
    big /24, no holder of our own. One endpoint runs S4X_WORKERS workers with one job each; placement may
    put them on holder machines (local copy), so the host-log join decides which ones pulled from a peer."""
    tag = hashlib.sha1(model.encode()).hexdigest()[:6]
    return Scenario("S4X", "peer", dc, gpu, model,
                    (Deploy("measure", S4L_PEER_HOLD_S, workers_min=S4X_WORKERS), Teardown()), tag)
