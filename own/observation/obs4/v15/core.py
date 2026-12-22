"""Single-owner streaming session. Only push/flush perform work."""

import hashlib
import time
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from . import spatial as sp
from .context import Bank, Context, Transcript, voice
from .verify import Proposal, Verifier

HOP = 3840
LIMIT = 5120


@dataclass
class Config:
    ref: int = 0
    held: tuple = (12, 15)
    phase: tuple = (1, 7, 8, 14)
    k: int = 4
    width: int = 64
    hidden: int = 96
    max_tracks: int = 32
    queue: int = 4
    seed: int = 42
    deadline_ms: float = 400
    budget_ms: float = 80
    threshold: float = 0.5
    miss_threshold: float = 0.5
    solo: float = 0.85
    quiet: float = 0.08
    recycle: float = 0.38
    identity: float = 0.72
    min_gain: float = 0.02
    min_phase: float = 0.2
    min_speech: float = 0.4
    max_copy: float = 0.88
    max_level_error_db: float = 20.0
    max_other_loss_db: float = 1.0
    max_leakage: float = 0.5
    duplicate_lag: int = 16
    max_delay_error: int = 2
    delay_search: int = 16
    max_damage: float = 0.1
    max_false: float = 0.2
    min_confidence: float = 0.0
    loading: float = 0.02
    context_limit: float = 0.12
    selector: str = "dynamic"
    policy: str = "enhanced"
    detector: str = "full"
    context: str = "none"
    verification: str = "held"
    baseline: str = "das"
    residual_only: bool = False
    paced: bool = False
    debug: bool = False

    def groups(self, m):
        if any(
            type(v) is not bool for v in (self.debug, self.paced, self.residual_only)
        ):
            raise ValueError("boolean configuration")
        for value, choices in [
            (self.verification, ("none", "same", "held", "past")),
            (self.policy, ("skip", "basic", "enhanced", "adaptive", "unbounded")),
            (self.selector, ("fixed", "random", "snr", "all", "dynamic")),
            (self.baseline, ("das", "mvdr")),
            (
                self.detector,
                (
                    "off",
                    "probe",
                    "activity",
                    "simple",
                    "acoustic",
                    "traditional",
                    "phase",
                    "residual",
                    "no_residual",
                    "full",
                ),
            ),
            (self.context, ("none", "turn", "text", "shuffle")),
        ]:
            if value not in choices:
                raise ValueError(value)
        if (
            not 0 < self.threshold <= 1
            or not 0 < self.miss_threshold <= 1
            or self.loading <= 0
        ):
            raise ValueError("invalid thresholds")
        for value in (
            self.ref,
            *self.held,
            *self.phase,
            self.queue,
            self.k,
            self.duplicate_lag,
            self.max_delay_error,
            self.delay_search,
            self.max_tracks,
            self.width,
            self.hidden,
            self.seed,
        ):
            if type(value) is not int or value < 0:
                raise ValueError("integer configuration")
        for value in (
            self.solo,
            self.quiet,
            self.min_confidence,
            self.identity,
            self.max_copy,
            self.max_leakage,
            self.min_phase,
            self.min_gain,
            self.min_speech,
            self.max_damage,
            self.max_false,
            self.context_limit,
            self.recycle,
        ):
            if not 0 <= value <= 1:
                raise ValueError("probability configuration")
        if not all(
            np.isfinite(t) and t > 0
            for t in (self.deadline_ms, self.budget_ms, self.loading)
        ):
            raise ValueError("budget/loading")
        if not all(
            np.isfinite(t) and t >= 0
            for t in (self.max_level_error_db, self.max_other_loss_db)
        ):
            raise ValueError("invalid waveform criteria")
        ids = set(range(m))
        v = set(self.held)
        if (
            self.ref not in ids - v
            or len(v) != len(self.held)
            or not v <= ids
            or not set(self.phase) <= ids - v
            or len(set(self.phase)) != len(self.phase)
            or not 3 <= len(self.phase) <= 8
            or not 2 <= self.k <= m - len(v)
            or self.queue < 1
            or self.duplicate_lag > 160
            or not self.max_delay_error <= self.delay_search < 160
            or self.max_tracks < 9
            or min(self.width, self.hidden, self.deadline_ms) <= 0
        ):
            raise ValueError("channel/shape configuration")
        if self.verification in ("held", "past") and not v:
            raise ValueError("verification requires reserved channels")
        return [self.ref, *sorted(ids - v - {self.ref})], list(self.held)


@dataclass
class BackendOutput:
    p: np.ndarray
    h: np.ndarray
    auxiliary: np.ndarray | None
    phase: dict | None
    cache: dict | None = None


@dataclass
class Window:
    start: int
    end: int
    cutoff: int
    arrival_ns: int
    ready_ns: int
    g: np.ndarray


@dataclass
class Packet:
    source_id: str
    start: int
    end: int
    max_source_sample_exclusive: int
    ready_ns: int
    used_channels: list
    audio: dict
    activity: dict
    posterior: np.ndarray
    trace: dict


def overlap_activity(risk, primary, threshold):
    """Expand 80 ms risk only onto the singleton's actual 10 ms support."""
    return np.where(
        np.asarray(primary) >= threshold, np.repeat(risk, 8)[: len(primary)], 0
    ).astype("f")


class Scheduler:
    def __init__(self, c, utility=None):
        self.c = c
        self.utility = utility

    def choose(self, actions, confidence, remaining):
        c = self.c
        self.estimates = []
        if remaining <= 0:
            return None, "deadline"
        if confidence < c.min_confidence:
            return None, "unreliable"
        if c.policy == "skip":
            return None, "skip"
        if c.policy in ("basic", "enhanced"):
            return next(
                a
                for a in reversed(actions)
                if a.mode == c.policy and a.channels == actions[0].channels
            ), "fixed control"
        if self.utility is None:
            return None, "UNCALIBRATED"
        pred = self.utility(np.array([a.features for a in actions], "f"))
        if (
            pred.shape != (len(actions), 4)
            or not np.isfinite(pred).all()
            or np.any(pred < 0)
            or np.any(pred[:, :3] > 1)
        ):
            raise ValueError("invalid action estimates")
        best = 0.0
        chosen = None
        for a, (gain, harm, false, cost) in zip(actions, pred):
            self.estimates.append(
                dict(
                    mode=a.mode,
                    channels_local=a.channels,
                    suppression=a.suppression,
                    gain=float(gain),
                    harm=float(harm),
                    false=float(false),
                    filter_ms=float(cost),
                )
            )
            if harm > c.max_damage or false > c.max_false:
                continue
            if c.policy != "unbounded" and cost > min(remaining, c.budget_ms):
                continue
            if gain > best:
                best = gain
                chosen = a
        return chosen, "expected recovery" if chosen else "budget/risk"


class Engine:
    def __init__(
        self,
        c,
        backend,
        xyz=None,
        source_id="stream",
        clock=time.monotonic_ns,
        utility=None,
        asr=None,
        neural=None,
        speaker=None,
    ):
        if xyz is None:
            from models.spatial import UMA

            xyz = UMA
        self.c = c
        self.backend = backend
        self.clock = clock
        self.asr = asr
        self.neural = neural
        self.voice = speaker or voice
        self.xyz = np.array(xyz, "f", copy=True)
        if self.xyz.shape != (len(xyz), 3) or not np.isfinite(self.xyz).all():
            raise ValueError("coordinates in metres")
        self.g, self.v = c.groups(len(xyz))
        self.geom = self.xyz[self.g]
        self.scheduler = Scheduler(c, utility)
        self.reset(source_id)

    def reset(self, source_id="stream"):
        self._session = object()
        self._consuming = False
        self.source_id = source_id
        self.backend.reset()
        if self.asr:
            self.asr.reset()
        self.bank = Bank(self.c.max_tracks, self.c.identity)
        self.ctx = Context(self.c.context, self.c.context_limit)
        self.rng = np.random.default_rng(self.c.seed)
        self.filters = {}
        self.cov = None
        self.last_angle = None
        self.verify = Verifier(self.xyz[self.v], self.geom[0], self.c)
        self.pending = deque()
        self.recv = self.pos = self.fill = 0
        self.closed = False
        self.failed = False
        self.buf = np.empty((LIMIT, len(self.g)), "f")
        self.times = np.empty(LIMIT, "int64")
        self.history = np.zeros((160, len(self.g)), "f")
        self.last_time = -1

    def push(self, x, start, arrival_ns):
        return self._consume(self._session, self._push(x, start, arrival_ns))

    def flush(self):
        return self._consume(self._session, self._flush())

    def _consume(self, session, iterator):
        if self.failed:
            raise RuntimeError("session failed, reset required")
        if self._consuming or session is not self._session:
            raise RuntimeError("stale/concurrent input")
        self._consuming = True
        try:
            for packet in iterator:
                yield packet
                if session is not self._session:
                    raise RuntimeError("session replaced")
        finally:
            if session is self._session:
                self._consuming = False

    def _push(self, x, start, arrival_ns):
        """Consume iterator fully. Full queue drains synchronously before further input."""
        if any(type(t) is not int or t < 0 for t in (start, arrival_ns)):
            raise ValueError("nonnegative integer sample and ns timestamps required")
        if self.closed or start != self.recv or arrival_ns < self.last_time:
            raise ValueError("arrival order")
        if x.ndim != 2 or x.shape[1] != len(self.xyz) or x.dtype != np.float32:
            raise ValueError("expected float32 [T,C]")
        self.last_time = arrival_ns + (len(x) * 62500 if self.c.paced else 0)
        while len(x):
            k = min(len(x), LIMIT - self.fill)
            self.buf[self.fill : self.fill + k] = x[:k, self.g]
            if self.c.verification in ("held", "past"):
                self.verify.ingest(self.fill, x[:k, self.v])
            self.times[self.fill : self.fill + k] = (
                arrival_ns + (self.recv - start + np.arange(k)) * 62500
                if self.c.paced
                else arrival_ns
            )
            x = x[k:]
            self.recv += k
            self.fill += k
            if self.fill == LIMIT:
                self._queue()
                if len(self.pending) >= self.c.queue:
                    yield self.emit()
        while self.pending:
            yield self.emit()

    def _queue(self):
        n = min(HOP, self.fill)
        # Physical copies. No strided view into the multichannel ring escapes.
        if self.c.verification in ("held", "past"):
            self.verify.reserve(self.pos, n, self.fill)
        self.pending.append(
            Window(
                self.pos,
                self.pos + n,
                self.pos + self.fill,
                int(self.times[0]),
                int(self.times[self.fill - 1]) + (62500 if self.c.paced else 0),
                self.buf[: self.fill].copy(),
            )
        )
        self.fill -= n
        self.pos += n
        self.buf[: self.fill] = self.buf[n : n + self.fill]
        self.times[: self.fill] = self.times[n : n + self.fill]

    def _flush(self):
        if self.closed:
            return
        self.closed = True
        while self.pending:
            yield self.emit()
        while self.fill:
            self._queue()
            yield self.emit()
        self.history.fill(0)
        self.filters.clear()

    def emit(self):
        if self.failed:
            raise RuntimeError("session failed, reset required")
        try:
            return self._emit()
        except Exception:
            # Model caches and pending rings may already have advanced.
            self.failed = True
            raise

    def _emit(self):
        w = self.pending.popleft()
        start = w.start
        n = w.end - start
        c = self.c
        ticks = {"start": self.clock()}
        deadline = w.arrival_ns + int(c.deadline_ms * 1e6)
        # Lookahead must not change the validity of body-only features or ASR.
        body = w.g[:n]
        valid = np.isfinite(body).all(0) & (np.max(abs(body), axis=0) > 1e-8)
        g = np.where(np.isfinite(w.g), w.g, 0).astype("f")
        g[:n, ~valid] = 0
        staged = None
        pcm = np.vstack([self.history * valid, np.pad(g[:n], ((0, HOP - n), (0, 0)))])
        self.history = pcm[-160:].copy()
        obs = self.backend.observe(g, n, valid)
        ticks["models"] = self.clock()
        p = obs.p.copy()
        if p.shape != (24, 8) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError("posterior shape")
        p[(n + 159) // 160 :] = 0
        raw_p = p[: (n + 159) // 160].copy()
        if not valid[0]:
            p.fill(0)
        active = list(map(int, np.argsort(-p.mean(0))))
        active = [i for i in active if p[:, i].max() >= c.threshold]
        audio = {}
        activities = {}
        new_filters = {}
        trace = dict(
            arrival_ns=w.arrival_ns,
            input_ready_ns=w.ready_ns,
            queue=len(self.pending),
            processed=self.g.copy(),
            valid=np.array(self.g)[valid].tolist(),
            selected=[],
            miss=[],
            directions=[],
            candidate=None,
            proposal_hash=None,
            verification=None,
            reason="insufficient input",
            action="skip",
            schedule="UNCALIBRATED"
            if c.policy in ("adaptive", "unbounded") and self.scheduler.utility is None
            else c.policy,
            spatial_cutoff=min(w.cutoff, start + 4000),
            phase_cutoff=w.end,
            acoustic_cutoff=w.cutoff,
            track_slots={},
            track_transfer={},
            recycled_slots=[],
            slots=active,
            threshold=c.threshold,
            miss_threshold=c.miss_threshold,
            held=self.v.copy(),
            cache=obs.cache,
            phase=obs.phase is not None,
            deadline_ns=deadline,
            clock="paced" if c.paced else "logical",
            stages=ticks,
        )
        if self.asr:
            trace["asr_dropped"] = self.asr.dropped
            trace["transcripts"] = []
            for event in self.asr.poll():
                self.ctx.add(event)
                trace["transcripts"].append([event.end, event.ready_ns, event.track])
        if valid[0] and valid.sum() >= 2:
            profiles = [
                getattr(self.bank.tracks.get(self.bank.slots.get(i)), "h", None)
                for i in active
            ]
            s = sp.observe(
                pcm, self.geom, valid, profiles, self.last_angle, g[HOP : HOP + 160]
            )
            self.cov = (
                s.covariance
                if self.cov is None
                else 0.9 * self.cov + 0.1 * s.covariance
            )
            ticks["spatial"] = self.clock()
            risk = self.backend.detect(obs, s)
            if (
                np.shape(risk) != (3,)
                or not np.isfinite(risk).all()
                or np.any((risk < 0) | (risk > 1))
            ):
                raise ValueError("miss output")
            trace.update(
                spatial=s.features.tolist(),
                miss=risk.tolist(),
                directions=[s.primary, *s.directions],
                confidence=s.confidence,
                rtf=s.provenance,
            )
            if obs.phase is not None:
                trace["az"] = obs.phase["az"].tolist()
            ticks["detect"] = self.clock()
            solo = (
                len(active) == 1
                and p[:, active[0]].mean() > c.solo
                and np.sort(p.mean(0))[-2] < c.quiet
                and valid.all()
                and n == HOP
                and not (risk >= c.miss_threshold).any()
                and (
                    obs.auxiliary is None
                    or (obs.auxiliary.argmax(-1) == 1).mean() > 0.85
                )
            )
            if solo:
                self.last_angle = s.primary
            trace["solo_enrollment"] = bool(solo)
            # No held observation enters the S0 bank.
            for j, i in enumerate(active):
                key = self.bank.slots.get(i)
                angle = s.primary if j == 0 else s.active_directions[j - 1]
                h = (
                    s.h
                    if j == 0
                    else (
                        profiles[j]
                        if profiles[j] is not None
                        else sp.steering(self.geom, angle, self.geom[0])
                    )
                    * valid
                )
                old = self.bank.tracks.get(key)
                # Check a singleton against a geometric probe. Using the old RTF
                # here can suppress the new occupant before the identity check.
                geometric = sp.steering(self.geom, angle, self.geom[0]) * valid
                learned = profiles[j] is not None
                emb = None
                if solo and old is not None:
                    probe, _ = sp.render(s.x, sp.das(geometric), start, n)
                    probe_emb = self.voice(probe)
                    if float(old.embedding @ probe_emb) < c.recycle:
                        trace["recycled_slots"].append(i)
                        key = None
                        h = geometric
                        learned = False
                        emb = probe_emb
                weight = sp.das(h)
                if c.baseline == "mvdr":
                    ids = np.flatnonzero(valid)
                    weight[:, ids], _ = sp.mvdr(
                        self.cov[:, ids][:, :, ids], h[:, ids], c.loading
                    )
                if emb is None:
                    raw, _ = sp.render(s.x, weight, start, n)
                    emb = self.voice(raw)
                if solo and key is None:
                    excluded = set(audio)
                    if old is not None:
                        excluded.add(old.key)
                    key = self.bank.rank(emb, angle, {}, excluded)[0].key
                if key in audio:
                    key = None
                profile = sp.transfer(s.x, geometric) if solo else None
                key = self.bank.commit(
                    key, angle, emb, w.end, float(p[:, i].mean()), profile, i
                )
                a, new_filters[key] = sp.render(
                    s.x, weight, start, n, self.filters.get(key)
                )
                trace["track_slots"][key] = i
                trace["track_transfer"][key] = "solo_rtf" if learned else "geometry"
                activities[key] = p[: (n + 159) // 160, i].copy()
                audio[key] = a * np.repeat(activities[key] >= c.threshold, 160)[:n]
            ticks["s0"] = self.clock()
            trace["reason"] = "no eligible singleton"
            if len(active) == 1:
                key = next(iter(audio))
                if self.asr and solo:
                    self.asr.submit(start, w.end, key, g[:n, 0].copy())
                probability = overlap_activity(risk, activities[key], c.threshold)
                if np.any(probability >= c.miss_threshold):
                    staged = self._recover(
                        w,
                        g,
                        s,
                        probability,
                        valid,
                        key,
                        audio,
                        trace,
                        deadline,
                    )
                else:
                    trace["reason"] = (
                        "no simultaneous evidence"
                        if (risk >= c.miss_threshold).any()
                        else "below threshold"
                    )
                if c.context == "turn":
                    self.ctx.add(Transcript(w.end, self.clock(), key, "turn", 1.0))
                if solo and not trace["proposal_hash"] and c.verification == "past":
                    self.verify.solo(key, self.verify.take(start), g[:n, 0])
                    trace["calibration"] = True
            elif len(active) > 1:
                trace["reason"] = "multiple baseline slots: defer additional candidates"
        else:
            # Do not bridge unobserved gaps with old filter statistics or a GRU state.
            self.cov = None
            self.last_angle = None
            # One physical microphone cannot support multiple spatial outputs.
            if valid[0] and active:
                i = active[0]
                key = self.bank.commit(
                    self.bank.slots.get(i),
                    0.0,
                    self.voice(g[:n, 0]),
                    w.end,
                    0.0,
                    slot=i,
                )
                trace["track_slots"][key] = i
                trace["track_transfer"][key] = "mono"
                activities[key] = p[: (n + 159) // 160, i].copy()
                audio[key] = (
                    g[:n, 0] * np.repeat(activities[key] >= c.threshold, 160)[:n]
                )
        if self.asr and not trace.get("solo_enrollment"):
            self.asr.finish_turn()
        self.verify.discard(start)
        self.verify.cal = {
            k: v for k, v in self.verify.cal.items() if k in self.bank.tracks
        }
        ticks["commit"] = self.clock()
        if staged is not None:
            if c.paced and ticks["commit"] > deadline:
                trace["reason"] = "expired"
            else:
                self.bank, k, b, prob, state = staged
                audio[k] = b
                activities[k] = prob
                new_filters[k] = state
                trace.update(accepted=k, candidate_commit_ns=ticks["commit"])
        self.filters = new_filters
        trace.update(
            deadline_miss=c.paced and ticks["commit"] > deadline, tracks=list(audio)
        )
        return Packet(
            self.source_id,
            start,
            w.end,
            w.cutoff,
            ticks["commit"],
            self.g
            + (
                self.v
                if trace.get("calibration")
                or (trace["verification"] and c.verification in ("held", "past"))
                else []
            ),
            audio,
            activities,
            raw_p,
            trace,
        )

    def _recover(self, w, g, s, prob, valid, key, audio, trace, deadline):
        c = self.c
        n = w.end - w.start
        actions = sp.choices(s, self.geom, valid, c.k, c.selector, self.rng)
        remaining = (deadline - self.clock()) / 1e6 if c.paced else c.budget_ms
        action, reason = self.scheduler.choose(actions, s.confidence, remaining)
        trace.update(
            reason=reason, remaining_ms=remaining, estimates=self.scheduler.estimates
        )
        if action is None:
            return
        if c.paced and self.clock() > deadline:
            trace["reason"] = "expired"
            return
        ids = [self.g[i] for i in action.channels]
        x, weights, fail = sp.separate(
            s, self.geom, action, self.cov, c.residual_only, c.loading
        )
        if self.neural and action.mode == "enhanced":
            ix = list(action.channels)
            weights[:, ix], fail = self.neural.weights(
                x[:, :, ix], sp.steering(self.geom[ix], s.second, self.geom[0])
            )
        support = np.repeat(prob >= c.miss_threshold, 160)[:n]
        raw, _ = sp.render(x, weights, w.start, n)
        raw *= support
        priors = self.ctx.priors(
            w.start,
            min(deadline, self.clock()) if c.paced else self.clock(),
            self.bank.tracks,
        )
        emb = self.voice(raw)
        # Text may change the output ID only. Never select synthesis history or a transfer with text.
        acoustic_key = self.bank.rank(emb, s.second, {}, audio)[0].key
        ranked = self.bank.rank(emb, s.second, priors, audio)
        k = ranked[0].key
        b, state = sp.render(x, weights, w.start, n, self.filters.get(acoustic_key))
        b *= support
        proposal = Proposal(
            w.start,
            w.end,
            c.ref,
            tuple(ids),
            audio[key],
            b,
            s.primary,
            s.second,
            s.provenance,
            1 - s.confidence,
            acoustic_key,
        )
        trace.update(
            action=action.mode,
            selected=ids,
            suppression=action.suppression,
            failed_bins=fail,
            candidate=asdict(ranked[0]),
            acoustic_key=acoustic_key,
            ranking=[asdict(t) for t in ranked],
            priors=priors,
            proposal_hash=hashlib.sha256(b.tobytes()).hexdigest(),
        )
        trace["stages"]["proposal"] = self.clock()
        if c.paced and self.clock() > deadline:
            trace["reason"] = "expired"
            return
        if c.verification == "same":
            ver = Verifier(self.geom[list(action.channels)], self.geom[0], c).check(
                proposal, g[:n, list(action.channels)], key
            )
        else:
            ver = self.verify.check(
                proposal,
                self.verify.take(w.start) if c.verification != "none" else None,
                key,
            )
        trace.update(verification=asdict(ver), reason=ver.reason)
        trace["stages"]["verify"] = self.clock()
        if c.paced and self.clock() > deadline:
            trace["reason"] = "expired"
            return
        if ver.verdict != "accept" or np.mean(b * b) < sp.EPS:
            return
        emb = self.voice(b)
        if c.paced and self.clock() > deadline:
            trace["reason"] = "expired"
            return
        # Stage the sole B mutation on a private, bounded bank until commit.
        import copy

        staged = copy.copy(self.bank)
        staged.tracks = {i: copy.copy(t) for i, t in self.bank.tracks.items()}
        staged.slots = self.bank.slots.copy()
        k = staged.commit(k, s.second, emb, w.end, ranked[0].confidence)
        return staged, k, b, prob, state
