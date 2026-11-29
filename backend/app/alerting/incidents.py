"""Streaming incident / alert state machine.

Fed one detector score per 5-minute step. An alert OPENS when the primary score (XGBoost) has been above its threshold
for `k_open` consecutive steps; it stays open while the score keeps coming back above threshold and CLOSES after
`k_close` consecutive steps below. Behaviour is identical to `training/evaluation.find_incidents` (tested), so offline
evaluation and the live backend use the same alert rule.

A second detector (Isolation Forest) is a confirmation: the incident is marked `confirmed` once the secondary score has
been above its own threshold for `k_confirm` consecutive steps while the incident is open.
"""
from dataclasses import dataclass, field

K_OPEN, K_CLOSE, K_CONFIRM = 12, 24, 12


@dataclass
class Incident:
    id: int
    open_idx: int                      # step at which the alert opened (k_open-th consecutive step above threshold)
    start_idx: int                     # first step of the run above threshold
    last_above_idx: int
    peak_score: float
    status: str = "open"               # open | closed
    close_idx: int | None = None
    confirmed: bool = False
    confirmed_idx: int | None = None
    classification: dict = field(default_factory=dict)      # filled by the classifier (type, severity, zone, ...)

    @property
    def end_idx(self) -> int:           # exclusive end of the abnormal period
        return self.last_above_idx + 1


class IncidentTracker:
    def __init__(self, thr_primary: float, thr_secondary: float | None = None,
                 k_open: int = K_OPEN, k_close: int = K_CLOSE, k_confirm: int = K_CONFIRM):
        self.thr_p, self.thr_s = thr_primary, thr_secondary
        self.k_open, self.k_close, self.k_confirm = k_open, k_close, k_confirm
        self.incidents: list[Incident] = []
        self.current: Incident | None = None
        self._run = 0                  # consecutive steps above threshold (while no incident is open)
        self._run_start = 0
        self._below = 0                # consecutive steps below threshold (while an incident is open)
        self._sec_run = 0

    def update(self, idx: int, score: float, score_secondary: float | None = None) -> Incident | None:
        """Process step `idx`. Returns the incident that changed state at this step (opened or closed), else None."""
        above = score == score and score > self.thr_p              # NaN -> not above
        changed = None
        if self.current is None:
            if above:
                if self._run == 0:
                    self._run_start = idx
                self._run += 1
                if self._run >= self.k_open:
                    self.current = Incident(id=len(self.incidents) + 1, open_idx=idx, start_idx=self._run_start,
                                            last_above_idx=idx, peak_score=score)
                    self.incidents.append(self.current)
                    self._below, self._sec_run = 0, 0
                    changed = self.current
            else:
                self._run = 0
        else:
            inc = self.current
            if above:
                inc.last_above_idx = idx
                inc.peak_score = max(inc.peak_score, score)
                self._below = 0
            else:
                self._below += 1
                if self._below >= self.k_close:
                    inc.status, inc.close_idx = "closed", idx
                    self.current, self._run = None, 0
                    changed = inc
            if self.current is not None and self.thr_s is not None and not inc.confirmed and score_secondary is not None:
                if score_secondary == score_secondary and score_secondary > self.thr_s:
                    self._sec_run += 1
                    if self._sec_run >= self.k_confirm:
                        inc.confirmed, inc.confirmed_idx = True, idx
                else:
                    self._sec_run = 0
        return changed


def run_offline(score, thr_primary, score_secondary=None, thr_secondary=None, **kw) -> list[Incident]:
    """Replay arrays through the tracker (used by evaluation; the API calls `update` step by step)."""
    tr = IncidentTracker(thr_primary, thr_secondary, **kw)
    for i in range(len(score)):
        tr.update(i, float(score[i]), None if score_secondary is None else float(score_secondary[i]))
    return tr.incidents
