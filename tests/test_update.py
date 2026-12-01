# Contains Claude generated code

"""Unit tests for the pure helpers in src/update.py (no data or API needed)."""

from datetime import date
from pathlib import Path
import importlib.util
import os
import time

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("update", ROOT / "src" / "update.py")
update = importlib.util.module_from_spec(spec)
spec.loader.exec_module(update)


# ── months_to_refresh ──────────────────────────────────────────────────

def test_refresh_current_and_previous_month():
    assert update.months_to_refresh(date(2026, 11, 18), ["2026-09", "2026-10", "2026-11"], 2) == ["2026-10", "2026-11"]


def test_refresh_wraps_year_boundary():
    assert update.months_to_refresh(date(2027, 1, 5), [], 2) == ["2026-12", "2027-01"]


def test_refresh_includes_future_months_pulled_early():
    out = update.months_to_refresh(date(2026, 11, 18), ["2026-10", "2026-11", "2026-12"], 2)
    assert out == ["2026-10", "2026-11", "2026-12"]


def test_refresh_more_months():
    assert update.months_to_refresh(date(2026, 3, 1), [], 4) == ["2025-12", "2026-01", "2026-02", "2026-03"]


# ── is_stale ───────────────────────────────────────────────────────────

def test_empty_event_is_stale():
    assert update.is_stale("2026-11-01T00:00:00+00:00", date(2026, 10, 1), 0)


def test_fetched_during_event_is_stale():
    assert update.is_stale("2026-11-02T10:00:00+00:00", date(2026, 11, 1), 120)


def test_fetched_after_settling_is_not_stale():
    assert not update.is_stale("2026-11-09T10:00:00+00:00", date(2026, 11, 1), 120)


def test_settle_boundary():
    # exactly settle_days after the start counts as settled
    assert not update.is_stale("2026-11-08T00:00:00+00:00", date(2026, 11, 1), 50, settle_days=7)
    assert update.is_stale("2026-11-07T23:59:00+00:00", date(2026, 11, 1), 50, settle_days=7)


def test_missing_fetched_at_is_stale():
    assert update.is_stale(None, date(2026, 11, 1), 50)


# ── lock ───────────────────────────────────────────────────────────────

def test_no_lock(tmp_path):
    assert not update.lock_is_active(tmp_path / ".lock")


def test_fresh_lock_is_active(tmp_path):
    lock = tmp_path / ".lock"
    lock.write_text("x")
    assert update.lock_is_active(lock)


def test_old_lock_is_ignored(tmp_path):
    lock = tmp_path / ".lock"
    lock.write_text("x")
    old = time.time() - 13 * 3600
    os.utime(lock, (old, old))
    assert not update.lock_is_active(lock, max_hours=12)


# ── catching up after a long gap ───────────────────────────────────────

def test_catch_up_covers_every_month_since_last_pull():
    # last pulled mid-June, updating in November: May (late additions) through November
    out = update.months_to_refresh(date(2026, 11, 18), [], 2, last_pull=date(2026, 6, 15))
    assert out == ["2026-05", "2026-06", "2026-07", "2026-08", "2026-09", "2026-10", "2026-11"]


def test_recent_last_pull_keeps_minimum_window():
    out = update.months_to_refresh(date(2026, 11, 18), [], 2, last_pull=date(2026, 11, 11))
    assert out == ["2026-10", "2026-11"]


def test_catch_up_across_year_boundary():
    out = update.months_to_refresh(date(2027, 2, 1), [], 2, last_pull=date(2026, 12, 20))
    assert out == ["2026-11", "2026-12", "2027-01", "2027-02"]


def test_last_pull_prefers_successful_update_runs():
    rows = [{"run_at": "2026-11-02T03:00", "status": "ok"},
            {"run_at": "2026-11-09T03:00", "status": "failed: data checks failed"}]
    assert update.last_pull_from(rows, ["2026-10-21T22:03:00+00:00"]) == date(2026, 11, 2)


def test_last_pull_falls_back_to_pull_log():
    assert update.last_pull_from([], ["2026-10-20T00:36:41+00:00", "2026-10-21T22:03:00+00:00"]) == date(2026, 10, 21)


def test_last_pull_unknown():
    assert update.last_pull_from([], []) is None


# ── weekly-job options: --experts, --commit, --commit-interval ──────────

class _Run:
    """Stand-in for subprocess.run that records git calls and returns chosen exit codes."""
    def __init__(self, codes=None):
        self.calls, self.codes = [], codes or {}

    def __call__(self, cmd, **kw):
        self.calls.append(cmd[1:])
        rc = self.codes.get(cmd[1], 0)
        return type("R", (), {"returncode": rc, "stdout": "[main abc123] Data update", "stderr": ""})()


def _patch_git(monkeypatch, codes):
    run = _Run(codes)
    monkeypatch.setattr(update.subprocess, "run", run)
    monkeypatch.setattr(update, "last_data_commit_time", lambda: None)
    monkeypatch.setattr(update, "log", lambda *a, **k: None)
    return run


def test_commit_pulls_before_pushing(monkeypatch):
    run = _patch_git(monkeypatch, {"diff": 1})          # diff --quiet exit 1 = something to commit
    update.git_commit("+1 events")
    order = [c[0] for c in run.calls]
    assert order == ["add", "diff", "commit", "pull", "push"]
    assert run.calls[0][1:] == update.COMMIT_PATHS
    assert run.calls[3] == ["pull", "--rebase", "--autostash"]


def test_failed_pull_aborts_and_does_not_push(monkeypatch):
    run = _patch_git(monkeypatch, {"diff": 1, "pull": 1})
    update.git_commit("+1 events")
    order = [c[0] for c in run.calls]
    assert "push" not in order and ["rebase", "--abort"] in run.calls


def test_nothing_to_commit_stops_early(monkeypatch):
    run = _patch_git(monkeypatch, {"diff": 0})
    update.git_commit("+0 events")
    assert [c[0] for c in run.calls] == ["add", "diff"]


def test_commit_interval():
    day = 86400
    assert update.commit_due(0, time.time(), time.time())             # 0 = every run
    assert update.commit_due(28, None, time.time())                    # no earlier data commit
    assert not update.commit_due(28, 1000 * day, 1000 * day + 7 * day)  # last one a week ago
    assert update.commit_due(28, 1000 * day, 1000 * day + 28 * day)     # exactly 28 days


def test_commit_skipped_inside_the_interval(monkeypatch):
    run = _patch_git(monkeypatch, {"diff": 1})
    monkeypatch.setattr(update, "last_data_commit_time", lambda: time.time() - 3 * 86400)
    update.git_commit("+1 events", interval_days=28)
    assert run.calls == []


def test_expert_refresh_failure_is_not_fatal(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("step 10 failed")
    monkeypatch.setattr(update, "run_step", boom)
    monkeypatch.setattr(update, "log", lambda *a, **k: None)
    assert update.refresh_experts() is False


def test_weekly_job_options_parse():
    a = update.build_parser().parse_args(["--experts", "--commit", "--commit-interval", "28"])
    assert a.experts and a.commit and a.commit_interval == 28
    d = update.build_parser().parse_args([])
    assert not d.experts and not d.commit and d.commit_interval == 0
