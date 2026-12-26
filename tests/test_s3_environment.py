"""Study 3 실행 환경 절차(`evidencegate.s3.environment`): 읽기, 점검, 주기 기록."""

import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from evidencegate.bench_runner import SessionLog
from evidencegate.s3 import environment as env

UID = 501
PS = """\
  501 /Applications/iTerm.app/Contents/MacOS/iTerm2
  501 /Applications/Ollama.app/Contents/Resources/ollama
  501 /Applications/Xcode.app/Contents/Developer/usr/bin/git
    0 /Applications/ExpressVPN.app/Contents/MacOS/expressvpnd
  501 /Applications/Google Drive.app/Contents/PlugIns/DFS.appex/Contents/MacOS/DFS
  501 /System/Library/CoreServices/Finder.app/Contents/MacOS/Finder
  501 /System/Applications/Weather.app/Contents/PlugIns/W.appex/Contents/MacOS/W
  501 /Applications/Epson Software/Epson Data Collection Agent.app/Contents/MacOS/Edca
  501 /System/Applications/Utilities/Terminal.app/Contents/MacOS/Terminal
"""


def test_only_allowed_processes_means_no_other_apps() -> None:
    assert env.other_apps(PS, UID) == []


@pytest.mark.parametrize(
    "path, name",
    [
        ("/Applications/Google Chrome.app/Contents/Frameworks/X.app/Contents/MacOS/X", None),
        ("/Applications/Cursor.app/Contents/MacOS/Cursor", "Cursor"),
        ("/System/Applications/Messages.app/Contents/MacOS/Messages", "Messages"),
        ("/Users/x/Applications/Tool.app/Contents/MacOS/Tool", "Tool"),
    ],
)
def test_other_apps_are_named_once(path: str, name: str | None) -> None:
    line = f"  501 {path}\n"
    assert env.other_apps(PS + line + line, UID) == [name or "Google Chrome"]


def test_runner_pid_ignores_commands_that_only_mention_it() -> None:
    ps = (
        " 7657 ollama serve\n"
        " 9000 /bin/zsh -c pgrep ollama runner --model gemma4:12b\n"
        "13925 /Applications/Ollama.app/Contents/Resources/ollama runner --model gemma4:12b\n"
    )
    assert env.runner_pids(ps) == [13925]
    assert env.runner_pids(" 7657 ollama serve\n") == []


def test_footprint_reads_a_live_process_and_rejects_a_missing_one() -> None:
    mine = env.footprint_mb(os.getpid())
    assert mine is not None and 1.0 < mine < 100_000.0
    assert env.footprint_mb(99_999_999) is None


def test_vm_stat_is_read_in_mb() -> None:
    text = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               64.\n"
        "Pages wired down:                        128.\n"
        "Pages reactivated:                       999.\n"
        '"Translation faults":                  43968565.\n'
    )
    assert env.vm_stat_mb(text) == {"free": 1.0, "wired_down": 2.0}


def test_boot_time_is_parsed() -> None:
    text = "{ sec = 1798254181, usec = 672791 } Sat Dec 26 12:03:01 2026"
    assert env.boot_seconds(text) == 1798254181
    assert env.boot_seconds("") is None


def _lines(log: SessionLog) -> list[dict[str, Any]]:
    return [json.loads(x) for x in log.path.read_text().splitlines()]


def test_monitor_samples_until_stopped_and_survives_errors(tmp_path: Path) -> None:
    log = SessionLog(tmp_path, "m.jsonl")
    enough = threading.Event()
    calls: list[int] = []

    def sample() -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 2:
            raise OSError("no sysctl")
        if len(calls) >= 4:
            enough.set()
        return {"runner_footprint_mb": 1.0, "swap_used_mb": 0.0}

    with env.monitor(log, sample, session=1, interval_s=0.001):
        assert enough.wait(5)
    rows = _lines(log)
    assert len(rows) == len(calls) and {r["session"] for r in rows} == {1}
    assert [r["event"] for r in rows[:3]] == ["sample", "sample_error", "sample"]
    count = len(calls)
    assert not [t for t in threading.enumerate() if t.name == env.THREAD_NAME]
    assert len(calls) == count


def test_monitor_stops_when_the_run_raises(tmp_path: Path) -> None:
    log = SessionLog(tmp_path, "m.jsonl")
    with (
        pytest.raises(KeyboardInterrupt),
        env.monitor(log, lambda: {"swap_used_mb": 0.0}, session=1, interval_s=60),
    ):
        raise KeyboardInterrupt
    assert len(_lines(log)) == 2  # 처음과 끝
    assert not [t for t in threading.enumerate() if t.name == env.THREAD_NAME]
