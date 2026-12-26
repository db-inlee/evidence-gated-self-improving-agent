"""Study 3 실행 환경 절차(기준 v3, 계획 `plans/study-3-plan.md` 18절). 모델을 부르지 않는다.

- 시작 전: 재부팅 직후인지, 다른 앱이 떠 있는지, 여유 메모리를 읽는다(`current_environment`).
- 실행 중: MLX 러너의 footprint와 스왑을 일정한 간격으로 남긴다(`monitor`). 기술용 기록이고 판정에는
  쓰지 않는다.
- footprint는 `proc_pid_rusage`의 `ri_phys_footprint`다. RSS에는 GPU 버퍼 중 압축되거나 스왑으로
  나간 몫이 빠져 MLX 러너의 증가가 보이지 않는다(2026-12-26 진단: footprint 15.1 GiB, RSS 178 MB).
"""

import ctypes
import os
import re
import struct
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from evidencegate.bench_runner import SessionLog
from evidencegate.preflight import Check
from evidencegate.s3 import settings as s3s

THREAD_NAME = "s3-monitor"
MB = 2**20
_APP_PATH = re.compile(r"^(?:/System)?/Applications/|^/Users/[^/]+/Applications/")
# vm_stat의 "Pages …" 줄 중 부팅 뒤 누적 횟수(현재 메모리 양이 아님)
_COUNTERS = ("zero filled", "reactivated", "purged")
_RUNNER = re.compile(r"^\s*(\d+)\s+(?:\S*/)?ollama runner\b")
# struct rusage_info_v0: uuid[16] 뒤에 uint64 10개. ri_phys_footprint는 8번째다.
_RUSAGE_V0_SIZE = 16 + 8 * 10
_FOOTPRINT_OFFSET = 16 + 8 * 7


def _output(*command: str) -> str:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
        env={**os.environ, "LC_ALL": "C"},
    ).stdout


# ---------------------------------------------------------------------------
# 읽기
# ---------------------------------------------------------------------------


def other_apps(ps: str, uid: int) -> list[str]:
    """`ps -axo uid=,comm=`에서 이 사용자의 앱 이름. 허용 목록과 시스템이 띄우는 확장(.appex)은
    뺀다. 다른 사용자(root 데몬)의 프로세스는 앱으로 보지 않는다."""
    allowed = {*s3s.ENV_ALLOWED_APPS, *s3s.ENV_ALLOWED_AGENTS}
    names = set()
    for line in ps.splitlines():
        owner, _, path = line.strip().partition(" ")
        path = path.strip()
        if owner != str(uid) or not _APP_PATH.match(path) or ".appex/" in path:
            continue
        name = path.split(".app/")[0].rsplit("/", 1)[-1] if ".app/" in path else path
        if name not in allowed:
            names.add(name)
    return sorted(names)


def runner_pids(ps: str) -> list[int]:
    """`ps -axo pid=,command=`에서 Ollama 러너의 pid."""
    return [int(m.group(1)) for line in ps.splitlines() if (m := _RUNNER.match(line))]


def footprint_mb(pid: int) -> float | None:
    """프로세스의 physical footprint(MB). 읽지 못하면 None."""
    buffer = ctypes.create_string_buffer(_RUSAGE_V0_SIZE)
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    if lib.proc_pid_rusage(pid, 0, buffer) != 0:
        return None
    return float(struct.unpack_from("<Q", buffer.raw, _FOOTPRINT_OFFSET)[0]) / MB


def swap_used_mb() -> dict[str, float]:
    """`sysctl vm.swapusage`의 used(MB)."""
    match = re.search(r"used = ([0-9.]+)M", _output("sysctl", "-n", "vm.swapusage"))
    return {"swap_used_mb": float(match.group(1)) if match else float("nan")}


def vm_stat_mb(text: str) -> dict[str, float]:
    page = re.search(r"page size of (\d+) bytes", text)
    if page is None:
        return {}
    rows = re.findall(r"^Pages ([a-z ]+):\s+(\d+)\.$", text, re.MULTILINE)
    return {
        name.replace(" ", "_"): round(int(count) * int(page.group(1)) / MB, 1)
        for name, count in rows
        if name not in _COUNTERS
    }


def boot_seconds(text: str) -> int | None:
    match = re.search(r"\bsec = (\d+)", text)
    return int(match.group(1)) if match else None


def current_environment() -> dict[str, Any]:
    boot = boot_seconds(_output("sysctl", "-n", "kern.boottime"))
    commands = _output("ps", "-axo", "command=")
    return {
        "boot_time": datetime.fromtimestamp(boot).astimezone().isoformat() if boot else None,
        "uptime_s": round(time.time() - boot, 1) if boot else None,
        "memory_mb": vm_stat_mb(_output("vm_stat")),
        "other_apps": other_apps(_output("ps", "-axo", "uid=,comm="), os.getuid()),
        # 기록만 한다(대조하지 않음, David 결정 2026-12-26)
        "caffeinate": any(c.startswith("caffeinate ") for c in commands.splitlines()),
    }


def current_sample() -> dict[str, Any]:
    prints = [footprint_mb(pid) for pid in runner_pids(_output("ps", "-axo", "pid=,command="))]
    known = [p for p in prints if p is not None]
    return {"runner_footprint_mb": round(sum(known), 1) if known else None, **swap_used_mb()}


# ---------------------------------------------------------------------------
# 점검
# ---------------------------------------------------------------------------


def environment_checks(environment: Mapping[str, Any], swap_mb: float) -> list[Check]:
    uptime = environment.get("uptime_s")
    apps = environment.get("other_apps")
    memory = environment.get("memory_mb") or {}
    limit = s3s.ENV_MAX_UPTIME_S
    return [
        Check(
            "recent_boot",
            uptime is not None and 0 <= uptime <= limit,
            f"uptime {uptime} s (limit {limit:.0f} s)",
        ),
        Check("no_other_apps", apps == [], ", ".join(apps) if apps else f"{apps}"),
        Check("swap_zero", swap_mb == 0.0, f"{swap_mb} MB in use"),
        Check("memory_recorded", "free" in memory, f"free {memory.get('free')} MB"),
    ]


# ---------------------------------------------------------------------------
# 주기 기록
# ---------------------------------------------------------------------------


@contextmanager
def monitor(
    log: SessionLog, sample: Callable[[], dict[str, Any]], *, session: int, interval_s: float
) -> Iterator[None]:
    """블록이 도는 동안 처음, 간격마다, 끝에 표본을 남긴다. 표본 실패는 기록하고 실행은 계속한다."""
    stop = threading.Event()

    def take() -> None:
        try:
            log.write("sample", session=session, **sample())
        except (OSError, subprocess.SubprocessError) as error:
            log.write("sample_error", session=session, error=str(error))

    def loop() -> None:
        while not stop.wait(interval_s):
            take()

    take()
    thread = threading.Thread(target=loop, name=THREAD_NAME, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        take()
