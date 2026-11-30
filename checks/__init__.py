"""Board checks: freshness, exclusion log, independent coverage. See config.py ("Board checks") and
checks/run_checks.py. Each check returns a CheckResult; the worst status wins (FAIL > WARN > PASS)."""

from __future__ import annotations

from dataclasses import dataclass, field

LEVELS = ("PASS", "WARN", "FAIL")


def worst(*statuses: str) -> str:
    return max(statuses, key=LEVELS.index) if statuses else "PASS"


@dataclass
class CheckResult:
    name: str
    status: str = "PASS"
    summary: str = ""
    messages: list = field(default_factory=list)   # [{"level": PASS|WARN|FAIL|INFO, "text": str}]
    details: dict = field(default_factory=dict)

    def add(self, level: str, text: str) -> None:
        self.messages.append({"level": level, "text": text})
        if level in LEVELS:
            self.status = worst(self.status, level)

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "summary": self.summary,
                "messages": self.messages, "details": self.details}
