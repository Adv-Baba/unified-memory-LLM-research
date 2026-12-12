"""AutomationRepository: workflows + runs persistence (own tables via db.ensure_schema)."""

from __future__ import annotations

import json
import time
from typing import Any

from .models import Run, Step, StepRun, TriggerSpec, Workflow

_DDL = """
CREATE TABLE IF NOT EXISTS automation_workflows (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    trigger_json TEXT NOT NULL,
    steps_json TEXT NOT NULL,
    workspace TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    next_run_at REAL,
    last_run_status TEXT,
    last_run_at REAL,
    state_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS automation_runs (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    trigger TEXT NOT NULL,
    payload_json TEXT,
    status TEXT NOT NULL,
    started_at REAL NOT NULL,
    finished_at REAL,
    error TEXT,
    steps_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_automation_runs_wf ON automation_runs(workflow_id, started_at);
"""


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=str)


class AutomationRepository:
    def __init__(self, db: Any) -> None:
        self.db = db
        self.db.ensure_schema(_DDL)

    # ------------------------------------------------------------------ workflows
    @staticmethod
    def _row_to_workflow(row: dict) -> Workflow:
        return Workflow(
            id=row["id"], name=row["name"], description=row.get("description") or "",
            enabled=bool(row.get("enabled", 1)),
            trigger=TriggerSpec.from_dict(json.loads(row["trigger_json"])),
            steps=[Step.from_dict(s, i) for i, s in enumerate(json.loads(row["steps_json"]))],
            workspace=row.get("workspace"), created_at=row["created_at"], updated_at=row["updated_at"],
            next_run_at=row.get("next_run_at"), last_run_status=row.get("last_run_status"),
            last_run_at=row.get("last_run_at"), state=json.loads(row.get("state_json") or "{}"),
        )

    def save_workflow(self, wf: Workflow) -> Workflow:
        params = (wf.name, wf.description, 1 if wf.enabled else 0, _dumps(wf.trigger.to_dict()),
                  _dumps([s.to_dict() for s in wf.steps]), wf.workspace, wf.created_at, wf.updated_at,
                  wf.next_run_at, wf.last_run_status, wf.last_run_at, _dumps(wf.state))
        if self.db.query_one("SELECT id FROM automation_workflows WHERE id=?", (wf.id,)):
            self.db.execute(
                "UPDATE automation_workflows SET name=?, description=?, enabled=?, trigger_json=?, steps_json=?, "
                "workspace=?, created_at=?, updated_at=?, next_run_at=?, last_run_status=?, last_run_at=?, "
                "state_json=? WHERE id=?", (*params, wf.id))
        else:
            self.db.execute(
                "INSERT INTO automation_workflows(name, description, enabled, trigger_json, steps_json, workspace, "
                "created_at, updated_at, next_run_at, last_run_status, last_run_at, state_json, id) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (*params, wf.id))
        return wf

    def get_workflow(self, workflow_id: str) -> Workflow | None:
        row = self.db.query_one("SELECT * FROM automation_workflows WHERE id=?", (workflow_id,))
        return self._row_to_workflow(row) if row else None

    def list_workflows(self) -> list[Workflow]:
        return [self._row_to_workflow(r) for r in
                self.db.query("SELECT * FROM automation_workflows ORDER BY created_at")]

    def delete_workflow(self, workflow_id: str) -> bool:
        existed = self.get_workflow(workflow_id) is not None
        self.db.execute("DELETE FROM automation_workflows WHERE id=?", (workflow_id,))
        self.db.execute("DELETE FROM automation_runs WHERE workflow_id=?", (workflow_id,))
        return existed

    def update_schedule(self, workflow_id: str, next_run_at: float | None) -> None:
        self.db.execute("UPDATE automation_workflows SET next_run_at=? WHERE id=?", (next_run_at, workflow_id))

    def update_state(self, workflow_id: str, state: dict) -> None:
        self.db.execute("UPDATE automation_workflows SET state_json=? WHERE id=?", (_dumps(state), workflow_id))

    def update_last_run(self, workflow_id: str, status: str, at: float) -> None:
        self.db.execute("UPDATE automation_workflows SET last_run_status=?, last_run_at=? WHERE id=?",
                        (status, at, workflow_id))

    def set_enabled(self, workflow_id: str, enabled: bool) -> None:
        self.db.execute("UPDATE automation_workflows SET enabled=?, updated_at=? WHERE id=?",
                        (1 if enabled else 0, time.time(), workflow_id))

    # ------------------------------------------------------------------ runs
    @staticmethod
    def _row_to_run(row: dict) -> Run:
        return Run(id=row["id"], workflow_id=row["workflow_id"], trigger=row["trigger"],
                   payload=json.loads(row["payload_json"]) if row.get("payload_json") else None,
                   status=row["status"], started_at=row["started_at"], finished_at=row.get("finished_at"),
                   error=row.get("error"),
                   steps=[StepRun.from_dict(s) for s in json.loads(row.get("steps_json") or "[]")])

    def save_run(self, run: Run) -> Run:
        params = (run.workflow_id, run.trigger, _dumps(run.payload) if run.payload is not None else None,
                  run.status, run.started_at, run.finished_at, run.error, _dumps([s.to_dict() for s in run.steps]))
        if self.db.query_one("SELECT id FROM automation_runs WHERE id=?", (run.id,)):
            self.db.execute("UPDATE automation_runs SET workflow_id=?, trigger=?, payload_json=?, status=?, "
                            "started_at=?, finished_at=?, error=?, steps_json=? WHERE id=?", (*params, run.id))
        else:
            self.db.execute("INSERT INTO automation_runs(workflow_id, trigger, payload_json, status, started_at, "
                            "finished_at, error, steps_json, id) VALUES (?,?,?,?,?,?,?,?,?)", (*params, run.id))
        return run

    def get_run(self, run_id: str) -> Run | None:
        row = self.db.query_one("SELECT * FROM automation_runs WHERE id=?", (run_id,))
        return self._row_to_run(row) if row else None

    def list_runs(self, workflow_id: str, limit: int = 50) -> list[Run]:
        rows = self.db.query("SELECT * FROM automation_runs WHERE workflow_id=? ORDER BY started_at DESC LIMIT ?",
                             (workflow_id, int(limit)))
        return [self._row_to_run(r) for r in rows]

    def fail_stale_runs(self) -> int:
        """Runs left 'running' by a crash/restart are marked failed."""
        rows = self.db.query("SELECT id FROM automation_runs WHERE status='running'")
        for r in rows:
            self.db.execute("UPDATE automation_runs SET status='failed', error=?, finished_at=? WHERE id=?",
                            ("interrupted (studio restarted)", time.time(), r["id"]))
        return len(rows)
