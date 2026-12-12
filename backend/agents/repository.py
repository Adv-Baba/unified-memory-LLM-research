"""AgentRepository: persistence for templates, projects, tasks, agent instances and events (SRP).

Depends only on the `Database` contract (ensure_schema/execute/query/query_one).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from typing import Any

from .models import AgentEvent, AgentInstance, AgentTemplate, Project, TaskNode, new_id, now
from .templates import BUILTIN_IDS, BUILTIN_TEMPLATES

DDL = """
CREATE TABLE IF NOT EXISTS agent_templates (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL, persona_prompt TEXT NOT NULL,
    allowed_tools TEXT NOT NULL DEFAULT '[]', max_steps INTEGER NOT NULL DEFAULT 30,
    temperature REAL NOT NULL DEFAULT 0.2, builtin INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL, updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_projects (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, brief TEXT NOT NULL, workspace TEXT NOT NULL,
    team TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'idle', error TEXT,
    created_at REAL NOT NULL, updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_tasks (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL, ord INTEGER NOT NULL DEFAULT 0, title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '', assignee TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
    depends_on TEXT NOT NULL DEFAULT '[]', acceptance TEXT NOT NULL DEFAULT '', result TEXT NOT NULL DEFAULT '',
    attempts INTEGER NOT NULL DEFAULT 0, updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_tasks_project ON agent_tasks(project_id, ord);
CREATE TABLE IF NOT EXISTS agent_instances (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL, template_id TEXT NOT NULL, name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'idle', steps_used INTEGER NOT NULL DEFAULT 0,
    tokens_used INTEGER NOT NULL DEFAULT 0, history TEXT NOT NULL DEFAULT '[]', created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_instances_project ON agent_instances(project_id);
CREATE TABLE IF NOT EXISTS agent_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, project_id TEXT NOT NULL, type TEXT NOT NULL,
    data TEXT NOT NULL DEFAULT '{}', ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_events_project ON agent_events(project_id, seq);
"""

# Columns added after the first release: (table, column, DDL type/default). Applied idempotently on start.
MIGRATIONS = (
    ("agent_templates", "thinking", "INTEGER NOT NULL DEFAULT 0"),
    ("agent_projects", "trusted", "INTEGER NOT NULL DEFAULT 0"),
    ("agent_tasks", "files", "TEXT NOT NULL DEFAULT '[]'"),
)


class _FallbackDatabase:
    """Minimal in-memory Database used only when the container provides none (keeps agents usable standalone)."""

    def __init__(self) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = lambda c, r: {d[0]: r[i] for i, d in enumerate(c.description)}
        self._lock = threading.RLock()

    def ensure_schema(self, ddl: str) -> None:
        with self._lock:
            self._conn.executescript(ddl)
            self._conn.commit()

    def execute(self, sql: str, params: tuple = ()) -> int:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur.lastrowid or 0

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    def query_one(self, sql: str, params: tuple = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None


def _j(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _l(text: str | None, default: Any) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


class AgentRepository:
    def __init__(self, db: Any | None) -> None:
        self.db = db if db is not None else _FallbackDatabase()
        self.db.ensure_schema(DDL)
        self._migrate()
        self._seed_builtins()

    def _migrate(self) -> None:
        for table, column, decl in MIGRATIONS:
            cols = {r["name"] for r in self.db.query(f"PRAGMA table_info({table})")}
            if column not in cols:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    # ------------------------------------------------------------ templates
    def _seed_builtins(self) -> None:
        ts = now()
        for t in BUILTIN_TEMPLATES:
            if self.db.query_one("SELECT id FROM agent_templates WHERE id=?", (t.id,)) is None:
                self.db.execute(
                    "INSERT INTO agent_templates (id,name,role,persona_prompt,allowed_tools,max_steps,temperature,builtin,"
                    "thinking,created_at,updated_at) VALUES (?,?,?,?,?,?,?,1,?,?,?)",
                    (t.id, t.name, t.role, t.persona_prompt, _j(t.allowed_tools), t.max_steps, t.temperature,
                     int(t.thinking), ts, ts),
                )

    @staticmethod
    def _template(row: dict) -> AgentTemplate:
        return AgentTemplate(
            id=row["id"], name=row["name"], role=row["role"], persona_prompt=row["persona_prompt"],
            allowed_tools=_l(row["allowed_tools"], []), max_steps=int(row["max_steps"]),
            temperature=float(row["temperature"]), builtin=bool(row["builtin"]),
            thinking=bool(row.get("thinking") or 0),
        )

    def list_templates(self) -> list[AgentTemplate]:
        rows = self.db.query("SELECT * FROM agent_templates ORDER BY builtin DESC, created_at ASC")
        order = {tid: i for i, tid in enumerate(BUILTIN_IDS)}
        items = [self._template(r) for r in rows]
        return sorted(items, key=lambda t: (0, order.get(t.id, 99)) if t.builtin else (1, 0))

    def get_template(self, template_id: str) -> AgentTemplate | None:
        row = self.db.query_one("SELECT * FROM agent_templates WHERE id=?", (template_id,))
        return self._template(row) if row else None

    def create_template(self, data: dict[str, Any]) -> AgentTemplate:
        tid = str(data.get("id") or new_id())
        if self.get_template(tid) is not None:
            raise ValueError(f"template '{tid}' already exists")
        t = AgentTemplate(
            id=tid, name=str(data.get("name") or "Custom Agent"), role=str(data.get("role") or "Engineer"),
            persona_prompt=str(data.get("persona_prompt") or ""), allowed_tools=list(data.get("allowed_tools") or []),
            max_steps=int(data.get("max_steps") or 30), temperature=float(data.get("temperature", 0.2)), builtin=False,
            thinking=bool(data.get("thinking", False)),
        )
        ts = now()
        self.db.execute(
            "INSERT INTO agent_templates (id,name,role,persona_prompt,allowed_tools,max_steps,temperature,builtin,"
            "thinking,created_at,updated_at) VALUES (?,?,?,?,?,?,?,0,?,?,?)",
            (t.id, t.name, t.role, t.persona_prompt, _j(t.allowed_tools), t.max_steps, t.temperature, int(t.thinking),
             ts, ts),
        )
        return t

    def update_template(self, template_id: str, data: dict[str, Any]) -> AgentTemplate | None:
        t = self.get_template(template_id)
        if t is None:
            return None
        for key in ("name", "role", "persona_prompt"):
            if data.get(key) is not None:
                setattr(t, key, str(data[key]))
        if data.get("allowed_tools") is not None:
            t.allowed_tools = list(data["allowed_tools"])
        if data.get("max_steps") is not None:
            t.max_steps = max(1, int(data["max_steps"]))
        if data.get("temperature") is not None:
            t.temperature = float(data["temperature"])
        if data.get("thinking") is not None:
            t.thinking = bool(data["thinking"])
        self.db.execute(
            "UPDATE agent_templates SET name=?,role=?,persona_prompt=?,allowed_tools=?,max_steps=?,temperature=?,"
            "thinking=?,updated_at=? WHERE id=?",
            (t.name, t.role, t.persona_prompt, _j(t.allowed_tools), t.max_steps, t.temperature, int(t.thinking),
             now(), t.id),
        )
        return t

    def delete_template(self, template_id: str) -> bool:
        t = self.get_template(template_id)
        if t is None:
            return False
        if t.builtin:
            raise PermissionError("built-in templates cannot be deleted")
        self.db.execute("DELETE FROM agent_templates WHERE id=?", (template_id,))
        return True

    # ------------------------------------------------------------ projects
    @staticmethod
    def _project(row: dict) -> Project:
        return Project(
            id=row["id"], name=row["name"], brief=row["brief"], workspace=row["workspace"],
            team=_l(row["team"], []), status=row["status"], error=row.get("error"),
            trusted=bool(row.get("trusted") or 0), created_at=float(row["created_at"]), updated_at=float(row["updated_at"]),
        )

    def create_project(self, project: Project) -> Project:
        self.db.execute(
            "INSERT INTO agent_projects (id,name,brief,workspace,team,status,error,trusted,created_at,updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (project.id, project.name, project.brief, project.workspace, _j(project.team), project.status,
             project.error, int(project.trusted), project.created_at, project.updated_at),
        )
        return project

    def get_project(self, project_id: str) -> Project | None:
        row = self.db.query_one("SELECT * FROM agent_projects WHERE id=?", (project_id,))
        return self._project(row) if row else None

    def list_projects(self) -> list[Project]:
        return [self._project(r) for r in self.db.query("SELECT * FROM agent_projects ORDER BY created_at DESC")]

    def set_project_status(self, project_id: str, status: str, error: str | None = None) -> None:
        self.db.execute(
            "UPDATE agent_projects SET status=?, error=?, updated_at=? WHERE id=?", (status, error, now(), project_id)
        )

    def set_project_trusted(self, project_id: str, trusted: bool) -> None:
        self.db.execute("UPDATE agent_projects SET trusted=?, updated_at=? WHERE id=?",
                        (int(bool(trusted)), now(), project_id))

    def delete_project(self, project_id: str) -> None:
        for table in ("agent_tasks", "agent_instances", "agent_events"):
            self.db.execute(f"DELETE FROM {table} WHERE project_id=?", (project_id,))
        self.db.execute("DELETE FROM agent_projects WHERE id=?", (project_id,))

    # ------------------------------------------------------------ tasks
    @staticmethod
    def _task(row: dict) -> TaskNode:
        return TaskNode(
            id=row["id"], project_id=row["project_id"], title=row["title"], description=row["description"],
            assignee=row["assignee"], status=row["status"], depends_on=_l(row["depends_on"], []),
            acceptance=row["acceptance"], result=row["result"], ord=int(row["ord"]), attempts=int(row["attempts"]),
            files=_l(row.get("files"), []),
        )

    def replace_tasks(self, project_id: str, tasks: list[TaskNode]) -> None:
        self.db.execute("DELETE FROM agent_tasks WHERE project_id=?", (project_id,))
        for t in tasks:
            self.db.execute(
                "INSERT INTO agent_tasks (id,project_id,ord,title,description,assignee,status,depends_on,acceptance,"
                "result,attempts,files,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (t.id, project_id, t.ord, t.title, t.description, t.assignee, t.status, _j(t.depends_on),
                 t.acceptance, t.result, t.attempts, _j(t.files), now()),
            )

    def list_tasks(self, project_id: str) -> list[TaskNode]:
        rows = self.db.query("SELECT * FROM agent_tasks WHERE project_id=? ORDER BY ord ASC", (project_id,))
        return [self._task(r) for r in rows]

    def save_task(self, task: TaskNode) -> None:
        self.db.execute(
            "UPDATE agent_tasks SET status=?, result=?, attempts=?, assignee=?, updated_at=? WHERE id=?",
            (task.status, task.result, task.attempts, task.assignee, now(), task.id),
        )

    # ------------------------------------------------------------ agent instances
    def create_instance(self, inst: AgentInstance) -> AgentInstance:
        self.db.execute(
            "INSERT INTO agent_instances (id,project_id,template_id,name,status,steps_used,tokens_used,history,created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (inst.id, inst.project_id, inst.template_id, inst.name, inst.status, inst.steps_used, inst.tokens_used,
             "[]", now()),
        )
        return inst

    def list_instances(self, project_id: str) -> list[AgentInstance]:
        rows = self.db.query("SELECT * FROM agent_instances WHERE project_id=? ORDER BY created_at ASC, rowid ASC",
                             (project_id,))
        return [
            AgentInstance(id=r["id"], project_id=r["project_id"], template_id=r["template_id"], name=r["name"],
                          status=r["status"], steps_used=int(r["steps_used"]), tokens_used=int(r["tokens_used"]))
            for r in rows
        ]

    def get_history(self, agent_id: str) -> list[dict[str, str]]:
        row = self.db.query_one("SELECT history FROM agent_instances WHERE id=?", (agent_id,))
        return _l(row["history"], []) if row else []

    def save_instance(self, agent_id: str, *, status: str, steps_used: int, tokens_used: int,
                      history: list[dict[str, str]] | None = None) -> None:
        if history is None:
            self.db.execute("UPDATE agent_instances SET status=?, steps_used=?, tokens_used=? WHERE id=?",
                            (status, steps_used, tokens_used, agent_id))
        else:
            self.db.execute(
                "UPDATE agent_instances SET status=?, steps_used=?, tokens_used=?, history=? WHERE id=?",
                (status, steps_used, tokens_used, _j(history), agent_id),
            )

    # ------------------------------------------------------------ events
    def add_event(self, event: AgentEvent) -> int:
        return int(self.db.execute(
            "INSERT INTO agent_events (project_id,type,data,ts) VALUES (?,?,?,?)",
            (event.project_id, event.type, _j(event.data), event.ts),
        ))

    def list_events(self, project_id: str, since: int = 0, limit: int = 2000) -> list[AgentEvent]:
        rows = self.db.query(
            "SELECT * FROM agent_events WHERE project_id=? AND seq>? ORDER BY seq ASC LIMIT ?",
            (project_id, int(since), int(limit)),
        )
        return [AgentEvent(project_id=r["project_id"], type=r["type"], data=_l(r["data"], {}), seq=int(r["seq"]),
                           ts=float(r["ts"])) for r in rows]
