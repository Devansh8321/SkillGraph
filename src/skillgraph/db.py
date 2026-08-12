from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .extract.models import ExtractConfig, ExtractionRun, Scenario, SkillExtraction, TurnExtraction
from .graph.embed import pack_vector, unpack_vector
from .graph.models import (
    ClusterAssignment,
    ClusterEdge,
    EdgeInstance,
    ScenarioEmbedding,
    ScenarioLabel,
    StageCConfig,
    StageCRun,
    StageDClusterConfig,
    StageDClusterRun,
    StageDConfig,
    StageDRun,
)
from .llm import LLMUsage, redact_secrets
from .models import (
    AgentMessage,
    AgentTrajectory,
    AgentTurn,
    Observation,
    ToolCall,
    Turn,
    TurnKind,
    UserPrompt,
    UserTurn,
    VerifierCheck,
    VerifierResult,
)
from .util import canonical_json, now_iso


SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS agent_trajectories (
    trial_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    schema_version TEXT,
    agent_name TEXT,
    agent_version TEXT,
    reward REAL,
    verifier_json TEXT NOT NULL,
    source_dir TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trajectory_turns (
    id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL REFERENCES agent_trajectories(trial_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    role TEXT NOT NULL,
    step_id TEXT,
    -- user turn fields
    prompt_id TEXT,
    is_initial_prompt INTEGER,
    preamble TEXT,
    task_instruction TEXT,
    initial_terminal TEXT,
    instruction_source TEXT,
    -- agent turn fields
    turn_id TEXT,
    kind TEXT,
    analysis TEXT,
    plan TEXT,
    reasoning TEXT,
    terminal_output TEXT,
    observation_completeness TEXT,
    observation_capture_source TEXT,
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    completion_state TEXT,
    UNIQUE(trial_id, turn_index)
);

CREATE TABLE IF NOT EXISTS extraction_runs (
    id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL REFERENCES agent_trajectories(trial_id) ON DELETE CASCADE,
    model TEXT,
    contract_version TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL,
    sigma0_json TEXT,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    error TEXT,
    llm_calls INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS llm_exchanges (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES extraction_runs(id) ON DELETE CASCADE,
    item_key TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    request_json TEXT NOT NULL,
    response_text TEXT,
    response_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    usage_json TEXT,
    UNIQUE(run_id, item_key, attempt)
);

CREATE TABLE IF NOT EXISTS turn_extractions (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES extraction_runs(id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    turn_id TEXT,
    turn_kind TEXT NOT NULL,
    scenario_json TEXT,
    post_scenario_json TEXT,
    skill_json TEXT,
    sigma_after_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(run_id, turn_index)
);

CREATE TABLE IF NOT EXISTS stage_c_runs (
    id TEXT PRIMARY KEY,
    extraction_run_id TEXT NOT NULL REFERENCES extraction_runs(id) ON DELETE CASCADE,
    trial_id TEXT NOT NULL REFERENCES agent_trajectories(trial_id) ON DELETE CASCADE,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS stage_c_edges (
    edge_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES stage_c_runs(id) ON DELETE CASCADE,
    extraction_run_id TEXT NOT NULL,
    trial_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    turn_id TEXT,
    sigma_pre_id TEXT NOT NULL,
    skill_id TEXT NOT NULL,
    sigma_post_id TEXT NOT NULL,
    sigma_pre_json TEXT NOT NULL,
    skill_json TEXT NOT NULL,
    sigma_post_json TEXT NOT NULL,
    family_key TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(run_id, turn_index)
);

CREATE TABLE IF NOT EXISTS stage_c_scenario_labels (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES stage_c_runs(id) ON DELETE CASCADE,
    local_sigma_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    label TEXT NOT NULL,
    source_summary TEXT,
    scenario_json TEXT NOT NULL,
    request_json TEXT,
    response_json TEXT,
    error TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    created_at TEXT NOT NULL,
    UNIQUE(run_id, local_sigma_id)
);

CREATE INDEX IF NOT EXISTS idx_trajectory_turns_trial ON trajectory_turns(trial_id, turn_index);
CREATE INDEX IF NOT EXISTS idx_trajectory_turns_role ON trajectory_turns(role);
CREATE INDEX IF NOT EXISTS idx_agent_trajectories_task ON agent_trajectories(task_id);
CREATE INDEX IF NOT EXISTS idx_extraction_runs_trial ON extraction_runs(trial_id, status);
CREATE INDEX IF NOT EXISTS idx_turn_extractions_run ON turn_extractions(run_id, turn_index);
CREATE INDEX IF NOT EXISTS idx_stage_c_runs_extraction ON stage_c_runs(extraction_run_id);
CREATE INDEX IF NOT EXISTS idx_stage_c_edges_run ON stage_c_edges(run_id, turn_index);
CREATE INDEX IF NOT EXISTS idx_stage_c_labels_run ON stage_c_scenario_labels(run_id);

CREATE TABLE IF NOT EXISTS stage_d_runs (
    id TEXT PRIMARY KEY,
    stage_c_run_id TEXT NOT NULL REFERENCES stage_c_runs(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    prompt_template_id TEXT NOT NULL,
    dim INTEGER NOT NULL,
    config_json TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS stage_d_embeddings (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES stage_d_runs(id) ON DELETE CASCADE,
    local_sigma_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    label TEXT NOT NULL,
    role TEXT NOT NULL,
    vector BLOB NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(run_id, local_sigma_id)
);

CREATE INDEX IF NOT EXISTS idx_stage_d_runs_stage_c ON stage_d_runs(stage_c_run_id);
CREATE INDEX IF NOT EXISTS idx_stage_d_embeddings_run ON stage_d_embeddings(run_id);

CREATE TABLE IF NOT EXISTS stage_d_cluster_runs (
    id TEXT PRIMARY KEY,
    stage_d_run_id TEXT NOT NULL REFERENCES stage_d_runs(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    knn_k INTEGER NOT NULL,
    distance_threshold REAL NOT NULL,
    louvain_resolution REAL NOT NULL,
    n_unique INTEGER NOT NULL DEFAULT 0,
    n_clusters INTEGER NOT NULL DEFAULT 0,
    config_json TEXT NOT NULL,
    viz_json TEXT,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS stage_d_cluster_assignments (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES stage_d_cluster_runs(id) ON DELETE CASCADE,
    local_sigma_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    cluster_id TEXT NOT NULL,
    louvain_bucket_id TEXT,
    label TEXT NOT NULL,
    role TEXT NOT NULL,
    UNIQUE(run_id, local_sigma_id)
);

CREATE TABLE IF NOT EXISTS stage_d_cluster_edges (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES stage_d_cluster_runs(id) ON DELETE CASCADE,
    edge_id TEXT NOT NULL,
    local_kappa_id TEXT NOT NULL,
    cluster_pre_id TEXT NOT NULL,
    cluster_post_id TEXT NOT NULL,
    UNIQUE(run_id, edge_id)
);

CREATE INDEX IF NOT EXISTS idx_stage_d_cluster_runs_parent ON stage_d_cluster_runs(stage_d_run_id);
CREATE INDEX IF NOT EXISTS idx_stage_d_cluster_assign_run ON stage_d_cluster_assignments(run_id);
CREATE INDEX IF NOT EXISTS idx_stage_d_cluster_edges_run ON stage_d_cluster_edges(run_id);

CREATE TABLE IF NOT EXISTS stage_e_runs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    source_judge_path TEXT NOT NULL,
    source_judge_digest TEXT NOT NULL,
    judge_prompt_version TEXT,
    model_id TEXT,
    n_clusters INTEGER NOT NULL DEFAULT 0,
    n_unique_hashes INTEGER NOT NULL DEFAULT 0,
    n_buckets INTEGER NOT NULL DEFAULT 0,
    llm_calls INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    config_json TEXT NOT NULL,
    report_json TEXT,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS stage_e_cluster_members (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES stage_e_runs(id) ON DELETE CASCADE,
    cluster_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    label TEXT NOT NULL,
    UNIQUE(run_id, content_hash)
);

CREATE TABLE IF NOT EXISTS stage_e_sigma_assignments (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES stage_e_runs(id) ON DELETE CASCADE,
    local_sigma_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    cluster_id TEXT NOT NULL,
    stage_c_run_id TEXT NOT NULL,
    role TEXT NOT NULL,
    label TEXT NOT NULL,
    source_summary TEXT,
    UNIQUE(run_id, local_sigma_id)
);

CREATE TABLE IF NOT EXISTS stage_e_bridges (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES stage_e_runs(id) ON DELETE CASCADE,
    cluster_pre_id TEXT NOT NULL,
    cluster_post_id TEXT NOT NULL,
    kappa_sig TEXT NOT NULL,
    support INTEGER NOT NULL,
    global_skill_id TEXT,
    name TEXT,
    description TEXT,
    failed INTEGER NOT NULL DEFAULT 0,
    exemplar_skill_ids_json TEXT NOT NULL,
    witnesses_json TEXT NOT NULL,
    UNIQUE(run_id, cluster_pre_id, cluster_post_id, kappa_sig)
);

CREATE TABLE IF NOT EXISTS stage_e_llm_exchanges (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES stage_e_runs(id) ON DELETE CASCADE,
    item_key TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    request_json TEXT NOT NULL,
    response_text TEXT,
    response_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    usage_json TEXT,
    failed INTEGER NOT NULL DEFAULT 0,
    UNIQUE(run_id, item_key, attempt)
);

CREATE INDEX IF NOT EXISTS idx_stage_e_members_run ON stage_e_cluster_members(run_id);
CREATE INDEX IF NOT EXISTS idx_stage_e_sigma_run ON stage_e_sigma_assignments(run_id);
CREATE INDEX IF NOT EXISTS idx_stage_e_bridges_run ON stage_e_bridges(run_id);
CREATE INDEX IF NOT EXISTS idx_stage_e_llm_run ON stage_e_llm_exchanges(run_id);
"""


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        turn_cols = {
            row["name"]
            for row in self.rows("PRAGMA table_info(turn_extractions)")
        }
        if turn_cols and "post_scenario_json" not in turn_cols:
            self.execute("ALTER TABLE turn_extractions ADD COLUMN post_scenario_json TEXT")

        run_cols = {
            row["name"]
            for row in self.rows("PRAGMA table_info(extraction_runs)")
        }
        for name, decl in (
            ("llm_calls", "INTEGER NOT NULL DEFAULT 0"),
            ("prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("completion_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("total_tokens", "INTEGER NOT NULL DEFAULT 0"),
        ):
            if run_cols and name not in run_cols:
                self.execute(f"ALTER TABLE extraction_runs ADD COLUMN {name} {decl}")

        exchange_cols = {
            row["name"]
            for row in self.rows("PRAGMA table_info(llm_exchanges)")
        }
        for name, decl in (
            ("prompt_tokens", "INTEGER"),
            ("completion_tokens", "INTEGER"),
            ("total_tokens", "INTEGER"),
            ("usage_json", "TEXT"),
        ):
            if exchange_cols and name not in exchange_cols:
                self.execute(f"ALTER TABLE llm_exchanges ADD COLUMN {name} {decl}")

        cluster_run_cols = {
            row["name"]
            for row in self.rows("PRAGMA table_info(stage_d_cluster_runs)")
        }
        if cluster_run_cols and "viz_json" not in cluster_run_cols:
            self.execute("ALTER TABLE stage_d_cluster_runs ADD COLUMN viz_json TEXT")

        stage_e_cols = {
            row["name"]
            for row in self.rows("PRAGMA table_info(stage_e_runs)")
        }
        for name, decl in (
            ("llm_calls", "INTEGER NOT NULL DEFAULT 0"),
            ("prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("completion_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("total_tokens", "INTEGER NOT NULL DEFAULT 0"),
        ):
            if stage_e_cols and name not in stage_e_cols:
                self.execute(f"ALTER TABLE stage_e_runs ADD COLUMN {name} {decl}")

        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self.connection
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise

    def execute(self, sql: str, parameters: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        return self.connection.execute(sql, parameters)

    def rows(self, sql: str, parameters: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        return list(self.connection.execute(sql, parameters))

    def row(self, sql: str, parameters: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        return self.connection.execute(sql, parameters).fetchone()

    def upsert_trajectory(self, trajectory: AgentTrajectory) -> None:
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO agent_trajectories
                   (trial_id, task_id, schema_version, agent_name, agent_version,
                    reward, verifier_json, source_dir, content_hash, ingested_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(trial_id) DO UPDATE SET
                     task_id=excluded.task_id,
                     schema_version=excluded.schema_version,
                     agent_name=excluded.agent_name,
                     agent_version=excluded.agent_version,
                     reward=excluded.reward,
                     verifier_json=excluded.verifier_json,
                     source_dir=excluded.source_dir,
                     content_hash=excluded.content_hash,
                     ingested_at=excluded.ingested_at""",
                (
                    trajectory.trial_id,
                    trajectory.task_id,
                    trajectory.schema_version,
                    trajectory.agent_name,
                    trajectory.agent_version,
                    trajectory.reward,
                    canonical_json(trajectory.verifier.to_dict()),
                    trajectory.source_dir,
                    trajectory.content_hash,
                    now_iso(),
                ),
            )
            conn.execute("DELETE FROM trajectory_turns WHERE trial_id=?", (trajectory.trial_id,))
            for turn in trajectory.turns:
                if isinstance(turn, UserTurn):
                    conn.execute(
                        """INSERT INTO trajectory_turns
                           (id, trial_id, turn_index, role, step_id, prompt_id, is_initial_prompt,
                            preamble, task_instruction, initial_terminal, instruction_source,
                            tool_calls_json)
                           VALUES (?, ?, ?, 'user', ?, ?, ?, ?, ?, ?, ?, '[]')""",
                        (
                            f"{trajectory.trial_id}:turn:{turn.index}",
                            trajectory.trial_id,
                            turn.index,
                            turn.step_id,
                            turn.prompt_id,
                            1 if turn.is_initial_prompt else 0,
                            turn.prompt.preamble,
                            turn.prompt.task_instruction,
                            turn.prompt.initial_terminal,
                            turn.prompt.instruction_source,
                        ),
                    )
                elif isinstance(turn, AgentTurn):
                    conn.execute(
                        """INSERT INTO trajectory_turns
                           (id, trial_id, turn_index, role, step_id, turn_id, kind,
                            analysis, plan, reasoning, terminal_output,
                            observation_completeness, observation_capture_source,
                            tool_calls_json, completion_state)
                           VALUES (?, ?, ?, 'agent', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            f"{trajectory.trial_id}:turn:{turn.index}",
                            trajectory.trial_id,
                            turn.index,
                            turn.step_id,
                            turn.turn_id,
                            turn.kind.value,
                            turn.message.analysis,
                            turn.message.plan,
                            turn.message.reasoning,
                            turn.observation.terminal_output,
                            turn.observation.completeness,
                            turn.observation.capture_source,
                            canonical_json([call.to_dict() for call in turn.tool_calls]),
                            turn.completion_state,
                        ),
                    )
                else:
                    raise TypeError(f"Unsupported turn type: {type(turn)!r}")

    def upsert_trial(self, trial: AgentTrajectory) -> None:
        self.upsert_trajectory(trial)

    def get_trajectory(self, trial_id: str) -> AgentTrajectory | None:
        row = self.row("SELECT * FROM agent_trajectories WHERE trial_id=?", (trial_id,))
        if row is None:
            return None
        turn_rows = self.rows(
            "SELECT * FROM trajectory_turns WHERE trial_id=? ORDER BY turn_index",
            (trial_id,),
        )
        return _trajectory_from_rows(row, turn_rows)

    def get_trial(self, trial_id: str) -> AgentTrajectory | None:
        return self.get_trajectory(trial_id)

    def list_trial_ids(self) -> list[str]:
        return [
            row["trial_id"]
            for row in self.rows("SELECT trial_id FROM agent_trajectories ORDER BY trial_id")
        ]

    def summary(self) -> dict[str, Any]:
        kind_counts = [
            dict(row)
            for row in self.rows(
                """SELECT kind, COUNT(*) AS count FROM trajectory_turns
                   WHERE role='agent' AND kind IS NOT NULL
                   GROUP BY kind ORDER BY kind"""
            )
        ]
        role_counts = [
            dict(row)
            for row in self.rows(
                "SELECT role, COUNT(*) AS count FROM trajectory_turns GROUP BY role ORDER BY role"
            )
        ]
        extract_counts = [
            dict(row)
            for row in self.rows(
                "SELECT status, COUNT(*) AS count FROM extraction_runs GROUP BY status ORDER BY status"
            )
        ]
        usage_row = self.row(
            """SELECT COALESCE(SUM(llm_calls), 0) AS llm_calls,
                      COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                      COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                      COALESCE(SUM(total_tokens), 0) AS total_tokens
               FROM extraction_runs"""
        )
        return {
            "trajectories": self.row("SELECT COUNT(*) AS n FROM agent_trajectories")["n"],
            "turns": self.row("SELECT COUNT(*) AS n FROM trajectory_turns")["n"],
            "turn_roles": role_counts,
            "turn_kinds": kind_counts,
            "extraction_runs": extract_counts,
            "usage": {
                "llm_calls": int(usage_row["llm_calls"]),
                "prompt_tokens": int(usage_row["prompt_tokens"]),
                "completion_tokens": int(usage_row["completion_tokens"]),
                "total_tokens": int(usage_row["total_tokens"]),
            },
            "reward_positive": self.row(
                "SELECT COUNT(*) AS n FROM agent_trajectories WHERE reward IS NOT NULL AND reward > 0"
            )["n"],
            "reward_zero": self.row(
                "SELECT COUNT(*) AS n FROM agent_trajectories WHERE reward IS NOT NULL AND reward = 0"
            )["n"],
        }

    def create_extraction_run(
        self,
        *,
        run_id: str,
        trial_id: str,
        model: str | None,
        contract_version: str,
        config: ExtractConfig,
    ) -> None:
        self.execute(
            """INSERT INTO extraction_runs
               (id, trial_id, model, contract_version, config_json, status, started_at)
               VALUES (?, ?, ?, ?, ?, 'running', ?)""",
            (run_id, trial_id, model, contract_version, canonical_json(config.to_dict()), now_iso()),
        )
        self.connection.commit()

    def set_extraction_status(self, run_id: str, status: str, error: str | None = None) -> None:
        safe_error = redact_secrets(error) if error else None
        self.execute(
            "UPDATE extraction_runs SET status=?, completed_at=?, error=? WHERE id=?",
            (status, now_iso(), safe_error, run_id),
        )
        self.connection.commit()

    def record_llm_exchange(
        self,
        *,
        run_id: str,
        item_key: str,
        attempt: int,
        request: dict[str, Any],
        response_text: str | None,
        response: dict[str, Any] | None,
        error: str | None,
        usage: LLMUsage | None = None,
    ) -> None:
        usage = usage or LLMUsage()
        exchange_id = f"exchange_{run_id}_{item_key}_{attempt}".replace(":", "_")
        safe_error = redact_secrets(error) if error else None
        self.execute(
            """INSERT INTO llm_exchanges
               (id, run_id, item_key, attempt, request_json, response_text,
                response_json, error, created_at,
                prompt_tokens, completion_tokens, total_tokens, usage_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                exchange_id,
                run_id,
                item_key,
                attempt,
                canonical_json(request),
                response_text,
                canonical_json(response) if response is not None else None,
                safe_error,
                now_iso(),
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
                canonical_json(usage.to_dict()),
            ),
        )
        # Roll up only successful provider calls that returned usage, and always count the call.
        prompt_delta = int(usage.prompt_tokens or 0)
        completion_delta = int(usage.completion_tokens or 0)
        total_delta = int(
            usage.total_tokens
            if usage.total_tokens is not None
            else prompt_delta + completion_delta
        )
        self.execute(
            """UPDATE extraction_runs
               SET llm_calls = llm_calls + 1,
                   prompt_tokens = prompt_tokens + ?,
                   completion_tokens = completion_tokens + ?,
                   total_tokens = total_tokens + ?
               WHERE id=?""",
            (prompt_delta, completion_delta, total_delta, run_id),
        )
        self.connection.commit()

    def get_run_usage(self, run_id: str) -> dict[str, Any]:
        row = self.row(
            """SELECT llm_calls, prompt_tokens, completion_tokens, total_tokens
               FROM extraction_runs WHERE id=?""",
            (run_id,),
        )
        if row is None:
            return {
                "llm_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        return {
            "llm_calls": int(row["llm_calls"] or 0),
            "prompt_tokens": int(row["prompt_tokens"] or 0),
            "completion_tokens": int(row["completion_tokens"] or 0),
            "total_tokens": int(row["total_tokens"] or 0),
        }

    def insert_turn_extraction(self, run_id: str, result: TurnExtraction) -> None:
        self.execute(
            """INSERT INTO turn_extractions
               (id, run_id, turn_index, turn_id, turn_kind, scenario_json,
                post_scenario_json, skill_json, sigma_after_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                f"{run_id}:turn:{result.turn_index}",
                run_id,
                result.turn_index,
                result.turn_id,
                result.kind.value,
                canonical_json(result.scenario.to_dict()) if result.scenario else None,
                canonical_json(result.post_scenario.to_dict()) if result.post_scenario else None,
                canonical_json(result.skill.to_dict()) if result.skill else None,
                canonical_json(result.sigma_after.to_dict()),
                now_iso(),
            ),
        )
        self.connection.commit()

    def update_turn_edge(
        self,
        run_id: str,
        turn_index: int,
        *,
        skill: SkillExtraction,
        post_scenario: Scenario,
    ) -> None:
        self.execute(
            """UPDATE turn_extractions
               SET skill_json=?, post_scenario_json=?
               WHERE run_id=? AND turn_index=?""",
            (
                canonical_json(skill.to_dict()),
                canonical_json(post_scenario.to_dict()),
                run_id,
                turn_index,
            ),
        )
        self.connection.commit()

    def get_extraction(self, run_id: str) -> ExtractionRun | None:
        row = self.row("SELECT * FROM extraction_runs WHERE id=?", (run_id,))
        if row is None:
            return None
        turn_rows = self.rows(
            "SELECT * FROM turn_extractions WHERE run_id=? ORDER BY turn_index",
            (run_id,),
        )
        turns: list[TurnExtraction] = []
        for turn_row in turn_rows:
            scenario = None
            if turn_row["scenario_json"]:
                scenario = Scenario.from_dict(json.loads(turn_row["scenario_json"]))
            post_scenario = None
            if turn_row["post_scenario_json"]:
                post_scenario = Scenario.from_dict(json.loads(turn_row["post_scenario_json"]))
            skill = None
            if turn_row["skill_json"]:
                skill = SkillExtraction.from_dict(json.loads(turn_row["skill_json"]))
            turns.append(
                TurnExtraction(
                    trial_id=row["trial_id"],
                    turn_index=int(turn_row["turn_index"]),
                    turn_id=turn_row["turn_id"],
                    kind=TurnKind(turn_row["turn_kind"]),
                    scenario=scenario,
                    skill=skill,
                    sigma_after=Scenario.from_dict(json.loads(turn_row["sigma_after_json"])),
                    post_scenario=post_scenario,
                )
            )
        return ExtractionRun(
            run_id=row["id"],
            trial_id=row["trial_id"],
            model=row["model"],
            status=row["status"],
            turns=turns,
            error=row["error"],
            usage=self.get_run_usage(row["id"]),
        )

    def create_stage_c_run(
        self,
        *,
        run_id: str,
        extraction_run_id: str,
        trial_id: str,
        config: StageCConfig,
    ) -> None:
        self.execute(
            """INSERT INTO stage_c_runs
               (id, extraction_run_id, trial_id, config_json, status, started_at)
               VALUES (?, ?, ?, ?, 'running', ?)""",
            (
                run_id,
                extraction_run_id,
                trial_id,
                canonical_json(config.to_dict()),
                now_iso(),
            ),
        )
        self.connection.commit()

    def set_stage_c_status(self, run_id: str, status: str, error: str | None = None) -> None:
        safe_error = redact_secrets(error) if error else None
        self.execute(
            "UPDATE stage_c_runs SET status=?, completed_at=?, error=? WHERE id=?",
            (status, now_iso(), safe_error, run_id),
        )
        self.connection.commit()

    def insert_stage_c_edges(self, run_id: str, edges: list[EdgeInstance]) -> None:
        for edge in edges:
            self.execute(
                """INSERT INTO stage_c_edges
                   (edge_id, run_id, extraction_run_id, trial_id, turn_index, turn_id,
                    sigma_pre_id, skill_id, sigma_post_id,
                    sigma_pre_json, skill_json, sigma_post_json, family_key, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    edge.edge_id,
                    run_id,
                    edge.extraction_run_id,
                    edge.trial_id,
                    edge.turn_index,
                    edge.turn_id,
                    edge.sigma_pre_id,
                    edge.skill_id,
                    edge.sigma_post_id,
                    canonical_json(edge.sigma_pre.to_dict()),
                    canonical_json(edge.skill.to_dict()),
                    canonical_json(edge.sigma_post.to_dict()),
                    edge.family_key,
                    now_iso(),
                ),
            )
        self.connection.commit()

    def insert_stage_c_labels(self, run_id: str, labels: list[ScenarioLabel]) -> None:
        for item in labels:
            scenario = item.scenario
            scenario_json = (
                canonical_json(scenario.to_dict()) if scenario is not None else "{}"
            )
            self.execute(
                """INSERT INTO stage_c_scenario_labels
                   (id, run_id, local_sigma_id, role, content_hash, label, source_summary,
                    scenario_json, request_json, response_json, error,
                    prompt_tokens, completion_tokens, total_tokens, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"{run_id}:label:{item.local_sigma_id}",
                    run_id,
                    item.local_sigma_id,
                    item.role,
                    item.content_hash,
                    item.label,
                    item.source_summary,
                    scenario_json,
                    canonical_json(item.request) if item.request is not None else None,
                    canonical_json(item.response) if item.response is not None else None,
                    redact_secrets(item.error) if item.error else None,
                    item.prompt_tokens,
                    item.completion_tokens,
                    item.total_tokens,
                    now_iso(),
                ),
            )
        self.connection.commit()

    def get_stage_c_run(self, run_id: str) -> StageCRun | None:
        row = self.row("SELECT * FROM stage_c_runs WHERE id=?", (run_id,))
        if row is None:
            return None
        edge_rows = self.rows(
            "SELECT * FROM stage_c_edges WHERE run_id=? ORDER BY turn_index",
            (run_id,),
        )
        edges: list[EdgeInstance] = []
        for edge_row in edge_rows:
            edges.append(
                EdgeInstance(
                    edge_id=edge_row["edge_id"],
                    extraction_run_id=edge_row["extraction_run_id"],
                    trial_id=edge_row["trial_id"],
                    turn_index=int(edge_row["turn_index"]),
                    turn_id=edge_row["turn_id"],
                    sigma_pre_id=edge_row["sigma_pre_id"],
                    skill_id=edge_row["skill_id"],
                    sigma_post_id=edge_row["sigma_post_id"],
                    sigma_pre=Scenario.from_dict(json.loads(edge_row["sigma_pre_json"])),
                    skill=SkillExtraction.from_dict(json.loads(edge_row["skill_json"])),
                    sigma_post=Scenario.from_dict(json.loads(edge_row["sigma_post_json"])),
                    family_key=edge_row["family_key"],
                )
            )
        label_rows = self.rows(
            """SELECT * FROM stage_c_scenario_labels
               WHERE run_id=? ORDER BY created_at, local_sigma_id""",
            (run_id,),
        )
        labels: list[ScenarioLabel] = []
        for label_row in label_rows:
            scenario = None
            if label_row["scenario_json"]:
                scenario = Scenario.from_dict(json.loads(label_row["scenario_json"]))
            request = None
            if label_row["request_json"]:
                request = json.loads(label_row["request_json"])
            response = None
            if label_row["response_json"]:
                response = json.loads(label_row["response_json"])
            labels.append(
                ScenarioLabel(
                    local_sigma_id=label_row["local_sigma_id"],
                    label=label_row["label"],
                    role=label_row["role"],
                    content_hash=label_row["content_hash"],
                    source_summary=label_row["source_summary"],
                    scenario=scenario,
                    request=request,
                    response=response,
                    error=label_row["error"],
                    prompt_tokens=label_row["prompt_tokens"],
                    completion_tokens=label_row["completion_tokens"],
                    total_tokens=label_row["total_tokens"],
                )
            )
        return StageCRun(
            run_id=row["id"],
            extraction_run_id=row["extraction_run_id"],
            trial_id=row["trial_id"],
            status=row["status"],
            edges=edges,
            labels=labels,
            error=row["error"],
        )

    def create_stage_d_run(
        self,
        *,
        run_id: str,
        stage_c_run_id: str,
        embedding_model: str,
        prompt_template_id: str,
        dim: int,
        config: StageDConfig,
    ) -> None:
        self.execute(
            """INSERT INTO stage_d_runs
               (id, stage_c_run_id, status, embedding_model, prompt_template_id,
                dim, config_json, started_at)
               VALUES (?, ?, 'running', ?, ?, ?, ?, ?)""",
            (
                run_id,
                stage_c_run_id,
                embedding_model,
                prompt_template_id,
                dim,
                canonical_json(config.to_dict()),
                now_iso(),
            ),
        )
        self.connection.commit()

    def update_stage_d_dim(self, run_id: str, dim: int) -> None:
        self.execute("UPDATE stage_d_runs SET dim=? WHERE id=?", (dim, run_id))
        self.connection.commit()

    def set_stage_d_status(self, run_id: str, status: str, error: str | None = None) -> None:
        safe_error = redact_secrets(error) if error else None
        self.execute(
            "UPDATE stage_d_runs SET status=?, completed_at=?, error=? WHERE id=?",
            (status, now_iso(), safe_error, run_id),
        )
        self.connection.commit()

    def insert_stage_d_embeddings(self, run_id: str, rows: list[ScenarioEmbedding]) -> None:
        for item in rows:
            self.execute(
                """INSERT INTO stage_d_embeddings
                   (id, run_id, local_sigma_id, content_hash, label, role, vector, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"{run_id}:emb:{item.local_sigma_id}",
                    run_id,
                    item.local_sigma_id,
                    item.content_hash,
                    item.label,
                    item.role,
                    pack_vector(item.vector),
                    now_iso(),
                ),
            )
        self.connection.commit()

    def get_stage_d_run(self, run_id: str) -> StageDRun | None:
        row = self.row("SELECT * FROM stage_d_runs WHERE id=?", (run_id,))
        if row is None:
            return None
        emb_rows = self.rows(
            """SELECT * FROM stage_d_embeddings
               WHERE run_id=? ORDER BY created_at, local_sigma_id""",
            (run_id,),
        )
        embeddings: list[ScenarioEmbedding] = []
        hashes: set[str] = set()
        for emb_row in emb_rows:
            hashes.add(emb_row["content_hash"])
            embeddings.append(
                ScenarioEmbedding(
                    local_sigma_id=emb_row["local_sigma_id"],
                    content_hash=emb_row["content_hash"],
                    label=emb_row["label"],
                    role=emb_row["role"],
                    vector=tuple(unpack_vector(emb_row["vector"])),
                )
            )
        return StageDRun(
            run_id=row["id"],
            stage_c_run_id=row["stage_c_run_id"],
            status=row["status"],
            embedding_model=row["embedding_model"],
            prompt_template_id=row["prompt_template_id"],
            dim=int(row["dim"]),
            embeddings=embeddings,
            error=row["error"],
            unique_hashes=len(hashes),
        )

    def create_stage_d_cluster_run(
        self,
        *,
        run_id: str,
        stage_d_run_id: str,
        config: StageDClusterConfig,
    ) -> None:
        self.execute(
            """INSERT INTO stage_d_cluster_runs
               (id, stage_d_run_id, status, knn_k, distance_threshold, louvain_resolution,
                n_unique, n_clusters, config_json, started_at)
               VALUES (?, ?, 'running', ?, ?, ?, 0, 0, ?, ?)""",
            (
                run_id,
                stage_d_run_id,
                int(config.knn_k),
                float(config.distance_threshold),
                float(config.louvain_resolution),
                canonical_json(config.to_dict()),
                now_iso(),
            ),
        )
        self.connection.commit()

    def finish_stage_d_cluster_run(
        self,
        run_id: str,
        *,
        status: str,
        n_unique: int = 0,
        n_clusters: int = 0,
        viz: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        safe_error = redact_secrets(error) if error else None
        viz_json = canonical_json(viz) if viz is not None else None
        self.execute(
            """UPDATE stage_d_cluster_runs
               SET status=?, n_unique=?, n_clusters=?, viz_json=?, completed_at=?, error=?
               WHERE id=?""",
            (status, n_unique, n_clusters, viz_json, now_iso(), safe_error, run_id),
        )
        self.connection.commit()

    def insert_stage_d_cluster_assignments(
        self, run_id: str, rows: list[ClusterAssignment]
    ) -> None:
        for item in rows:
            self.execute(
                """INSERT INTO stage_d_cluster_assignments
                   (id, run_id, local_sigma_id, content_hash, cluster_id,
                    louvain_bucket_id, label, role)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"{run_id}:asg:{item.local_sigma_id}",
                    run_id,
                    item.local_sigma_id,
                    item.content_hash,
                    item.cluster_id,
                    item.louvain_bucket_id,
                    item.label,
                    item.role,
                ),
            )
        self.connection.commit()

    def insert_stage_d_cluster_edges(self, run_id: str, rows: list[ClusterEdge]) -> None:
        for item in rows:
            self.execute(
                """INSERT INTO stage_d_cluster_edges
                   (id, run_id, edge_id, local_kappa_id, cluster_pre_id, cluster_post_id)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    f"{run_id}:cedge:{item.edge_id}",
                    run_id,
                    item.edge_id,
                    item.local_kappa_id,
                    item.cluster_pre_id,
                    item.cluster_post_id,
                ),
            )
        self.connection.commit()

    def get_stage_d_cluster_run(self, run_id: str) -> StageDClusterRun | None:
        row = self.row("SELECT * FROM stage_d_cluster_runs WHERE id=?", (run_id,))
        if row is None:
            return None
        asg_rows = self.rows(
            """SELECT * FROM stage_d_cluster_assignments
               WHERE run_id=? ORDER BY cluster_id, local_sigma_id""",
            (run_id,),
        )
        assignments = [
            ClusterAssignment(
                local_sigma_id=item["local_sigma_id"],
                cluster_id=item["cluster_id"],
                content_hash=item["content_hash"],
                label=item["label"],
                role=item["role"],
                louvain_bucket_id=item["louvain_bucket_id"],
            )
            for item in asg_rows
        ]
        edge_rows = self.rows(
            """SELECT * FROM stage_d_cluster_edges
               WHERE run_id=? ORDER BY edge_id""",
            (run_id,),
        )
        edges = [
            ClusterEdge(
                edge_id=item["edge_id"],
                local_kappa_id=item["local_kappa_id"],
                cluster_pre_id=item["cluster_pre_id"],
                cluster_post_id=item["cluster_post_id"],
            )
            for item in edge_rows
        ]
        viz_raw = row["viz_json"] if "viz_json" in row.keys() else None
        viz = json.loads(viz_raw) if viz_raw else None
        config_payload = json.loads(row["config_json"]) if row["config_json"] else {}
        coarse = bool(config_payload.get("coarse", False))
        return StageDClusterRun(
            run_id=row["id"],
            stage_d_run_id=row["stage_d_run_id"],
            status=row["status"],
            knn_k=int(row["knn_k"]),
            distance_threshold=float(row["distance_threshold"]),
            louvain_resolution=float(row["louvain_resolution"]),
            n_unique=int(row["n_unique"]),
            n_clusters=int(row["n_clusters"]),
            coarse=coarse,
            assignments=assignments,
            edges=edges,
            viz=viz,
            error=row["error"],
        )

    # ── Stage E ─────────────────────────────────────────────────────────

    def create_stage_e_run(
        self,
        *,
        run_id: str,
        source_judge_path: str,
        source_judge_digest: str,
        judge_prompt_version: str,
        model_id: str | None,
        n_clusters: int,
        n_unique_hashes: int,
        config: dict[str, Any],
    ) -> None:
        self.execute(
            """INSERT INTO stage_e_runs
               (id, status, source_judge_path, source_judge_digest, judge_prompt_version,
                model_id, n_clusters, n_unique_hashes, n_buckets, config_json, started_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)""",
            (
                run_id,
                "running",
                source_judge_path,
                source_judge_digest,
                judge_prompt_version or None,
                model_id,
                n_clusters,
                n_unique_hashes,
                json.dumps(config, ensure_ascii=False),
                now_iso(),
            ),
        )
        self.connection.commit()

    def finish_stage_e_run(
        self,
        run_id: str,
        *,
        status: str,
        n_buckets: int = 0,
        report_json: str | None = None,
        error: str | None = None,
        llm_calls: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
    ) -> None:
        self.execute(
            """UPDATE stage_e_runs
               SET status=?, n_buckets=?, report_json=?, completed_at=?, error=?,
                   llm_calls=?, prompt_tokens=?, completion_tokens=?, total_tokens=?
               WHERE id=?""",
            (
                status,
                n_buckets,
                report_json,
                now_iso(),
                error,
                llm_calls,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                run_id,
            ),
        )
        self.connection.commit()

    def insert_stage_e_cluster_members(self, run_id: str, members: list[Any]) -> None:
        for m in members:
            self.execute(
                """INSERT INTO stage_e_cluster_members
                   (id, run_id, cluster_id, content_hash, label)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    f"{run_id}:mem:{m.content_hash}",
                    run_id,
                    m.cluster_id,
                    m.content_hash,
                    m.label,
                ),
            )
        self.connection.commit()

    def insert_stage_e_sigma_assignments(self, run_id: str, rows: list[Any]) -> None:
        for a in rows:
            self.execute(
                """INSERT INTO stage_e_sigma_assignments
                   (id, run_id, local_sigma_id, content_hash, cluster_id,
                    stage_c_run_id, role, label, source_summary)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"{run_id}:sig:{a.local_sigma_id}",
                    run_id,
                    a.local_sigma_id,
                    a.content_hash,
                    a.cluster_id,
                    a.stage_c_run_id,
                    a.role,
                    a.label,
                    a.source_summary,
                ),
            )
        self.connection.commit()

    def insert_stage_e_bridges(self, run_id: str, buckets: list[Any]) -> None:
        for b in buckets:
            gs = b.global_skill
            self.execute(
                """INSERT INTO stage_e_bridges
                   (id, run_id, cluster_pre_id, cluster_post_id, kappa_sig, support,
                    global_skill_id, name, description, failed,
                    exemplar_skill_ids_json, witnesses_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"{run_id}:br:{b.cluster_pre}:{b.cluster_post}",
                    run_id,
                    b.cluster_pre,
                    b.cluster_post,
                    "outbound_pair",
                    b.support,
                    gs.global_skill_id if gs else None,
                    gs.name if gs else None,
                    gs.description if gs else None,
                    1 if (gs and gs.failed) else 0,
                    json.dumps([w.skill_id for w in b.witnesses], ensure_ascii=False),
                    json.dumps([w.to_dict() for w in b.witnesses], ensure_ascii=False),
                ),
            )
        self.connection.commit()

    def insert_stage_e_llm_exchanges(self, run_id: str, records: list[Any]) -> None:
        for r in records:
            usage = r.usage if isinstance(getattr(r, "usage", None), dict) else {}
            self.execute(
                """INSERT INTO stage_e_llm_exchanges
                   (id, run_id, item_key, attempt, request_json, response_text,
                    response_json, error, created_at,
                    prompt_tokens, completion_tokens, total_tokens, usage_json, failed)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"{run_id}:llm:{r.item_key}:{r.attempt}".replace(" ", "_"),
                    run_id,
                    r.item_key,
                    int(r.attempt),
                    json.dumps(r.request, ensure_ascii=False),
                    r.response_text,
                    json.dumps(r.response, ensure_ascii=False) if r.response is not None else None,
                    r.error,
                    now_iso(),
                    usage.get("prompt_tokens"),
                    usage.get("completion_tokens"),
                    usage.get("total_tokens"),
                    json.dumps(usage, ensure_ascii=False),
                    1 if r.failed else 0,
                ),
            )
        self.connection.commit()


def _trajectory_from_rows(trial_row: sqlite3.Row, turn_rows: list[sqlite3.Row]) -> AgentTrajectory:
    verifier_payload = json.loads(trial_row["verifier_json"])
    checks = tuple(
        VerifierCheck(name=item["name"], passed=item.get("passed"))
        for item in verifier_payload.get("checks") or []
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    )
    verifier = VerifierResult(
        passed=verifier_payload.get("passed"),
        reward=verifier_payload.get("reward"),
        checks=checks,
    )
    turns: list[Turn] = []
    for row in turn_rows:
        if row["role"] == "user":
            turns.append(
                UserTurn(
                    index=int(row["turn_index"]),
                    step_id=row["step_id"],
                    prompt_id=row["prompt_id"],
                    is_initial_prompt=bool(row["is_initial_prompt"]),
                    prompt=UserPrompt(
                        preamble=row["preamble"] or "",
                        task_instruction=row["task_instruction"] or "",
                        initial_terminal=row["initial_terminal"] or "",
                        instruction_source=row["instruction_source"] or "trajectory",
                    ),
                )
            )
            continue
        tool_payloads = json.loads(row["tool_calls_json"] or "[]")
        tool_calls = tuple(
            ToolCall(name=item["name"], command=item.get("command"))
            for item in tool_payloads
        )
        turns.append(
            AgentTurn(
                index=int(row["turn_index"]),
                turn_id=row["turn_id"],
                step_id=row["step_id"],
                kind=TurnKind(row["kind"]),
                message=AgentMessage(
                    analysis=row["analysis"],
                    plan=row["plan"],
                    reasoning=row["reasoning"],
                ),
                observation=Observation(
                    terminal_output=row["terminal_output"],
                    completeness=row["observation_completeness"],
                    capture_source=row["observation_capture_source"],
                ),
                tool_calls=tool_calls,
                completion_state=row["completion_state"],
            )
        )
    return AgentTrajectory(
        trial_id=trial_row["trial_id"],
        task_id=trial_row["task_id"],
        agent_name=trial_row["agent_name"],
        agent_version=trial_row["agent_version"],
        schema_version=trial_row["schema_version"],
        reward=trial_row["reward"],
        verifier=verifier,
        turns=tuple(turns),
        source_dir=trial_row["source_dir"],
        content_hash=trial_row["content_hash"],
    )
