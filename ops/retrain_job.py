"""Weekly walk-forward retrain helper and Champion vs Challenger gatekeeper."""

from __future__ import annotations

import json
import logging
from typing import Any

from shared.config import Settings
from shared.db import connect_postgres

logger = logging.getLogger(__name__)

MIN_MACRO_F1_IMPROVEMENT = 0.01

SELECT_CHAMPION_METRICS_SQL = (
    "SELECT id, version, metrics FROM model_registry WHERE role = 'champion' ORDER BY trained_at DESC LIMIT 1"
)
ARCHIVE_CHAMPION_SQL = "UPDATE model_registry SET role = 'archived' WHERE role = 'champion'"
PROMOTE_MODEL_SQL = "UPDATE model_registry SET role = 'champion' WHERE version = %s"
INSERT_MODEL_SQL = (
    "INSERT INTO model_registry (model_name, version, role, artifact_path, metrics) "
    "VALUES (%s, %s, %s, %s, %s::jsonb) "
    "ON CONFLICT (version) DO UPDATE SET metrics = EXCLUDED.metrics, artifact_path = EXCLUDED.artifact_path"
)


def should_promote_challenger(
    challenger_metrics: dict[str, Any],
    champion_metrics: dict[str, Any] | None,
    *,
    min_improvement: float = MIN_MACRO_F1_IMPROVEMENT,
) -> bool:
    """Promote Challenger if no Champion exists or macro_f1 improves by >= min_improvement."""
    chal_f1 = float(challenger_metrics.get("macro_f1", 0.0))
    if chal_f1 <= 0.0:
        return False
    if not champion_metrics:
        return True
    champ_f1 = float(champion_metrics.get("macro_f1", 0.0))
    return (chal_f1 - champ_f1) >= min_improvement


def register_and_gate_model(
    pg_conn: Any,
    *,
    model_name: str,
    version: str,
    artifact_path: str,
    metrics: dict[str, Any],
) -> str:
    """Register Challenger and promote to Champion if it beats the current Champion."""
    with pg_conn.cursor() as cur:
        cur.execute(SELECT_CHAMPION_METRICS_SQL)
        row = cur.fetchone()
        champ_metrics = row[2] if row else None

        promote = should_promote_challenger(metrics, champ_metrics)
        role = "champion" if promote else "challenger"

        if promote:
            cur.execute(ARCHIVE_CHAMPION_SQL)
        cur.execute(
            INSERT_MODEL_SQL,
            (model_name, version, role, artifact_path, json.dumps(metrics)),
        )
        if promote:
            cur.execute(PROMOTE_MODEL_SQL, (version,))
    pg_conn.commit()
    logger.info("Registered model %s version=%s as role=%s (metrics=%s)", model_name, version, role, metrics)
    return role


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    settings = Settings.from_env()
    pg_conn = connect_postgres(settings)
    try:
        with pg_conn.cursor() as cur:
            cur.execute(SELECT_CHAMPION_METRICS_SQL)
            row = cur.fetchone()
        if row:
            logger.info("Current Champion: version=%s metrics=%s", row[1], row[2])
        else:
            logger.info("No Champion registered yet. Train in Colab/train_lstm and register via register_and_gate_model().")
    finally:
        pg_conn.close()


if __name__ == "__main__":
    main()
