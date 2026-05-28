from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    project_root: Path
    knowledge_base_dir: Path
    chroma_dir: Path
    db_path: Path
    collection_name: str
    host: str
    port: int
    retrieval_top_k: int
    retrieval_candidate_k: int
    retrieval_threshold: float
    hybrid_dense_weight: float
    knowledge_base_file: str


def load_settings() -> Settings:
    project_root = _project_root()
    return Settings(
        project_root=project_root,
        knowledge_base_dir=project_root / "knowledge_base",
        chroma_dir=project_root / "chroma_db",
        db_path=project_root / "conversations.db",
        collection_name=os.getenv("RAG_COLLECTION_NAME", "tutoring_course_kb_v4").strip(),
        host=os.getenv("APP_HOST", "127.0.0.1").strip(),
        port=int(os.getenv("APP_PORT", "8000").strip()),
        retrieval_top_k=int(os.getenv("RAG_TOP_K", "4").strip()),
        retrieval_candidate_k=int(os.getenv("RAG_CANDIDATE_TOP_K", "12").strip()),
        retrieval_threshold=float(os.getenv("RAG_DISTANCE_THRESHOLD", "1.25").strip()),
        hybrid_dense_weight=float(os.getenv("HYBRID_DENSE_WEIGHT", "0.7").strip()),
        knowledge_base_file=os.getenv("KNOWLEDGE_BASE_FILE", "家教机构_课程知识库.txt").strip(),
    )
