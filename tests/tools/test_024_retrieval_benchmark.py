"""Pure logic of `tools/retrieval_benchmark.py` (task 024): rank and recall arithmetic."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

TOOL = Path(__file__).resolve().parents[2] / "tools" / "retrieval_benchmark.py"


def _tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("retrieval_benchmark", TOOL)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rank_of_counts_the_first_hit_on_the_target_note() -> None:
    tool = _tool()

    assert tool.rank_of(["A.md", "B.md", "A.md"], "B.md") == 2
    assert tool.rank_of(["A.md"], "B.md") == 0  # not returned at all


def test_summarize_reports_recall_mrr_and_the_vector_pool() -> None:
    tool = _tool()

    # Rank 15 is inside the pool (recall@20) but outside MRR@10: the bound must stay 10.
    line = tool.summarize([1, 0, 7, 15], [1, 30, 5, 20])

    assert line["recall@5"] == 0.25
    assert line["recall@10"] == 0.5
    assert line["recall@20"] == 0.75
    assert line["mrr@10"] == round((1 + 1 / 7) / 4, 3)
    assert line["vector@20"] == 0.75  # ranks 1, 5 and 20 lie inside the pool; 30 does not
    assert tool.summarize([], [])["recall@5"] == 0.0


def test_detect_language_reads_the_question_text() -> None:
    tool = _tool()

    assert tool.detect_language("какой у меня пк") == "ru"  # noqa: RUF001
    assert tool.detect_language("Show me my C# theory notes.") == "en"


def test_read_dotenv_strips_quotes_and_unescapes(tmp_path: Path) -> None:
    tool = _tool()
    path = tmp_path / ".env"
    path.write_text('DB_DSN="postgres://x"\nPREFIX="a\\nb"\n', encoding="utf-8")

    assert tool._read_dotenv(path) == {"DB_DSN": "postgres://x", "PREFIX": "a\nb"}
