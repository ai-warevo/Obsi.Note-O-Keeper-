"""Recall of `search_vault` on a real vault: one number for an embedder, a reranker or
a search parameter (`todo/retrieval-quality/`).

    uv run python tools/retrieval_benchmark.py --generate   # once: write the question set
    uv run python tools/retrieval_benchmark.py              # replay it, print the recall

`--generate` has the LLM write, for a sample of indexed notes, the question the owner
would ask to get that note back (two in Russian, one in English requested), and appends
the hand-written probes (`--probes`). Replaying makes no LLM call. The language of a
question is detected from its text, never trusted from the generation request.

The hybrid path is the product path: `search_vault` on a live MCP server, which returns
at most 20 notes (the bot asks for 5 by default). The vector-only rank is measured next
to it to tell "the embedder never found it" from "the fusion buried it".

The question set names real notes: it lives under `tmp/` and is never committed. The
tool imports no `notekeeper_*` package; it talks to MCP, PostgreSQL and the embedding
server over their own protocols, so the layer contracts of `AGENTS.md` §1 hold.

Settings come from the environment, then from `.env` in the working directory:
`DB_DSN`; `NK_EVAL_LLM_URL`, `NK_EVAL_LLM_MODEL`, `NK_EVAL_LLM_API_KEY` for
`--generate`; `AI_EMBED_URL`, `AI_EMBED_MODEL`, `AI_EMBED_PREFIX_QUERY` for the
vector-only rank — the same names the MCP server reads, so one `.env` describes both.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import asyncpg
import httpx
from mcp.client.streamable_http import streamable_http_client
from openai import AsyncOpenAI

from mcp import ClientSession

FRAME = re.compile(r'<vault_note path="([^"]*)"')
# Range rather than literal letters: ruff (RUF001) flags Cyrillic look-alikes in strings.
CYRILLIC = re.compile(r"[\u0400-\u04FF]")
LANGUAGES = ("ru", "ru", "en")  # two Russian questions, one English, repeating
LANG_NAME = {"ru": "Russian", "en": "English"}
TOP = (5, 10, 20)  # the bot's default, the old cap, and the pool `search_vault` returns
POOL = 20  # candidates the fusion draws from
QUESTION_SYSTEM = (
    "You write test questions for a note-keeping assistant. Answer with the question only."
)
QUESTION_PROMPT = """\
A note from the owner's Obsidian vault begins like this:

<note path="{path}" heading="{heading}">
{content}
</note>

Write ONE short everyday question (3 to 12 words) that the owner would ask their \
note-keeping assistant when they want exactly the information in this note back. \
Language: {language}. Paraphrase: do not copy the heading or the first line word for word."""


def _read_dotenv(path: Path) -> dict[str, str]:
    """`KEY=VALUE` lines of `.env`; a quoted value loses the quotes and its `\\n` escapes.

    The tool stays a standalone script: no `notekeeper_*` import and no dependency that
    `pyproject.toml` does not declare (the settings modules have their own loader).
    """
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            quote, value = value[0], value[1:-1]
            if quote == '"':
                value = value.replace("\\n", "\n")
        values[name.strip()] = value
    return values


DOTENV = _read_dotenv(Path(".env"))


def env(name: str, default: str = "") -> str:
    """The environment first, then `.env` in the working directory."""
    return os.environ.get(name) or DOTENV.get(name) or default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--generate", action="store_true", help="write the question set")
    parser.add_argument("--questions", type=Path, default=Path("tmp/retrieval_questions.jsonl"))
    parser.add_argument(
        "--probes",
        type=Path,
        default=Path("tmp/retrieval_probes.jsonl"),
        help="hand-written cross-lingual probes that --generate appends",
    )
    parser.add_argument("--count", type=int, default=60, help="generated questions")
    parser.add_argument("--mcp-url", default=env("NK_BENCH_MCP_URL", "http://127.0.0.1:4242/mcp"))
    parser.add_argument("--db-dsn", default=env("DB_DSN"))
    parser.add_argument("--json", type=Path, help="also write every question with its ranks")
    args = parser.parse_args()
    if not args.db_dsn:
        parser.error("DB_DSN is not set: pass --db-dsn or put it in .env")
    return args


def rank_of(paths: list[str], target: str) -> int:
    """1-based place of the first hit on the target note; 0 when the list does not have it."""
    return next((place for place, path in enumerate(paths, 1) if path == target), 0)


def detect_language(text: str) -> str:
    """The language the question is actually in: the model ignores the requested one."""
    return "ru" if CYRILLIC.search(text) else "en"


def _share(ranks: list[int], k: int) -> float:
    return round(sum(1 for r in ranks if 1 <= r <= k) / len(ranks), 3) if ranks else 0.0


def summarize(hybrid: list[int], vector: list[int]) -> dict[str, float]:
    """Recall and MRR of the product path; recall inside the pool for the vector rank."""
    out = {f"recall@{k}": _share(hybrid, k) for k in TOP}
    out["mrr@10"] = (
        round(sum(1 / r for r in hybrid if 1 <= r <= 10) / len(hybrid), 3) if hybrid else 0.0
    )
    out[f"vector@{POOL}"] = _share(vector, POOL) if vector else float("nan")
    return out


def report(results: list[dict[str, Any]]) -> None:
    """One line per question language, the probes apart, then what the top 5 missed."""
    groups = {
        "all": results,
        "ru": [r for r in results if r["lang"] == "ru" and not r["probe"]],
        "en": [r for r in results if r["lang"] == "en" and not r["probe"]],
        "probes": [r for r in results if r["probe"]],
    }
    keys = [f"recall@{k}" for k in TOP] + ["mrr@10", f"vector@{POOL}"]
    print(f"{'set':7} {'n':>3} " + " ".join(f"{key:>10}" for key in keys))
    for name, rows in groups.items():
        if rows:
            line = summarize([r["rank"] for r in rows], [r["vector_rank"] for r in rows])
            print(f"{name:7} {len(rows):>3} " + " ".join(f"{line[key]:>10.3f}" for key in keys))
    missed = [r for r in results if not 1 <= r["rank"] <= TOP[0]]
    print(f"\nnot in the top {TOP[0]}: {len(missed)} of {len(results)}")
    for r in missed[:15]:
        print(
            f"  rank {r['rank'] or '-':>2}  vector {r['vector_rank'] or '-':>3}  {r['question']!r}"
        )


async def _question(model: AsyncOpenAI, name: str, row: Any, language: str) -> str:
    """One question for one note; empty when the model answered anything else."""
    completion = await model.chat.completions.create(
        model=name,
        temperature=0.4,
        max_tokens=80,
        # Free text, no grammar: Qwen4 spends the whole budget on its reasoning and returns
        # a cut-off question (measured: 14 usable of 60, most of them truncated).
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        messages=[
            {"role": "system", "content": QUESTION_SYSTEM},
            {
                "role": "user",
                "content": QUESTION_PROMPT.format(
                    path=row["file_path"],
                    heading=row["heading_path"],
                    content=row["content"],
                    language=LANG_NAME[language],
                ),
            },
        ],
    )
    choice = completion.choices[0] if completion.choices else None
    text = (choice.message.content or "").strip() if choice else ""
    if choice is not None and choice.finish_reason == "length":
        return ""
    if not text or "\n" in text or len(text) > 200 or len(text.split()) < 3 or "**" in text:
        return ""
    return text.strip('"«»')


async def generate(args: argparse.Namespace) -> None:
    """Write the question set once: the probes, then one question per sampled note."""
    pool = await asyncpg.create_pool(args.db_dsn, min_size=1, max_size=1)
    assert pool is not None
    probes = (
        [
            json.loads(line)
            for line in args.probes.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.probes.is_file()
        else []
    )
    # The first chunk of every note; a probe's note is never also a generated question.
    rows = await pool.fetch(
        "SELECT DISTINCT ON (file_path) file_path, heading_path, left(content, 1200) AS content "
        "FROM note_chunks ORDER BY file_path, chunk_index"
    )
    await pool.close()
    rows = [row for row in rows if row["file_path"] not in {probe["path"] for probe in probes}]
    rows.sort(key=lambda row: hashlib.md5(row["file_path"].encode()).hexdigest())
    model = AsyncOpenAI(
        base_url=env("NK_EVAL_LLM_URL", "http://127.0.0.1:8081/v1"),
        api_key=env("NK_EVAL_LLM_API_KEY", "local"),
        timeout=120.0,
    )
    questions: list[dict[str, Any]] = list(probes)
    try:
        accepted = 0
        for row in rows:  # notes until `--count` questions passed the quality filter
            if accepted == args.count:
                break
            language = LANGUAGES[accepted % len(LANGUAGES)]
            question = await _question(
                model, env("NK_EVAL_LLM_MODEL", "qwen4-35b-a3b"), row, language
            )
            if question:
                accepted += 1
                questions.append(
                    {
                        "question": question,
                        "path": row["file_path"],
                        "lang": detect_language(question),
                        "probe": False,
                    }
                )
    finally:
        await model.close()
    args.questions.parent.mkdir(parents=True, exist_ok=True)
    args.questions.write_text(
        "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions), encoding="utf-8"
    )
    print(f"{len(questions)} questions ({len(probes)} probes) written to {args.questions}")


async def _vector_rank(pool: asyncpg.Pool, vector: list[float], path: str) -> int:
    """Exact place of the note's best chunk among all chunks; 0 when it has none.

    Two plain queries rather than `rank() OVER (ORDER BY embedding <=> …)`: a window over
    the whole table lets pgvector's HNSW index scan answer it, and that scan under-fetches
    (it returned *no* row at all for a note the embedder ranks fourth — task 025).
    """
    best = await pool.fetchval(
        "SELECT min(embedding <=> $1::vector) FROM note_chunks WHERE file_path = $2",
        str(vector),
        path,
    )
    if best is None:
        return 0
    closer = await pool.fetchval(
        "SELECT count(*) FROM note_chunks WHERE embedding <=> $1::vector < $2",
        str(vector),
        best,
    )
    return int(closer or 0) + 1


async def run(args: argparse.Namespace) -> None:
    """Replay the question set against the live stack and print the recall."""
    questions = [
        json.loads(line)
        for line in args.questions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pool = await asyncpg.create_pool(args.db_dsn, min_size=1, max_size=1)
    assert pool is not None
    embed_url, embed_model = env("AI_EMBED_URL"), env("AI_EMBED_MODEL")
    results: list[dict[str, Any]] = []
    try:
        async with (
            httpx.AsyncClient(timeout=60.0) as http,
            streamable_http_client(args.mcp_url) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            for question in questions:
                result = await session.call_tool(
                    "search_vault", {"query": question["question"], "limit": TOP[-1]}
                )
                text = (
                    ""
                    if result.is_error
                    else "".join(str(getattr(part, "text", "")) for part in result.content)
                )
                vector_rank = 0
                if embed_url and embed_model:
                    response = await http.post(
                        embed_url,
                        json={
                            "model": embed_model,
                            "input": [env("AI_EMBED_PREFIX_QUERY") + question["question"]],
                        },
                    )
                    response.raise_for_status()
                    vector_rank = await _vector_rank(
                        pool, response.json()["data"][0]["embedding"], question["path"]
                    )
                results.append(
                    {
                        **question,
                        "lang": detect_language(question["question"]),
                        "rank": rank_of(FRAME.findall(text), question["path"]),
                        "vector_rank": vector_rank,
                    }
                )
    finally:
        await pool.close()
    report(results)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    args = parse_args()
    asyncio.run(generate(args) if args.generate else run(args))


if __name__ == "__main__":
    main()
