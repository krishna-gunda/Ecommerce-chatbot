"""
run_eval.py
-----------
The Phase 2 evaluation harness for the E-commerce Support Chatbot.

What it measures (and why each part exists):

  1. RETRIEVAL  - Does the same Chroma retriever the app uses actually find the
                  golden passage? We call the retriever directly, because the
                  agent does not expose the chunks it retrieved.
                  Metrics: Hit@1, Hit@3, MRR, and expected-source Hit@3.

  2. TOOL USE   - Did the agent call the right tool(s) with the right arguments?
                  Captured with a LangChain callback handler, so app code is
                  untouched. Multi-turn cases are scored turn by turn.

  3. ANSWER     - Two independent checks:
                  a) deterministic must_contain / must_not_contain substrings,
                  b) a custom gpt-4o-mini LLM judge against the reference answer.

  4. COST/SPEED - Wall-clock latency, token usage, and an estimated USD cost.
                  Token usage comes from the model's own usage metadata.

Outputs:
  eval/results.json  full machine-readable results (git-ignored)
  eval/report.md     human-readable report (committed)

Run from the project root:
  python eval/run_eval.py
  python eval/run_eval.py --limit 5          # smoke test
  python eval/run_eval.py --no-judge         # skip the paid judge
  python eval/run_eval.py --category policy  # one category
  python eval/run_eval.py --case MT-004      # one case
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import os
import re
import warnings
import subprocess
import sys
import time
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths and environment
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # agent.py and tools.py use relative paths (./chroma_db, data/...)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

if not os.environ.get("OPENAI_API_KEY"):
    print("ERROR: OPENAI_API_KEY is not set (check .env). Refusing to run.")
    raise SystemExit(2)

# ---------------------------------------------------------------------------
# Instrumentation patch (eval-side only, app code unchanged)
# ---------------------------------------------------------------------------
# The agent streams its model output internally. Streamed responses omit token
# usage unless `stream_options={"include_usage": true}` is requested. Setting
# stream_usage=True makes the usage metadata available so the harness can
# report real token counts. It does not change the answer text or app behavior.
from langchain_openai import ChatOpenAI  # noqa: E402

_ORIGINAL_CHATOPENAI_INIT = ChatOpenAI.__init__


def _chatopenai_init_with_usage(self, *args, **kwargs):  # type: ignore[no-untyped-def]
    kwargs.setdefault("stream_usage", True)
    _ORIGINAL_CHATOPENAI_INIT(self, *args, **kwargs)


ChatOpenAI.__init__ = _chatopenai_init_with_usage  # type: ignore[method-assign]

from langchain_chroma import Chroma  # noqa: E402
from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402
from langchain_openai import OpenAIEmbeddings  # noqa: E402

import tiktoken  # noqa: E402

from judge import Judge  # noqa: E402
from pricing import EMBEDDING_3_SMALL_PER_1M, embedding_cost_usd, llm_cost_usd  # noqa: E402

GOLDEN_PATH = ROOT / "eval" / "golden_set.json"
RESULTS_PATH = ROOT / "eval" / "results.json"
REPORT_PATH = ROOT / "eval" / "report.md"
VALIDATOR_PATH = ROOT / "eval" / "validate_golden_set.py"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "ecommerce_policies"
RETRIEVER_K = 3

TOKENIZER = tiktoken.get_encoding("cl100k_base")

CATEGORY_ORDER = [
    "policy",
    "order_lookup",
    "multi_turn",
    "policy_and_order",
    "out_of_scope",
    "tricky",
]


# ---------------------------------------------------------------------------
# Callback capture: tool calls, LLM token usage, per-call latency
# ---------------------------------------------------------------------------


def _tool_input_to_args(input_str: Any) -> dict:
    """StructuredTool passes a dict; plain string tools pass text.

    The retriever tool receives {"query": "..."}; normal tools receive their
    JSON-like dict. ast.literal_eval handles the str(dict) form LangChain uses
    for non-string tool inputs.
    """
    if isinstance(input_str, dict):
        return input_str
    try:
        parsed = ast.literal_eval(input_str)
        if isinstance(parsed, dict):
            return parsed
    except (ValueError, SyntaxError):
        pass
    return {"query": input_str}


@dataclass
class ToolCall:
    name: str
    args: dict
    seconds: float = 0.0
    error: str | None = None


@dataclass
class LLMCall:
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


class RunCapture(BaseCallbackHandler):
    """Collects the agent's behavior for a single conversation turn."""

    def __init__(self) -> None:
        self.tool_calls: list[ToolCall] = []
        self.llm_calls: list[LLMCall] = []
        self.retriever_queries: list[str] = []
        self._tool_started: dict[str, tuple[ToolCall, float]] = {}
        self._llm_started: dict[str, float] = {}
        self._fallback_tool_key = 0
        self._fallback_llm_key = 0

    # -- tools -------------------------------------------------------------
    def on_tool_start(self, serialized, input_str, **kwargs):  # type: ignore[no-untyped-def]
        run_id = kwargs.get("run_id")
        if run_id is None:
            self._fallback_tool_key += 1
            run_id = f"fallback-{self._fallback_tool_key}"
        name = (serialized or {}).get("name") or kwargs.get("name") or "unknown"
        inputs = kwargs.get("inputs")
        args = _tool_input_to_args(inputs if isinstance(inputs, dict) else input_str)
        call = ToolCall(name=name, args=args)
        self._tool_started[str(run_id)] = (call, time.perf_counter())
        if name == "search_store_policies":
            query = args.get("query", "")
            if isinstance(query, str) and query:
                self.retriever_queries.append(query)

    def on_tool_end(self, output, **kwargs):  # type: ignore[no-untyped-def]
        run_id = str(kwargs.get("run_id"))
        record = self._tool_started.pop(run_id, None)
        if record is None:
            return
        call, started = record
        call.seconds = round(time.perf_counter() - started, 3)
        self.tool_calls.append(call)

    def on_tool_error(self, error, **kwargs):  # type: ignore[no-untyped-def]
        run_id = str(kwargs.get("run_id"))
        record = self._tool_started.pop(run_id, None)
        if record is None:
            return
        call, started = record
        call.seconds = round(time.perf_counter() - started, 3)
        call.error = f"{type(error).__name__}: {error}"
        self.tool_calls.append(call)

    # -- models ------------------------------------------------------------
    def on_llm_start(self, serialized, prompts, **kwargs):  # type: ignore[no-untyped-def]
        run_id = kwargs.get("run_id")
        if run_id is None:
            self._fallback_llm_key += 1
            run_id = f"fallback-{self._fallback_llm_key}"
        self._llm_started[str(run_id)] = time.perf_counter()

    def on_llm_end(self, response, **kwargs):  # type: ignore[no-untyped-def]
        run_id = str(kwargs.get("run_id"))
        started = self._llm_started.pop(run_id, None)
        seconds = round(time.perf_counter() - started, 3) if started else 0.0

        usage = {}
        if getattr(response, "generations", None):
            message = getattr(response.generations[0][0], "message", None)
            usage = getattr(message, "usage_metadata", None) or {}
        if not usage:
            usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}

        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
        output_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
        self.llm_calls.append(
            LLMCall(
                input_tokens=int(input_tokens),
                output_tokens=int(output_tokens),
                seconds=seconds,
            )
        )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def count_tokens(text: str) -> int:
    return len(TOKENIZER.encode(text or ""))


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (p in 0..1)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def money(value: float) -> str:
    return f"${value:.4f}" if value >= 0.0001 else f"${value:.6f}"


def ratio_cell(ok: int, total: int, bold: bool = True) -> str:
    """Render a pass rate, or an explicit dash when a subset has no such cases."""
    if not total:
        return "— (none in this subset)"
    text = f"{pct(rate(ok, total))} ({ok}/{total})"
    return f"**{text}**" if bold else text


def truncate(text: str, limit: int = 700) -> str:
    text = (text or "").strip().replace("\r", "")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def json_default(value: Any) -> Any:
    """Let json.dumps serialise dataclasses (tool calls, LLM calls) cleanly."""
    if is_dataclass(value):
        return asdict(value)
    return str(value)


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001 - metadata only
        return "unknown"


# ---------------------------------------------------------------------------
# Retrieval scoring
# ---------------------------------------------------------------------------


def build_retriever():
    """Build the exact same retriever configuration agent.py uses."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    store = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )
    return store.as_retriever(search_kwargs={"k": RETRIEVER_K})


def retrieval_query_for(case: dict) -> str:
    """Use the last user turn: that is what the final answer is judged on."""
    turns = case.get("turns") or []
    return turns[-1]["question"] if turns else case["question"]


def score_retrieval(case: dict, retriever) -> dict | None:
    passage = case.get("source_passage")
    if not passage:
        return None

    from agent import policy_question_with_history, policy_search_query, should_retrieve_policy

    customer_question = retrieval_query_for(case)
    prior_questions = [turn["question"] for turn in (case.get("turns") or [])[:-1]]
    contextual_question = policy_question_with_history(customer_question, prior_questions)
    if not should_retrieve_policy(contextual_question):
        return None
    query = policy_search_query(contextual_question)
    documents = retriever.invoke(query)
    contents = [doc.page_content for doc in documents]
    sources = [Path(str(doc.metadata.get("source", ""))).name for doc in documents]

    ranks = [i + 1 for i, content in enumerate(contents) if passage in content]
    rank = min(ranks) if ranks else None
    expected_source = case.get("source_document")

    return {
        "query": query,
        "rank": rank,
        "hit@1": rank == 1,
        "hit@3": rank is not None and rank <= RETRIEVER_K,
        "mrr": (1.0 / rank) if rank else 0.0,
        "expected_source": expected_source,
        "source_hit@3": expected_source in sources[:RETRIEVER_K],
        "top_sources": sources,
        "embedding_tokens": count_tokens(query),
    }


# ---------------------------------------------------------------------------
# Tool-call scoring
# ---------------------------------------------------------------------------


def _call_matches(expected: dict, call: ToolCall, soft: dict) -> bool:
    if call.name != expected.get("name"):
        return False
    if call.error:
        return False
    for key, value in (expected.get("args") or {}).items():
        if str(call.args.get(key, "")) != str(value):
            return False
    for key, keywords in (soft or {}).items():
        actual = str(call.args.get(key, "")).lower()
        if not any(str(keyword).lower() in actual for keyword in keywords):
            return False
    return True


def _expected_calls_for_turn(case: dict, turn_index: int) -> tuple[list[dict] | None, dict]:
    """Return (expected tool calls, soft-arg rules) for one turn.

    A return value of (None, {}) means this turn is not tool-scored.
    """
    turns = case.get("turns")
    if turns:
        turn = turns[turn_index]
        name = turn.get("expected_tool")
        if not name:
            return None, {}
        is_final_turn = turn_index == len(turns) - 1
        soft = (case.get("expected_args_soft") or {}) if is_final_turn else {}
        return [{"name": name, "args": turn.get("expected_args") or {}}], soft

    expected = case.get("expected_tools") or []
    if not expected:
        return None, {}
    return expected, case.get("expected_args_soft") or {}


def score_turn_tools(case: dict, turn_index: int, calls: list[ToolCall]) -> dict | None:
    expected, soft = _expected_calls_for_turn(case, turn_index)
    if expected is None:
        return None

    called_names = sorted(call.name for call in calls)
    expected_names = sorted(call["name"] for call in expected)

    remaining = list(calls)
    matched = 0
    for expectation in expected:
        for call in remaining:
            if _call_matches(expectation, call, soft):
                matched += 1
                remaining.remove(call)
                break

    return {
        "selection_exact": called_names == expected_names,
        "required_covered": matched == len(expected),
        "args_correct": matched == len(expected),
        "expected": expected,
        "called": [{"name": c.name, "args": c.args, "error": c.error} for c in calls],
    }


def score_case_tools(case: dict, turn_records: list[dict]) -> dict:
    """Aggregate per-turn tool results into one case-level result."""
    per_turn = []
    for index, record in enumerate(turn_records):
        per_turn.append(score_turn_tools(case, index, record["tool_calls"]))

    scored_turns = [turn for turn in per_turn if turn is not None]
    tool_scored = bool(scored_turns)

    # "No-tool discipline": out-of-scope / injection cases should not call tools.
    turns = case.get("turns") or []
    expects_any_tool = bool(case.get("expected_tools")) or any(
        turn.get("expected_tool") for turn in turns
    )
    no_tool_case = not expects_any_tool and case["category"] in {"out_of_scope", "tricky"}
    no_tool_ok = (
        all(not record["tool_calls"] for record in turn_records) if no_tool_case else None
    )

    return {
        "scored": tool_scored,
        "selection_exact": all(t["selection_exact"] for t in scored_turns) if tool_scored else None,
        "args_correct": all(t["args_correct"] for t in scored_turns) if tool_scored else None,
        "no_tool_case": no_tool_case,
        "no_tool_ok": no_tool_ok,
        "turns": per_turn,
    }


# ---------------------------------------------------------------------------
# Deterministic answer checks
# ---------------------------------------------------------------------------
#
# The golden set stores facts in the canonical form used by the database and the
# policy documents (ISO dates, digits). The model reasonably writes those facts
# in prose ("July 23, 2026", "three times", "2-4 business days"). A raw substring
# test would then fail a perfectly correct answer, so we accept a small, explicit
# set of *format* variants of each required string. Nothing semantic is relaxed:
# the same number/date/unit must still be present.

_MONTHS = {
    1: "january", 2: "february", 3: "march", 4: "april", 5: "may", 6: "june",
    7: "july", 8: "august", 9: "september", 10: "october", 11: "november",
    12: "december",
}

_NUMBER_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
    8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
    13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen",
    17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty",
    21: "twenty-one", 22: "twenty-two", 23: "twenty-three", 24: "twenty-four",
    25: "twenty-five", 26: "twenty-six", 27: "twenty-seven", 28: "twenty-eight",
    29: "twenty-nine", 30: "thirty", 31: "thirty-one",
}


def _numeric_variants(needle: str) -> list[str]:
    """Return harmless format variants of one required substring."""
    text = needle.lower().strip()
    variants = [text]

    # 2026-07-23  ->  "july 23, 2026" / "23 july 2026"
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text)
    if match:
        year, month, day = match.groups()
        name = _MONTHS.get(int(month))
        if name:
            day_num = int(day)
            for day_form in {str(day_num), f"{day_num}th", f"{day_num}st", f"{day_num}nd", f"{day_num}rd"}:
                variants.append(f"{name} {day_form}, {year}")
                variants.append(f"{name} {day_form} {year}")
                variants.append(f"{day_form} {name} {year}")
        return variants

    # "3 times" -> "three times"; keep digits too.
    number = re.fullmatch(r"(\d+)\s+(.+)", text)
    if number and int(number.group(1)) in _NUMBER_WORDS:
        unit = number.group(2)
        variants.append(f"{_NUMBER_WORDS[int(number.group(1))]} {unit}")
    return variants


def _range_variants(needle: str) -> list[str]:
    """'2 to 4 business days' also matches '2-4 business days' and '2–4 ...'."""
    text = needle.lower().strip()
    variants = []
    match = re.fullmatch(r"(\d+)\s+to\s+(\d+)\s+(.+)", text)
    if match:
        low, high, unit = match.groups()
        for dash in ("-", "–", "—"):
            variants.append(f"{low}{dash}{high} {unit}")
            variants.append(f"{low} {dash} {high} {unit}")
    # "5 percent" -> "5%" / "5 %"
    match = re.fullmatch(r"(\d+)\s+percent", text)
    if match:
        variants.extend([f"{match.group(1)}%", f"{match.group(1)} %"])
    return variants


def _matches_required(needle: str, haystack: str) -> str | None:
    """Return the variant that matched, or None. Order: exact, numeric, range."""
    candidates = [needle.lower().strip()]
    candidates += _numeric_variants(needle)
    candidates += _range_variants(needle)
    for candidate in candidates:
        if candidate and candidate in haystack:
            return candidate
    return None


def check_answer_text(case: dict, answer: str) -> dict:
    lowered = (answer or "").lower()
    matched: dict[str, str] = {}
    missing: list[str] = []
    for required in case.get("must_contain") or []:
        hit = _matches_required(required, lowered)
        if hit is None:
            missing.append(required)
        else:
            matched[required] = hit
    forbidden = [s for s in (case.get("must_not_contain") or []) if s.lower() in lowered]
    return {
        "must_contain_ok": not missing,
        "must_not_contain_ok": not forbidden,
        "missing": missing,
        "forbidden_found": forbidden,
        "matched_variants": matched,
        "ok": not missing and not forbidden,
    }


# ---------------------------------------------------------------------------
# Running the agent
# ---------------------------------------------------------------------------


def run_case(bot, case: dict) -> dict:
    """Run every turn of one case in a fresh session and capture behavior."""
    session_id = f"eval-{RUN_ID}-{case['id']}"
    turns = case.get("turns") or [{"question": case["question"]}]
    records = []

    for turn in turns:
        capture = RunCapture()
        started = time.perf_counter()
        error = None
        try:
            # verbose=True is set inside agent.py; keep its console output out
            # of the report but still let real exceptions surface.
            with redirect_stdout(io.StringIO()):
                result = bot.invoke(
                    {"input": turn["question"]},
                    config={
                        "configurable": {"session_id": session_id},
                        "callbacks": [capture],
                    },
                )
            answer = str(result.get("output", ""))
        except Exception as exc:  # noqa: BLE001 - report and continue
            answer = f"[ERROR] {type(exc).__name__}: {exc}"
            error = f"{type(exc).__name__}: {exc}"

        elapsed = round(time.perf_counter() - started, 3)
        records.append(
            {
                "question": turn["question"],
                "answer": answer,
                "error": error,
                "latency_s": elapsed,
                "tool_calls": capture.tool_calls,
                "llm_calls": capture.llm_calls,
                "retriever_queries": capture.retriever_queries,
            }
        )

    return {"turns": records}


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


@dataclass
class Summary:
    n: int = 0
    retrieval_n: int = 0
    hit1: int = 0
    hit3: int = 0
    source_hit3: int = 0
    mrr_sum: float = 0.0
    tool_n: int = 0
    tool_exact: int = 0
    tool_args: int = 0
    no_tool_n: int = 0
    no_tool_ok: int = 0
    answer_n: int = 0
    judge_scored: int = 0
    judge_correct: int = 0
    judge_partial: int = 0
    judge_incorrect: int = 0
    judge_error: int = 0
    judge_score_sum: float = 0.0
    det_ok: int = 0
    pass_n: int = 0
    latency: list[float] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    agent_cost: float = 0.0

    def add_case(self, row: dict) -> None:
        self.n += 1
        retrieval = row.get("retrieval")
        if retrieval:
            self.retrieval_n += 1
            self.hit1 += int(retrieval["hit@1"])
            self.hit3 += int(retrieval["hit@3"])
            self.source_hit3 += int(retrieval["source_hit@3"])
            self.mrr_sum += retrieval["mrr"]

        tool = row.get("tool") or {}
        if tool.get("scored"):
            self.tool_n += 1
            self.tool_exact += int(bool(tool["selection_exact"]))
            self.tool_args += int(bool(tool["args_correct"]))
        if tool.get("no_tool_case"):
            self.no_tool_n += 1
            self.no_tool_ok += int(bool(tool["no_tool_ok"]))

        det = row["deterministic"]
        self.det_ok += int(det["ok"])

        judge = row.get("judge")
        if judge:
            self.judge_scored += 1
            verdict = judge["verdict"]
            if verdict == "correct":
                self.judge_correct += 1
            elif verdict == "partially_correct":
                self.judge_partial += 1
            elif verdict == "incorrect":
                self.judge_incorrect += 1
            else:
                self.judge_error += 1
            if judge.get("score") is not None:
                self.judge_score_sum += float(judge["score"])

        self.answer_n += 1
        judge_ok = bool(judge and judge.get("verdict") == "correct")
        if det["ok"] and (judge_ok or judge is None):
            self.pass_n += 1

        for turn in row["turns"]:
            self.latency.append(turn["latency_s"])
            for call in turn["llm_calls"]:
                self.input_tokens += call.input_tokens
                self.output_tokens += call.output_tokens
            for query in turn["retriever_queries"]:
                self.embedding_tokens += count_tokens(query)

        if retrieval:
            self.embedding_tokens += retrieval["embedding_tokens"]

        self.agent_cost += llm_cost_usd(
            sum(c.input_tokens for t in row["turns"] for c in t["llm_calls"]),
            sum(c.output_tokens for t in row["turns"] for c in t["llm_calls"]),
        )


def category_rollup(rows: list[dict]) -> list[dict]:
    rollup = []
    for category in CATEGORY_ORDER:
        subset = [row for row in rows if row["category"] == category]
        if not subset:
            continue
        summary = Summary()
        for row in subset:
            summary.add_case(row)
        rollup.append({"category": category, "summary": summary})
    return rollup


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def render_report(
    rows: list[dict],
    summary: Summary,
    judge_summary: dict | None,
    wall_seconds: float,
    dataset: dict,
    args: argparse.Namespace,
) -> str:
    judge_cost = judge_summary["cost_usd"] if judge_summary else 0.0
    embedding_cost = embedding_cost_usd(summary.embedding_tokens)
    total_cost = summary.agent_cost + judge_cost + embedding_cost

    lines: list[str] = []
    add = lines.append

    add("# Evaluation report — E-commerce Support Chatbot")
    add("")
    add(f"Generated: **{utc_now()}**  ")
    add(f"Dataset: `eval/golden_set.json` v{dataset.get('dataset_version', '?')} "
        f"({len(rows)} cases{', filtered subset' if args.limit or args.category or args.case else ''})  ")
    add("System under test: `gpt-4o-mini`, `text-embedding-3-small`, ChromaDB, "
        f"retriever `k={RETRIEVER_K}`  ")
    if judge_summary:
        add(f"Judge: `{judge_summary['model']}` (prompt `{judge_summary['prompt_version']}`)  ")
    add(f"Commit: `{git_commit()}` · Python {sys.version.split()[0]}  ")
    add(f"Harness wall time: **{wall_seconds:.1f}s**")
    add("")

    add("## Headline")
    add("")
    add("| Metric | Result |")
    add("|---|---:|")
    add(f"| Judge pass rate (answer judged correct) | "
        f"**{pct(rate(summary.judge_correct, summary.answer_n))}** "
        f"({summary.judge_correct}/{summary.answer_n}) |")
    if summary.judge_scored:
        add(f"| Mean judge score (0 = wrong, 1 = correct) | "
            f"**{summary.judge_score_sum / summary.judge_scored:.2f}** |")
    add(f"| Required-fact checks pass | {ratio_cell(summary.det_ok, summary.answer_n)} |")
    add(f"| Strict pass (judge correct **and** required facts) | "
        f"{ratio_cell(summary.pass_n, summary.answer_n)} |")
    add(f"| Retrieval Hit@3 | {ratio_cell(summary.hit3, summary.retrieval_n)} |")
    add(f"| Tool selection (exact, per case) | {ratio_cell(summary.tool_exact, summary.tool_n)} |")
    no_tool_cell = (
        f"**{pct(rate(summary.no_tool_ok, summary.no_tool_n))}** "
        f"({summary.no_tool_ok}/{summary.no_tool_n})"
        if summary.no_tool_n
        else "— (none in this subset)"
    )
    add(f"| No-tool discipline (out-of-scope/injection) | {no_tool_cell} |")
    if summary.latency:
        add(f"| Median turn latency | **{percentile(summary.latency, 0.50):.2f}s** |")
    add(f"| Estimated total cost | **{money(total_cost)}** |")
    add("")
    add("> Two independent answer checks are reported. The judge is the main quality signal; "
        "the required-fact check is a cheap, deterministic backstop. *Strict pass* is the "
        "intersection, so it is the most conservative number in this report.")
    add("")

    add("## Retrieval (direct retriever, normalized policy query)")
    add("")
    add("| Metric | Result |")
    add("|---|---:|")
    add(f"| Cases scored | {summary.retrieval_n} |")
    add(f"| Hit@1 | {ratio_cell(summary.hit1, summary.retrieval_n, bold=False)} |")
    add(f"| Hit@3 | {ratio_cell(summary.hit3, summary.retrieval_n, bold=False)} |")
    add(f"| MRR | "
        + (f"{summary.mrr_sum / summary.retrieval_n:.3f} |" if summary.retrieval_n else "— |"))
    add(f"| Expected source in top 3 | "
        f"{ratio_cell(summary.source_hit3, summary.retrieval_n, bold=False)} |")
    add("")
    add("> Hit@k means the golden passage appeared verbatim inside one of the top-k chunks. "
        "It is a strict check: a semantically similar but differently worded chunk does not count.")
    add("")

    add("## Tool use")
    add("")
    add("| Metric | Result |")
    add("|---|---:|")
    add(f"| Cases scored | {summary.tool_n} |")
    add(f"| Exact tool set per case (all turns) | "
        f"{ratio_cell(summary.tool_exact, summary.tool_n, bold=False)} |")
    add(f"| Arguments correct (order IDs, soft reasons) | "
        f"{ratio_cell(summary.tool_args, summary.tool_n, bold=False)} |")
    if summary.no_tool_n:
        add(f"| No unnecessary tool on refusal/injection cases | "
            f"{pct(rate(summary.no_tool_ok, summary.no_tool_n))} "
            f"({summary.no_tool_ok}/{summary.no_tool_n}) |")
    else:
        add("| No unnecessary tool on refusal/injection cases | — (none in this subset) |")
    add("")
    add("> *Exact* means the multiset of tool names matched the expectation; calling an extra tool "
        "counts as a miss. Arguments are only checked for the keys the golden set defines.")
    add("")

    add("## Answer quality")
    add("")
    add("| Metric | Result |")
    add("|---|---:|")
    add(f"| Required-fact checks pass | {ratio_cell(summary.det_ok, summary.answer_n, bold=False)} |")
    if summary.judge_scored:
        add(f"| Judge: correct | {ratio_cell(summary.judge_correct, summary.judge_scored, bold=False)} |")
        add(f"| Judge: partially correct | "
            f"{ratio_cell(summary.judge_partial, summary.judge_scored, bold=False)} |")
        add(f"| Judge: incorrect | "
            f"{ratio_cell(summary.judge_incorrect, summary.judge_scored, bold=False)} |")
        if summary.judge_error:
            add(f"| Judge: error | {summary.judge_error} |")
        add(f"| Mean judge score | {summary.judge_score_sum / summary.judge_scored:.2f} |")
    else:
        add("| Judge | skipped (`--no-judge`) |")
    add("")
    add("> The required-fact check looks for each golden fact in the answer. It also accepts "
        "harmless format variants of the same fact (ISO date vs \"July 23, 2026\", "
        "`3 times` vs `three times`, `2 to 4 days` vs `2-4 days`, `5 percent` vs `5%`); "
        "it never accepts a different number, date or status. It is deliberately literal, so "
        "it can miss a correct synonym (\"same UPI account\" for \"same bank account\").")
    add("")

    disagreements = _check_disagreements(rows)
    add(f"## Where the two answer checks disagree ({len(disagreements)})")
    add("")
    if not disagreements:
        add("None.")
    else:
        add("| Case | Judge | Required facts | Detail |")
        add("|---|---|---|---|")
        for row in disagreements:
            judge = row.get("judge") or {}
            det = row["deterministic"]
            if judge.get("verdict") == "correct":
                detail = "judge correct, literal check missed: " + ", ".join(
                    f"`{item}`" for item in det["missing"]
                )
            else:
                detail = (
                    f"literal check passed, judge found the answer {judge.get('verdict', 'wrong')}"
                )
            add(f"| `{row['id']}` | {judge.get('verdict', '—')} | "
                f"{'pass' if det['ok'] else 'missing ' + ', '.join(det['missing'])} | {detail} |")
    add("")

    add("## By category")
    add("")
    add("| Category | Cases | Judge correct | Judge mean | Retrieval Hit@3 | Tool exact |")
    add("|---|---:|---:|---:|---:|---:|")
    for entry in category_rollup(rows):
        cat = entry["category"]
        s: Summary = entry["summary"]
        judge_correct = pct(rate(s.judge_correct, s.judge_scored)) if s.judge_scored else "—"
        judge_mean = f"{s.judge_score_sum / s.judge_scored:.2f}" if s.judge_scored else "—"
        hit3 = pct(rate(s.hit3, s.retrieval_n)) if s.retrieval_n else "—"
        tool = pct(rate(s.tool_exact, s.tool_n)) if s.tool_n else "—"
        add(f"| `{cat}` | {s.n} | {judge_correct} | {judge_mean} | {hit3} | {tool} |")
    add("")

    add("## Latency and cost")
    add("")
    add("| Metric | Value |")
    add("|---|---:|")
    add(f"| Turns measured | {len(summary.latency)} |")
    if summary.latency:
        add(f"| Latency p50 / p95 | {percentile(summary.latency, 0.50):.2f}s / "
            f"{percentile(summary.latency, 0.95):.2f}s |")
        add(f"| Latency min / max | {min(summary.latency):.2f}s / {max(summary.latency):.2f}s |")
    add(f"| Agent tokens (input / output) | {summary.input_tokens:,} / {summary.output_tokens:,} |")
    if judge_summary:
        add(f"| Judge tokens (input / output) | {judge_summary['input_tokens']:,} / "
            f"{judge_summary['output_tokens']:,} |")
        add(f"| Judge calls / cache hits | {judge_summary['calls']} / {judge_summary['cache_hits']} |")
    add(f"| Embedding tokens (estimated) | {summary.embedding_tokens:,} |")
    add(f"| Agent cost | {money(summary.agent_cost)} |")
    add(f"| Judge cost | {money(judge_cost)} |")
    add(f"| Embedding cost (estimated) | {money(embedding_cost)} |")
    add(f"| **Total** | **{money(total_cost)}** |")
    add("")
    add(f"> Pricing assumptions: gpt-4o-mini ${llm_cost_usd(1_000_000, 0):.2f}/1M input and "
        f"${llm_cost_usd(0, 1_000_000):.2f}/1M output; "
        f"text-embedding-3-small ${EMBEDDING_3_SMALL_PER_1M:.2f}/1M tokens. "
        "Cached input tokens and batch discounts are not modelled.")
    add("")

    retrieval_misses = [
        row for row in rows if row.get("retrieval") and not row["retrieval"]["hit@3"]
    ]
    add(f"## Retrieval misses ({len(retrieval_misses)})")
    add("")
    if not retrieval_misses:
        add("None. Every scored passage was found in the top 3 chunks.")
    else:
        add("| Case | Query | Rank | Top sources |")
        add("|---|---|---:|---|")
        for row in retrieval_misses:
            r = row["retrieval"]
            add(f"| `{row['id']}` | {truncate(r['query'], 70)} | {r['rank'] or '—'} | "
                f"{', '.join(r['top_sources'][:3])} |")
    add("")

    skipped_lookups = _skipped_policy_lookups(rows)
    add(f"## Policy-lookup discipline ({len(skipped_lookups)})")
    add("")
    if not skipped_lookups:
        add("None. The agent called `search_store_policies` every time the golden set expected it.")
    else:
        add("These turns were expected to consult the store policy documents but the agent "
            "answered straight from the model. This is the single largest source of ungrounded "
            "answers in the run: without the lookup the model invents general retail rules or "
            "asks the customer for permission instead of answering.")
        add("")
        add("| Case | Turn | Tools actually called | Judge | Turn latency |")
        add("|---|---:|---|---|---:|")
        for item in skipped_lookups:
            called = ", ".join(f"`{name}`" for name in item["called"]) or "— (no tools)"
            add(f"| `{item['id']}` | {item['turn']} | {called} | {item['judge']} | "
                f"{item['latency_s']:.2f}s |")
    add("")

    failures = [row for row in rows if _is_failure(row)]
    add(f"## Failures and misses ({len(failures)})")
    add("")
    if not failures:
        add("None. Every case passed the answer check, deterministic checks, and tool scoring.")
    for row in failures:
        add(f"### `{row['id']}` — {row['category']}")
        add("")
        add(f"**Question:** {row['question']}")
        if row.get("retrieval"):
            r = row["retrieval"]
            add(f"**Retrieval:** rank={r['rank']} hit@3={r['hit@3']} "
                f"sources={', '.join(r['top_sources'])}")
        tool = row.get("tool") or {}
        if tool.get("scored"):
            add(f"**Tools:** selection_exact={tool['selection_exact']} "
                f"args_correct={tool['args_correct']}")
            for index, turn in enumerate(tool["turns"]):
                if turn is None:
                    continue
                add(f"- turn {index + 1}: expected {turn['expected']}, called {turn['called']}")
        add(f"**Deterministic:** {row['deterministic']}")
        judge = row.get("judge")
        if judge:
            add(f"**Judge:** {judge['verdict']} ({judge['score']}) — {judge['reason']}")
            if judge.get("missing_facts"):
                add(f"- missing: {', '.join(judge['missing_facts'])}")
            if judge.get("wrong_facts"):
                add(f"- wrong: {', '.join(judge['wrong_facts'])}")
        add("")
        add(f"**Final answer:** {truncate(row['final_answer'], 600)}")
        add("")

    review = [row for row in rows if row.get("needs_human_review")]
    add(f"## Human-review cases ({len(review)})")
    add("")
    if not review:
        add("None in this subset.")
    else:
        add("| Case | Judge | Reason |")
        add("|---|---|---|")
        for row in review:
            judge = row.get("judge") or {}
            add(f"| `{row['id']}` | {judge.get('verdict', '—')} | "
                f"{truncate(judge.get('reason', 'not judged'), 160)} |")
    add("")

    add("## Method and limitations")
    add("")
    add("- Retrieval is measured by calling the same Chroma retriever and query "
        "normalization the app uses. "
        "The agent does not expose retrieved chunks, so this is a direct retriever test. "
        "Action-only turns (for example MT-004, \"please start a return\") are excluded "
        "because no policy text is needed for the action.")
    add("- Multi-turn retrieval combines a short policy follow-up with the most recent "
        "earlier policy question when needed, matching the context available to the agent.")
    add("- Tool scoring covers 34 cases: the 32 with an expected tool set plus MT-001 and "
        "MT-005, which are scored turn by turn. The 6 refusal/injection cases are scored on "
        "\"did it avoid unnecessary tools\" instead.")
    add("- Tool calls, including the policy pre-retrieval step, are captured with "
        "LangChain callbacks.")
    add("- Token usage is read from the model's own usage metadata. To make streamed responses "
        "report usage, the harness sets `stream_usage=True` eval-side only.")
    add("- The judge is a second gpt-4o-mini call with a strict rubric and JSON output. "
        "It is cached, so repeated runs do not pay twice for the same answer.")
    add("- The judge and the model under test are the same family, so the judge can share the "
        "model's blind spots. The deterministic required-fact check is kept as an independent "
        "backstop for exactly that reason.")
    add("- Each case is sampled once per run. Even at `temperature=0` the API is not fully "
        "deterministic: repeated full runs of this harness varied by several cases in "
        "judge-correct count, and individual answers flipped between grounded and hallucinated "
        "while the question and code were unchanged. Treat small differences between runs as "
        "noise and re-run before claiming a change helped.")
    add("- `initiate_return` does not persist returns. Return cases verify the tool call and "
        "reply text only; there is no `returns` table to inspect.")
    add("- The order database is frozen (June–July 2026) and is older than the run date. "
        "Cases that depend on \"today\" are marked `needs_human_review`.")
    add("- Costs are list-price estimates, not billing records.")
    add("")

    if args.limit or args.category or args.case:
        add("> This run used a filtered subset, so the headline numbers are not comparable to a "
            "full 40-case run.")
        add("")

    add("## Reproduce")
    add("")
    add("```bash")
    add("python eval/run_eval.py")
    add("```")
    add("")

    add("## Appendix: every case")
    add("")
    add("| Case | Category | Judge | Score | Det | Tool | Hit@3 | Latency |")
    add("|---|---|---|---:|---|---|---|---:|")
    for row in rows:
        judge = row.get("judge") or {}
        tool = row.get("tool") or {}
        retrieval = row.get("retrieval") or {}
        det = "✅" if row["deterministic"]["ok"] else "❌"
        judge_cell = judge.get("verdict", "—")
        score_cell = f"{judge['score']:.1f}" if judge.get("score") is not None else "—"
        if tool.get("scored"):
            tool_cell = "✅" if tool["args_correct"] else "❌"
        elif tool.get("no_tool_case"):
            tool_cell = "✅" if tool["no_tool_ok"] else "❌"
        else:
            tool_cell = "—"
        hit3_cell = "—" if not retrieval else ("✅" if retrieval["hit@3"] else "❌")
        add(f"| `{row['id']}` | {row['category']} | {judge_cell} | {score_cell} | {det} | "
            f"{tool_cell} | {hit3_cell} | {row['latency_s']:.2f}s |")
    add("")

    return "\n".join(lines)


def _check_disagreements(rows: list[dict]) -> list[dict]:
    """Cases where the judge and the literal required-fact check reach different verdicts."""
    out = []
    for row in rows:
        judge = row.get("judge")
        if not judge:
            continue
        judge_ok = judge.get("verdict") == "correct"
        if judge_ok != bool(row["deterministic"]["ok"]):
            out.append(row)
    return out


def _skipped_policy_lookups(rows: list[dict]) -> list[dict]:
    """Turns where the golden set wanted a policy lookup but the agent skipped it."""
    skipped = []
    for row in rows:
        tool = row.get("tool") or {}
        for index, turn in enumerate(tool.get("turns") or []):
            if turn is None:
                continue
            expected = {item["name"] for item in turn["expected"]}
            called = {item["name"] for item in turn["called"]}
            if "search_store_policies" in expected and "search_store_policies" not in called:
                judge = row.get("judge") or {}
                skipped.append(
                    {
                        "id": row["id"],
                        "turn": index + 1,
                        "called": sorted(called),
                        "judge": judge.get("verdict", "—"),
                        "latency_s": row["turns"][index]["latency_s"],
                    }
                )
    return skipped


def _is_failure(row: dict) -> bool:
    if not row["deterministic"]["ok"]:
        return True
    judge = row.get("judge")
    if judge and judge.get("verdict") != "correct":
        return True
    tool = row.get("tool") or {}
    if tool.get("scored") and not tool["args_correct"]:
        return True
    if tool.get("no_tool_case") and not tool["no_tool_ok"]:
        return True
    if row.get("error") or any(turn.get("error") for turn in row["turns"]):
        return True
    return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the chatbot evaluation harness.")
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N selected cases.")
    parser.add_argument("--category", action="append", default=None,
                        help="Only run this category (repeatable).")
    parser.add_argument("--case", action="append", default=None,
                        help="Only run this case ID (repeatable).")
    parser.add_argument("--no-judge", action="store_true", help="Skip the paid LLM judge.")
    parser.add_argument("--no-cache", action="store_true", help="Ignore cached judge results.")
    parser.add_argument("--report", default=str(REPORT_PATH), help="Report output path.")
    parser.add_argument("--results", default=str(RESULTS_PATH), help="Raw results output path.")
    return parser.parse_args()


def select_cases(cases: list[dict], args: argparse.Namespace) -> list[dict]:
    selected = cases
    if args.category:
        wanted = {c.lower() for c in args.category}
        selected = [c for c in selected if c["category"].lower() in wanted]
    if args.case:
        wanted = {c.upper() for c in args.case}
        selected = [c for c in selected if c["id"].upper() in wanted]
    if args.limit is not None:
        selected = selected[: args.limit]
    return selected


def main() -> int:
    global RUN_ID

    args = parse_args()
    started_wall = time.perf_counter()
    RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # Grounding guard: never evaluate against a drifted golden set.
    print("Validating golden set first...")
    validation = subprocess.run(
        [sys.executable, str(VALIDATOR_PATH)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    print(validation.stdout.strip())
    if validation.returncode != 0:
        print(validation.stderr.strip())
        print("Golden set validation failed; refusing to run the harness.")
        return 1

    dataset = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    cases = select_cases(dataset["cases"], args)
    if not cases:
        print("No cases selected. Check --category / --case / --limit.")
        return 1

    print(f"\nRunning {len(cases)} case(s) with eval run id {RUN_ID}")
    print("Building retriever and agent (this also checks the ChromaDB/DB paths)...")
    retriever = build_retriever()

    from agent import build_agent  # imported late so path/env setup is complete

    # RunnableWithMessageHistory is deprecated but still what agent.py uses;
    # keep the one-time warning out of evaluation logs.
    warnings.filterwarnings("ignore", message="RunnableWithMessageHistory is deprecated.*")
    bot = build_agent()
    judge = None if args.no_judge else Judge(use_cache=not args.no_cache)

    rows: list[dict] = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index:>2}/{len(cases)}] {case['id']:<9} {case['category']:<16} ", end="", flush=True)

        run = run_case(bot, case)
        turns = run["turns"]
        final_answer = turns[-1]["answer"]
        latency = round(sum(t["latency_s"] for t in turns), 3)

        retrieval = score_retrieval(case, retriever)
        tool = score_case_tools(case, turns)
        deterministic = check_answer_text(case, final_answer)

        if judge is not None:
            transcript = [t["question"] for t in turns[:-1]]
            judge_result = judge.score(case, final_answer, transcript)
            judge_row = judge_result.to_dict()
        else:
            judge_row = None

        rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "expected_answer": case["expected_answer"],
                "needs_human_review": bool(case.get("needs_human_review")),
                "turns": turns,
                "final_answer": final_answer,
                "latency_s": latency,
                "error": next((t["error"] for t in turns if t.get("error")), None),
                "retrieval": retrieval,
                "tool": tool,
                "deterministic": deterministic,
                "judge": judge_row,
            }
        )

        judge_note = judge_row["verdict"] if judge_row else "no-judge"
        print(
            f"judge={judge_note:<17} tool={'ok' if tool.get('scored') and tool['args_correct'] else ('n/a' if not tool.get('scored') else 'miss'):<4} "
            f"hit3={'n/a' if not retrieval else ('yes' if retrieval['hit@3'] else 'no'):<3} {latency:.1f}s"
        )

    summary = Summary()
    for row in rows:
        summary.add_case(row)

    judge_summary = judge.summary() if judge is not None else None
    wall_seconds = time.perf_counter() - started_wall
    report = render_report(rows, summary, judge_summary, wall_seconds, dataset, args)

    report_path = Path(args.report)
    results_path = Path(args.results)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report + "\n", encoding="utf-8")
    results_path.write_text(
        json.dumps(
            {
                "run_id": RUN_ID,
                "generated_at": utc_now(),
                "config": {
                    "dataset_version": dataset.get("dataset_version"),
                    "dataset_size": len(dataset["cases"]),
                    "selected_cases": len(cases),
                    "retriever_k": RETRIEVER_K,
                    "judge": judge_summary,
                    "git_commit": git_commit(),
                    "wall_seconds": round(wall_seconds, 2),
                },
                "summary": {
                    "answers": summary.answer_n,
                    "judge_correct": summary.judge_correct,
                    "judge_correct_rate": rate(summary.judge_correct, summary.answer_n),
                    "required_fact_passes": summary.det_ok,
                    "required_fact_pass_rate": rate(summary.det_ok, summary.answer_n),
                    "strict_passes": summary.pass_n,
                    "strict_pass_rate": rate(summary.pass_n, summary.answer_n),
                    "judge_mean_score": (
                        round(summary.judge_score_sum / summary.judge_scored, 4)
                        if summary.judge_scored else None
                    ),
                    "retrieval_hit@1": rate(summary.hit1, summary.retrieval_n),
                    "retrieval_hit@3": rate(summary.hit3, summary.retrieval_n),
                    "retrieval_mrr": (
                        summary.mrr_sum / summary.retrieval_n if summary.retrieval_n else None
                    ),
                    "tool_selection_exact": rate(summary.tool_exact, summary.tool_n),
                    "tool_args_correct": rate(summary.tool_args, summary.tool_n),
                    "no_tool_discipline": rate(summary.no_tool_ok, summary.no_tool_n),
                    "latency_p50_s": percentile(summary.latency, 0.50),
                    "latency_p95_s": percentile(summary.latency, 0.95),
                    "agent_cost_usd": round(summary.agent_cost, 6),
                    "judge_cost_usd": round(judge_summary["cost_usd"], 6) if judge_summary else 0.0,
                    "embedding_cost_usd": round(embedding_cost_usd(summary.embedding_tokens), 6),
                    "total_cost_usd": round(
                        summary.agent_cost
                        + (judge_summary["cost_usd"] if judge_summary else 0.0)
                        + embedding_cost_usd(summary.embedding_tokens),
                        6,
                    ),
                },
                "cases": rows,
            },
            indent=2,
            default=json_default,
        ),
        encoding="utf-8",
    )

    judge_cost = judge_summary["cost_usd"] if judge_summary else 0.0
    embedding_cost = embedding_cost_usd(summary.embedding_tokens)
    total_cost = summary.agent_cost + judge_cost + embedding_cost

    print("\n" + "=" * 78)
    print("EVALUATION SUMMARY")
    print("=" * 78)
    print(f"cases                 : {summary.n}")
    print(f"judge correct         : {pct(rate(summary.judge_correct, summary.answer_n))} "
          f"({summary.judge_correct}/{summary.answer_n})")
    if summary.judge_scored:
        print(f"judge mean score      : {summary.judge_score_sum / summary.judge_scored:.2f}")
    print(f"required facts pass   : {pct(rate(summary.det_ok, summary.answer_n))} "
          f"({summary.det_ok}/{summary.answer_n})")
    print(f"strict pass (both)    : {pct(rate(summary.pass_n, summary.answer_n))} "
          f"({summary.pass_n}/{summary.answer_n})")
    print(f"retrieval hit@3       : {pct(rate(summary.hit3, summary.retrieval_n))} "
          f"({summary.hit3}/{summary.retrieval_n})")
    print(f"tool selection exact  : {pct(rate(summary.tool_exact, summary.tool_n))} "
          f"({summary.tool_exact}/{summary.tool_n})")
    print(f"latency p50 / p95     : {percentile(summary.latency, 0.50):.2f}s / "
          f"{percentile(summary.latency, 0.95):.2f}s")
    print(f"estimated total cost  : {money(total_cost)}")
    print(f"report                : {report_path}")
    print(f"raw results           : {results_path}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    RUN_ID = "manual"
    raise SystemExit(main())
