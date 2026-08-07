#!/usr/bin/env python
"""Iterative sales-advisor Flow.

One agent (the sales advisor), rebuilt fresh each turn and driven by a plain
async loop: ask a short clarifying question, narrow a capped shortlist of
candidate products via the catalog tool, and either keep asking or present a
recommendation. If the shopper rejects a recommendation, the round is
summarized, rejected ids are excluded going forward, and the shortlist
resets for a new round — bounded by a hard per-round turn limit.

Personalization surface — swap a store by replacing these three files (or
pointing the env vars below at different ones), no code changes required:
    store/products.(csv|json)     the catalog, any columns
    store/store_description.txt  who/what the store is
    store/sales_briefing.txt     how to run the conversation
"""

import os
import re
import sys
from datetime import datetime
from pathlib import Path

from crewai import Agent
from crewai.flow import Flow, listen, start
from pydantic import BaseModel, Field, PrivateAttr

from ecommerce_sales_flow.sales_advisor.agent import build_sales_advisor
from ecommerce_sales_flow.sales_advisor.briefing import load_briefing
from ecommerce_sales_flow.sales_advisor.catalog import Catalog, load_catalog
from ecommerce_sales_flow.sales_advisor.guardrails import validate_turn
from ecommerce_sales_flow.sales_advisor.schemas import SalesTurnOutput
from ecommerce_sales_flow.sales_advisor.tools import CatalogQueryTool

# Total attempts per turn at getting a structurally- and semantically-valid
# SalesTurnOutput = 1 + this many retries, matching the old
# guardrail_max_retries=2 budget from crewai's built-in (and, for this
# call pattern, broken — see guardrails.py) Agent guardrail.
_MAX_TURN_VALIDATION_RETRIES = 2

# Mistral's API rejects the extra "cache_breakpoint" key crewai's agent
# executor tags onto messages (only the native Anthropic adapter strips it),
# causing a litellm.BadRequestError "extra_forbidden" on every call. Only
# disable the marker for Mistral — other providers (Anthropic, OpenAI) use it
# to avoid re-billing the agent's static backstory/briefing/catalog-manifest
# prefix on every ReAct iteration, which is where most token usage goes.
if "mistral" in (os.environ.get("SALES_ADVISOR_LLM") or "").lower():
    import crewai.llms.cache as _crewai_cache
    _crewai_cache.mark_cache_breakpoint = lambda message: message

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# Captured once, before _enable_debug_log() ever reassigns sys.stdout, so
# _say()/_ask() can always reach the actual terminal even after crewai's
# verbose output has been redirected away from it.
_real_stdout = sys.stdout
_log_file_ref = None


class _TeeStream:
    """Mirrors writes to the real terminal and a plain-text log file.

    Used for stderr: real errors and tracebacks must always reach the
    terminal, not just the log, so unlike stdout they're never hidden.
    crewai's boxed output goes through `rich`, which writes ANSI color codes
    when it thinks it's attached to a terminal; `isatty()` is delegated to
    the real stream so the screen still gets colors while the log file gets
    those escape codes stripped for readability.
    """

    def __init__(self, terminal, log_file):
        self._terminal = terminal
        self._log_file = log_file

    def write(self, data: str) -> int:
        self._terminal.write(data)
        self._log_file.write(_ANSI_RE.sub("", data))
        # Flush on every write (not just at process exit) so the log file is
        # current on disk even if the process is killed abruptly rather than
        # unwinding through the kickoff()/run_with_trigger() try/finally.
        self._log_file.flush()
        return len(data)

    def flush(self) -> None:
        self._terminal.flush()
        self._log_file.flush()

    def isatty(self) -> bool:
        return self._terminal.isatty()


class _LogOnlyStream:
    """Writes only to the debug log file, never the terminal.

    Used for stdout: crewai's rich console prints its Flow/Agent/Tool boxes
    here on every step, which is exactly the noise that was burying actual
    conversation messages. Routing stdout to the log only (while _say()/
    _ask() write straight to the real terminal below) keeps the terminal to
    just the conversation, while the log file still has everything.
    """

    def __init__(self, log_file):
        self._log_file = log_file

    def write(self, data: str) -> int:
        self._log_file.write(_ANSI_RE.sub("", data))
        self._log_file.flush()
        return len(data)

    def flush(self) -> None:
        self._log_file.flush()

    def isatty(self) -> bool:
        return False


def _enable_debug_log() -> Path:
    global _log_file_ref
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    log_path = output_dir / f"debug_{datetime.now():%Y%m%d_%H%M%S}.log"
    log_file = log_path.open("w", encoding="utf-8")
    _log_file_ref = log_file
    sys.stdout = _LogOnlyStream(log_file)
    sys.stderr = _TeeStream(sys.stderr, log_file)
    return log_path


def _say(text: str = "") -> None:
    """Print conversation-facing text to the real terminal and the log.

    Use this (not bare print()) for anything the shopper should see —
    bare print() now goes through the log-only sys.stdout and would never
    reach the screen once _enable_debug_log() has run.
    """
    _real_stdout.write(text + "\n")
    _real_stdout.flush()
    if _log_file_ref is not None:
        _log_file_ref.write(text + "\n")
        _log_file_ref.flush()


def _ask(prompt: str) -> str:
    """input() whose prompt is shown on the real terminal (and logged).

    Bare input(prompt) writes the prompt via sys.stdout, which is log-only
    once logging is enabled, so the shopper would never see the prompt.
    """
    _real_stdout.write(prompt)
    _real_stdout.flush()
    if _log_file_ref is not None:
        _log_file_ref.write(prompt)
        _log_file_ref.flush()
    reply = input()
    if _log_file_ref is not None:
        _log_file_ref.write(reply + "\n")
        _log_file_ref.flush()
    return reply


PRODUCTS_PATH = os.environ.get("SALES_PRODUCTS_PATH", "store/products.csv")
STORE_DESCRIPTION_PATH = os.environ.get(
    "SALES_STORE_DESCRIPTION_PATH", "store/store_description.txt"
)
BRIEFING_PATH = os.environ.get("SALES_BRIEFING_PATH", "store/sales_briefing.txt")
SALES_ADVISOR_LLM = os.environ.get("SALES_ADVISOR_LLM")  # None -> crewai's default LLM
SALES_ADVISOR_MAX_RPM = (
    int(os.environ["SALES_ADVISOR_MAX_RPM"]) if os.environ.get("SALES_ADVISOR_MAX_RPM") else None
)


class SalesConversationState(BaseModel):
    store_name: str = ""
    store_description: str = ""
    briefing_text: str = ""
    column_manifest: str = ""

    initial_request: str = ""
    conversation_history: list[dict[str, str]] = Field(default_factory=list)

    round_count: int = 0
    turn_in_round: int = 0
    max_turns_per_round: int = 4
    candidate_cap: int = 8
    candidate_product_labels: list[str] = Field(default_factory=list)
    rejected_product_labels: list[str] = Field(default_factory=list)
    round_summaries: list[str] = Field(default_factory=list)

    is_complete: bool = False
    final_recommendation: str = ""


class SalesAdvisorFlow(Flow[SalesConversationState]):
    """Round/turn conversation loop. See module docstring for the shape."""

    _catalog: Catalog | None = PrivateAttr(default=None)
    _catalog_tool: CatalogQueryTool | None = PrivateAttr(default=None)

    @start()
    async def load_context(self, crewai_trigger_payload: dict | None = None):
        self._catalog = load_catalog(PRODUCTS_PATH)
        self._catalog_tool = CatalogQueryTool(catalog=self._catalog)

        store_description = Path(STORE_DESCRIPTION_PATH).read_text(encoding="utf-8").strip()
        briefing = load_briefing(BRIEFING_PATH)

        self.state.store_description = store_description
        self.state.store_name = _extract_store_name(store_description)
        self.state.briefing_text = briefing.guidance_text
        self.state.max_turns_per_round = briefing.max_turns_per_round
        self.state.candidate_cap = briefing.candidate_cap
        self.state.column_manifest = self._catalog.manifest_text()

        if crewai_trigger_payload and crewai_trigger_payload.get("request"):
            self.state.initial_request = crewai_trigger_payload["request"]
        else:
            self.state.initial_request = _ask("What are you shopping for today? ").strip()

        _say(
            f'\n{self.state.store_name}: Got it — let me see what we have for '
            f'"{self.state.initial_request}".\n'
        )

    @listen(load_context)
    async def run_conversation(self):
        while not self.state.is_complete:
            await self._run_round()

    @listen(run_conversation)
    def present_recommendation(self):
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)
        (output_dir / "recommendation.md").write_text(
            self.state.final_recommendation, encoding="utf-8"
        )
        _say("Saved final recommendation to output/recommendation.md")

    # -- internal helpers (plain loop, not flow steps) --

    def _build_advisor(self) -> Agent:
        return build_sales_advisor(
            store_name=self.state.store_name,
            store_description=self.state.store_description,
            briefing_text=self.state.briefing_text,
            column_manifest=self.state.column_manifest,
            catalog_tool=self._catalog_tool,
            candidate_cap=self.state.candidate_cap,
            llm=SALES_ADVISOR_LLM,
            max_rpm=SALES_ADVISOR_MAX_RPM,
        )

    async def _run_round(self) -> None:
        while True:
            prompt = self._render_turn_prompt()
            turn = await self._kickoff_validated_turn(prompt)

            previous_candidate_labels = self.state.candidate_product_labels
            self.state.conversation_history.append({"role": "advisor", "content": turn.message})
            self.state.candidate_product_labels = turn.updated_candidate_labels

            hit_hard_stop = self.state.turn_in_round + 1 >= self.state.max_turns_per_round
            if turn.is_final or hit_hard_stop:
                # A forced turn can still come back with an empty shortlist — e.g. the
                # model's own last-turn tool call used a bad filter and matched nothing.
                # Falling back to the shortlist from *before* this turn (rather than just
                # giving up) means a forced recommendation is never empty as long as the
                # round ever had a shortlist at all.
                recommended = (
                    turn.recommended_product_labels
                    or self.state.candidate_product_labels[:3]
                    or previous_candidate_labels[:3]
                )
                forced = hit_hard_stop and not turn.is_final
                await self._present_and_confirm(turn.message, recommended, forced=forced)
                return

            _say(f"\n{self.state.store_name}: {turn.message}")
            reply = _ask("You: ").strip()
            self.state.conversation_history.append({"role": "shopper", "content": reply})
            self.state.turn_in_round += 1

    async def _kickoff_validated_turn(self, prompt: str) -> SalesTurnOutput:
        """Kick off a turn and validate/retry it ourselves.

        Deliberately not using crewai's built-in Agent(guardrail=...): that
        mechanism's retry path calls the executor synchronously even when
        driven via kickoff_async() inside a running event loop (which this
        agent always is, since it only ever runs inside a Flow), and the
        executor detects the loop and returns an unawaited coroutine —
        crashing with "'coroutine' object has no attribute 'get'" the moment
        a retry actually happens. Looping over independent kickoff_async()
        calls here avoids that path entirely.
        """
        advisor = self._build_advisor()
        attempt_prompt = prompt
        last_error = "unknown validation error"
        result = None

        for attempt in range(_MAX_TURN_VALIDATION_RETRIES + 1):
            result = await advisor.kickoff_async(attempt_prompt, response_format=SalesTurnOutput)

            if not isinstance(result.pydantic, SalesTurnOutput):
                last_error = (
                    "Respond ONLY with JSON matching the required schema "
                    "(message, is_final, updated_candidate_labels, recommended_product_labels)."
                )
            else:
                ok, error = validate_turn(
                    result.pydantic,
                    catalog=self._catalog,
                    candidate_cap=self.state.candidate_cap,
                    previous_candidate_labels=self.state.candidate_product_labels,
                    rejected_product_labels=self.state.rejected_product_labels,
                )
                if ok:
                    return result.pydantic
                last_error = error

            _say(
                f"[warn] advisor output failed validation "
                f"(attempt {attempt + 1}/{_MAX_TURN_VALIDATION_RETRIES + 1}): {last_error}"
            )
            attempt_prompt = f"{prompt}\n\nYour previous answer was invalid: {last_error}\nFix this and answer again."

        # Retries exhausted. Degrade instead of crashing the conversation:
        # keep the existing shortlist and ask again next turn.
        _say(f"[warn] advisor validation exhausted its retries ({last_error})")
        fallback_message = (
            result.raw if result and not result.pydantic else None
        ) or "Sorry, could you tell me a bit more about what you're looking for?"
        return SalesTurnOutput(
            message=fallback_message,
            is_final=False,
            updated_candidate_labels=self.state.candidate_product_labels,
        )

    async def _present_and_confirm(
        self, message: str, recommended_labels: list[str], forced: bool
    ) -> None:
        products = self._catalog.by_ids(self._catalog.ids_for_labels(recommended_labels))
        lines = [message, "", "Recommended for you:"]
        for p in products:
            price = p.get("price")
            price_part = f" (${price})" if price not in (None, "") else ""
            name = p.get("name", p[self._catalog.id_column])
            lines.append(f"- {name}{price_part}: {p.get('description', '')}")
        if forced:
            lines.append("\n(This is a best-effort pick after reaching our question limit for this round.)")
        recommendation_text = "\n".join(lines)

        _say(f"\n{self.state.store_name}:\n{recommendation_text}\n")
        reply = _ask("Does this work for you? (yes / no, keep looking): ").strip().lower()

        if reply.startswith("y"):
            self.state.is_complete = True
            self.state.final_recommendation = recommendation_text
            return

        self.state.rejected_product_labels.extend(str(i) for i in recommended_labels)
        self.state.round_summaries.append(await self._summarize_round())
        self.state.candidate_product_labels = []
        self.state.conversation_history = []
        self.state.turn_in_round = 0
        self.state.round_count += 1

    async def _summarize_round(self) -> str:
        advisor = self._build_advisor()
        transcript = "\n".join(
            f"{turn['role']}: {turn['content']}" for turn in self.state.conversation_history
        )
        prompt = (
            "In 2-3 sentences, summarize what this shopper is looking for and why the "
            "recommendation you just gave didn't work for them, so a colleague picking up "
            f"this conversation has the context without re-reading it.\n\n{transcript}"
        )
        result = await advisor.kickoff_async(prompt)
        return result.raw.strip()

    def _render_turn_prompt(self) -> str:
        turn_number = self.state.turn_in_round + 1
        is_last_turn = turn_number >= self.state.max_turns_per_round

        lines = []
        if is_last_turn:
            lines.append(
                f"⚠️ THIS IS YOUR LAST ALLOWED TURN this round (turn {turn_number} of "
                f"{self.state.max_turns_per_round}). You MUST set is_final=true and "
                "recommend right now — asking another question is not an option, even if "
                "you'd normally want more information. Do not run a tool query with a filter "
                "narrow enough to risk zero results; if it does return nothing, still "
                "recommend your best pick(s) from the current shortlist below rather than "
                "leaving recommended_product_labels empty."
            )
        lines.append(f"Shopper's original request: {self.state.initial_request}")
        if self.state.round_summaries:
            lines.append("Summary of earlier rounds (do not repeat rejected picks):")
            lines.extend(f"- {s}" for s in self.state.round_summaries)
        if self.state.rejected_product_labels:
            lines.append(
                "Products already rejected by the shopper (never recommend these labels "
                "again): " + ", ".join(self.state.rejected_product_labels)
            )
        if self.state.candidate_product_labels:
            lines.append(
                "Current shortlist you must narrow further (pass as restrict_to_ids): "
                + ", ".join(self.state.candidate_product_labels)
            )
        else:
            lines.append(
                "No shortlist yet — your first tool call this round should omit restrict_to_ids."
            )
        if self.state.conversation_history:
            lines.append("Conversation so far this round:")
            for turn in self.state.conversation_history:
                speaker = "You" if turn["role"] == "advisor" else "Shopper"
                lines.append(f"{speaker}: {turn['content']}")
        if not is_last_turn:
            lines.append(
                f"This is turn {turn_number} of at most {self.state.max_turns_per_round} for "
                "this round. If you already have enough information, set is_final=true and "
                "give your recommendation now instead of asking another question."
            )
        return "\n".join(lines)


def _extract_store_name(store_description: str) -> str:
    stripped = store_description.strip()
    if not stripped:
        return "the store"
    first_line = stripped.splitlines()[0]
    return first_line.split(" — ")[0].split(" - ")[0].strip(" .")[:60] or "the store"


def kickoff():
    log_path = _enable_debug_log()
    try:
        SalesAdvisorFlow().kickoff()
    finally:
        _say(f"\nFull run log saved to {log_path}")


def plot():
    SalesAdvisorFlow().plot()


def run_with_trigger():
    """Run the flow with a JSON trigger payload, e.g. '{"request": "a gift for my sister"}'."""
    import json
    import sys

    if len(sys.argv) < 2:
        raise Exception("No trigger payload provided. Please provide JSON payload as argument.")

    try:
        trigger_payload = json.loads(sys.argv[1])
    except json.JSONDecodeError:
        raise Exception("Invalid JSON payload provided as argument")

    log_path = _enable_debug_log()
    flow = SalesAdvisorFlow()
    try:
        return flow.kickoff({"crewai_trigger_payload": trigger_payload})
    except Exception as e:
        raise Exception(f"An error occurred while running the flow with trigger: {e}")
    finally:
        _say(f"\nFull run log saved to {log_path}")


if __name__ == "__main__":
    kickoff()
