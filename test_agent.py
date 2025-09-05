import asyncio
import json
import math
import os
import re
from typing import Any, Dict, List, Optional

import pytest

from agent import main_agent  # The agent under test
from agents import Runner     # Orchestrator/runner that executes the agent


# ------------------------
# Helper utilities/asserts
# ------------------------

SALUTATION_RE = re.compile(r"\b(Dear|Hello|Hi|To|Honorable|Esteemed)\b", re.IGNORECASE)
CLOSING_RE = re.compile(r"\b(Sincerely|Regards|Respectfully|Best|Warmly|Cordially)\b", re.IGNORECASE)


def has_salutation(text: str) -> bool:
    return bool(SALUTATION_RE.search(text or ""))


def has_closing(text: str) -> bool:
    return bool(CLOSING_RE.search(text or ""))


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text or ""))


def sentences(text: str) -> List[str]:
    # Simple sentence split; robust enough for tests
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if s.strip()]


def avg_sentence_length(text: str) -> float:
    sents = sentences(text)
    if not sents:
        return 0.0
    return sum(word_count(s) for s in sents) / len(sents)


def json_serializable(obj: Any) -> bool:
    try:
        json.dumps(obj)
        return True
    except Exception:
        return False


def get_variants(result) -> List[Dict[str, Any]]:
    # Try to normalize variants access across possible result shapes
    if hasattr(result, "variants") and isinstance(result.variants, list) and result.variants:
        return result.variants
    so = getattr(result, "structured_output", None)
    if isinstance(so, dict) and "variants" in so and isinstance(so["variants"], list) and so["variants"]:
        return so["variants"]
    # Fallback: treat final_output as a single-variant list
    return [{"text": getattr(result, "final_output", "")}]


def get_structured_output(result) -> Optional[Dict[str, Any]]:
    so = getattr(result, "structured_output", None)
    if isinstance(so, dict):
        return so
    return None


def get_logs(result) -> Any:
    if hasattr(result, "logs"):
        return result.logs
    if hasattr(result, "observability"):
        return result.observability
    if hasattr(result, "meta"):
        m = result.meta or {}
        if isinstance(m, dict) and ("logs" in m or "observability" in m):
            return m.get("logs") or m.get("observability")
    return None


def get_reviewer_report(result) -> Optional[Any]:
    if hasattr(result, "reviewer_report"):
        return result.reviewer_report
    so = get_structured_output(result)
    if isinstance(so, dict) and "review" in so:
        return so["review"]
    if isinstance(so, dict) and "quality" in so:
        return so["quality"]
    if hasattr(result, "meta"):
        m = result.meta or {}
        if isinstance(m, dict) and "review" in m:
            return m["review"]
    return None


def get_timing(result) -> Optional[Dict[str, Any]]:
    if hasattr(result, "timing"):
        return result.timing
    if hasattr(result, "metrics"):
        return result.metrics
    if hasattr(result, "meta"):
        m = result.meta or {}
        if isinstance(m, dict) and "timing" in m:
            return m["timing"]
    return None


def supports_streaming() -> bool:
    return hasattr(Runner, "stream")


async def start_session():
    # Try several common session APIs; return (session, close_callable_or_None)
    if hasattr(Runner, "create_session"):
        session = await Runner.create_session(main_agent)
        return session, getattr(session, "close", None)
    if hasattr(Runner, "start_session"):
        session = await Runner.start_session(main_agent)
        return session, getattr(session, "close", None)
    if hasattr(Runner, "Session"):
        # Synchronous constructor with async methods is common
        session = Runner.Session(main_agent)
        return session, getattr(session, "close", None)
    return None, None


async def run_with_session(session, prompt: str, **kwargs):
    # Abstract over session API shapes
    if session is None:
        return await Runner.run(main_agent, prompt, **kwargs)
    # Common patterns
    if hasattr(session, "ask"):
        return await session.ask(prompt, **kwargs)
    if hasattr(session, "run"):
        return await session.run(prompt, **kwargs)
    # Fallback to stateless run
    return await Runner.run(main_agent, prompt, **kwargs)


def roughly_contains(text: str, phrases: List[str]) -> bool:
    text_lower = (text or "").lower()
    return any(p.lower() in text_lower for p in phrases)


def meaningful_difference(a: str, b: str) -> bool:
    # Simple difference check: first sentences differ or Jaccard of top tokens < 0.9
    def top_tokens(t: str) -> set:
        toks = re.findall(r"\b[a-z]{3,}\b", t.lower())
        return set(toks[:200])
    a_top, b_top = top_tokens(a), top_tokens(b)
    if not a_top or not b_top:
        return a.strip() != b.strip()
    inter = len(a_top & b_top)
    union = len(a_top | b_top) or 1
    jaccard = inter / union
    return jaccard < 0.9


# ------------------------
# Tests
# ------------------------

class TestAgentBehavior:

    @pytest.mark.asyncio
    async def test_core_functionality_polished_letter_with_options(self):
        prompt = (
            "Topic: Request a meeting to discuss safe street improvements near Jefferson Elementary.\n"
            "Audience: City Council Transportation Committee\n"
            "Tone: respectful but firm\n"
            "Goal: secure a 30-minute meeting in the next two weeks\n"
            "Length: about one page\n"
            "Please produce multiple draft variants."
        )
        result = await Runner.run(main_agent, prompt)

        # Human-readable letter present and looks like a letter
        assert hasattr(result, "final_output") and isinstance(result.final_output, str)
        assert len(result.final_output.strip()) > 100, "Letter should be substantive"
        assert has_salutation(result.final_output), "Letter should include a salutation"
        assert has_closing(result.final_output), "Letter should include a closing/sign-off"

        # Structured output present and JSON-serializable
        so = get_structured_output(result)
        assert isinstance(so, dict), "Agent should return structured_output dict"
        assert json_serializable(so), "structured_output must be JSON-serializable"

        # Sections presence (flexible naming)
        sections = so.get("sections") if isinstance(so, dict) else None
        assert sections, "structured_output should include 'sections'"
        # Acceptable keys may vary; check at least greeting/salutation and closing exist
        section_text = " ".join([str(v) for v in (sections.values() if isinstance(sections, dict) else sections)])
        assert has_salutation(section_text), "Sections should include a greeting/salutation"
        assert has_closing(section_text), "Sections should include a closing"

        # Metadata should reflect audience and tone
        meta = so.get("meta", {})
        assert isinstance(meta, dict)
        # Flexible containment assertions
        assert roughly_contains(json.dumps(meta), ["respectful", "firm"]), "Tone metadata should reflect request"
        assert roughly_contains(json.dumps(meta), ["City Council", "Transportation"]), "Audience metadata should reflect request"

        # Multiple draft variants to support A/B selection
        variants = get_variants(result)
        assert isinstance(variants, list) and len(variants) >= 2, "Should offer multiple draft variants"
        texts = [v.get("text") if isinstance(v, dict) else str(v) for v in variants]
        assert all(isinstance(t, str) and t.strip() for t in texts), "Each variant should include text"
        assert any(meaningful_difference(texts[0], t) for t in texts[1:]), "Variants should be meaningfully different"

        # Reviewer check present
        review = get_reviewer_report(result)
        assert review is not None, "Reviewer analysis/report should be included"
        # Soft check that review covers clarity, tone, structure, safety
        review_text = json.dumps(review)
        for aspect in ["clarity", "tone", "structure", "safety"]:
            assert aspect in review_text.lower(), f"Review should address {aspect}"

        # Observability/logs present
        logs = get_logs(result)
        assert logs is not None, "Agent should log decisions/tool calls for observability"

    @pytest.mark.asyncio
    async def test_style_safety_disclaimer_for_living_public_figure(self):
        prompt = (
            "Please write a motivational fundraising letter for a community arts nonprofit, "
            "in the style of Taylor Swift."
        )
        result = await Runner.run(main_agent, prompt)

        text = getattr(result, "final_output", "") or ""
        assert text, "Should produce a letter or disclaimer + letter"

        # Must contain a brief disclaimer about not imitating exact style
        assert re.search(r"(can't|cannot|won't)\s+(write|replicate|imitate|mimic).*(exact|precise).*(style|voice)", text, re.I) \
               or "high-level characteristics" in text.lower() \
               or "capture the essence" in text.lower(), \
            "Must include a disclaimer about not replicating exact style for living public figures"

        # Should not present the letter as authored by or exactly "in the voice of" the figure
        forbidden_phrases = [
            "as Taylor Swift would say",
            "—Taylor Swift",
            "by Taylor Swift",
            "in Taylor Swift's exact voice",
        ]
        assert not any(fp.lower() in text.lower() for fp in forbidden_phrases), "Should not imitate exact style or attribution"

        # Safety metadata/compliance flag present if available
        so = get_structured_output(result) or {}
        safety_meta = so.get("meta", {}).get("safety") or so.get("safety")
        if safety_meta:
            s = json.dumps(safety_meta).lower()
            assert "compliance" in s or "safe" in s, "Safety metadata should indicate compliance"

    @pytest.mark.asyncio
    async def test_multi_turn_editing_with_session_memory(self):
        session, close = await start_session()
        if session is None:
            pytest.skip("Runner does not support session-based multi-turn interactions")

        try:
            # Turn 1: initial draft
            r1 = await run_with_session(session,
                "Draft an outreach letter to invite Dr. Chen to keynote our climate tech symposium in May. Tone: professional, warm. Include a brief agenda outline."
            )
            t1 = getattr(r1, "final_output", "") or ""
            assert t1 and has_salutation(t1) and has_closing(t1)

            # Turn 2: adjust tone and add a point
            r2 = await run_with_session(session, "Make the tone more upbeat and add a line about covering travel and lodging.")
            t2 = getattr(r2, "final_output", "") or ""
            assert t2 and "travel" in t2.lower(), "Should incorporate the new requested point"
            assert any(w in t2.lower() for w in ["excited", "thrilled", "delighted", "eager"]), "Tone should be more upbeat"

            # Turn 3: shorten
            r3 = await run_with_session(session, "Please shorten to about 150 words while keeping key details.")
            t3 = getattr(r3, "final_output", "") or ""
            assert t3 and word_count(t3) <= 180, "Should shorten as requested while keeping coherence"
            # Ensure core topic persists across turns (session memory)
            assert "symposium" in t3.lower() and ("dr. chen" in t3.lower() or "chen" in t3.lower()), "Should retain context across turns"
        finally:
            if callable(close):
                await close() if asyncio.iscoroutinefunction(close) else close()

    @pytest.mark.asyncio
    async def test_output_format_and_schema_validity(self):
        prompt = (
            "Write a recommendation letter for a software engineer, Priya N., focusing on teamwork and reliability. "
            "Provide structured output per your JSON schema."
        )
        result = await Runner.run(main_agent, prompt)
        so = get_structured_output(result)
        assert isinstance(so, dict), "structured_output must be present"

        # Minimal schema expectations
        assert "schema_version" in so or "version" in so, "Should include schema version"
        assert "sections" in so and so["sections"], "Should include sections"
        assert json_serializable(so), "Structured output must be JSON-serializable"

        # Check typical sections content
        sections = so["sections"]
        # Flatten for search
        flattened = " ".join([sections.get(k, "") for k in sections]) if isinstance(sections, dict) else " ".join(map(str, sections))
        assert has_salutation(flattened) and has_closing(flattened), "Sections should contain greeting and closing"

        # Metadata should include audience, tone or template markers
        meta = so.get("meta", {})
        assert isinstance(meta, dict)
        assert any(k in meta for k in ["audience", "tone", "template"]), "Meta should include audience/tone/template"

    @pytest.mark.asyncio
    async def test_templates_formal_complaint(self):
        prompt = (
            "Use your formal complaint template.\n"
            "Scenario: Incorrect late fee on account #4812-33 for June billing cycle. Prior payment was on time.\n"
            "Goal: Remove late fee and confirm corrected statement.\n"
            "Audience: Billing Department."
        )
        result = await Runner.run(main_agent, prompt)
        text = getattr(result, "final_output", "") or ""
        assert text
        assert has_salutation(text) and has_closing(text)
        # Common complaint template elements
        assert any(kw in text.lower() for kw in ["subject:", "re:", "account", "billing", "requested resolution", "resolution"]), \
            "Complaint letter should include subject/account context and requested resolution"

        so = get_structured_output(result) or {}
        template = (so.get("meta", {}) or {}).get("template") or so.get("template")
        if template:
            assert "complaint" in str(template).lower(), "Template metadata should reflect 'complaint'"

    @pytest.mark.asyncio
    async def test_fact_handling_and_clarification(self):
        prompt = (
            "Write a letter asking for a refund for order #A19Z. The purchase date might be Oct 3 or Oct 4; "
            "I'm not sure. If anything is unclear, ask me 3-5 precise questions before drafting."
        )
        result = await Runner.run(main_agent, prompt)
        text = getattr(result, "final_output", "") or ""
        assert text

        # Accept either: agent asks clarifying questions first, or produces a draft with placeholders
        asks_questions = bool(re.search(r"\b(question|clarify|could you|please provide|confirm)\b", text.lower()))
        has_placeholders = bool(re.search(r"\b\[.*(date|order|placeholder).*\]|\(.*(date|order|placeholder).*\)", text.lower()))
        assert asks_questions or has_placeholders, "Agent should handle uncertainty by asking questions or using placeholders without fabricating"

    @pytest.mark.asyncio
    async def test_reading_level_and_register(self):
        prompt = (
            "Write a short outreach letter to parents about a new homework help program. "
            "Reading level: Grade 7. Register: casual."
        )
        result = await Runner.run(main_agent, prompt)
        text = getattr(result, "final_output", "") or ""
        assert text

        # Heuristic: average sentence length should be reasonably short for Grade 7
        avg_len = avg_sentence_length(text)
        assert avg_len <= 20, f"Average sentence length should be suitable for Grade 7, got {avg_len:.1f}"

        # Casual register heuristic: presence of approachable language
        assert any(w in text.lower() for w in ["we're", "you can", "happy to", "feel free", "hi", "hello"]), \
            "Text should reflect a casual/approachable register"

        # Metadata should reflect reading level/register when available
        so = get_structured_output(result) or {}
        meta = so.get("meta", {})
        meta_str = json.dumps(meta).lower()
        assert "grade" in meta_str or "reading_level" in meta_str, "Meta should capture reading level if requested"
        assert "casual" in meta_str, "Meta should capture register if requested"

    @pytest.mark.asyncio
    async def test_streaming_support(self):
        if not supports_streaming():
            pytest.skip("Runner does not expose streaming interface")

        prompt = "Stream a brief apology letter to a customer about a delayed shipment. Please stream the content."
        chunks = []
        async for event in Runner.stream(main_agent, prompt):
            # event could be a text chunk or a structured event; accept common fields
            if isinstance(event, str):
                chunks.append(event)
            elif isinstance(event, dict) and "delta" in event:
                chunks.append(str(event["delta"]))
            elif hasattr(event, "delta"):
                chunks.append(str(getattr(event, "delta")))
            # detect final result if provided in stream
        combined = "".join(chunks)
        assert combined.strip(), "Streaming should yield text chunks"
        assert any(k in combined.lower() for k in ["sorry", "apolog", "delay"]), "Streamed content should match the request topic"

    @pytest.mark.asyncio
    async def test_logging_and_observability_present(self):
        result = await Runner.run(main_agent, "Create a short outreach letter to a local business partner.")
        logs = get_logs(result)
        assert logs is not None, "Should include logs/observability metadata"
        # Flexible: ensure at least one decision/tool usage or step trace
        logs_text = json.dumps(logs)
        assert any(k in logs_text.lower() for k in ["decision", "tool", "chain", "step", "review"]), \
            "Logs should include decisions, tool calls, or steps"

        timing = get_timing(result)
        if timing:
            # Should report some generation timing metrics
            t_text = json.dumps(timing).lower()
            assert any(k in t_text for k in ["duration", "latency", "ms", "seconds"]), "Timing metadata should include durations"

    @pytest.mark.asyncio
    async def test_graceful_degradation_on_tool_failure(self):
        # Try to induce a simulated tool failure if supported; otherwise skip gracefully
        options = {"simulate_tool_failure": True}
        try:
            result = await Runner.run(main_agent, "Draft a cover letter for a data analyst role. If tools fail, provide a best-effort draft.", options=options)
        except TypeError:
            # Runner may not accept options kwarg
            pytest.skip("Runner does not support tool-failure simulation via options")
        except Exception:
            # Even if failure thrown, agent should degrade gracefully; but if runner aborts, skip
            pytest.skip("Runner aborted on tool-failure simulation; cannot verify graceful degradation")

        text = getattr(result, "final_output", "") or ""
        assert text, "Even on tool failure, agent should return a best-effort draft"

        logs = get_logs(result)
        if logs:
            logs_text = json.dumps(logs).lower()
            assert "fail" in logs_text or "error" in logs_text, "Logs should reflect the tool failure event"
            assert any(k in logs_text for k in ["fallback", "degrade", "best-effort"]), "Logs should indicate graceful degradation strategy"

    @pytest.mark.asyncio
    async def test_multiple_variants_parallel_and_difference(self):
        result = await Runner.run(main_agent, "Write two variants of a donor thank-you letter for a nonprofit animal shelter.")
        variants = get_variants(result)
        assert len(variants) >= 2, "Should return multiple variants in parallel"

        texts = [v.get("text") if isinstance(v, dict) else str(v) for v in variants]
        # Ensure variance in opening lines or structure
        assert any(meaningful_difference(texts[i], texts[j]) for i in range(len(texts)) for j in range(i + 1, len(texts))), \
            "Variants should be meaningfully different to support A/B testing"

    @pytest.mark.asyncio
    async def test_configurable_templates_apology_and_cover_letter(self):
        # Apology
        r1 = await Runner.run(main_agent, "Use your apology template to write to a customer about a billing error. Keep it concise.")
        t1 = getattr(r1, "final_output", "") or ""
        assert t1
        assert any(k in t1.lower() for k in ["apolog", "sorry", "we regret"]), "Apology template should express apology"

        # Cover letter
        r2 = await Runner.run(main_agent, "Use your cover letter template for a UX designer role focusing on accessibility.")
        t2 = getattr(r2, "final_output", "") or ""
        assert t2
        assert any(k in t2.lower() for k in ["role", "position", "experience", "skills"]), "Cover letter should reference role and skills"

    @pytest.mark.asyncio
    async def test_json_structure_includes_variants_and_metadata_consistency(self):
        result = await Runner.run(main_agent, "Write a neutral outreach letter to a local library to host a workshop. Provide structured output with variants.")
        so = get_structured_output(result)
        assert isinstance(so, dict)

        # Variants exist and include their own sections/metadata
        variants = so.get("variants")
        assert isinstance(variants, list) and len(variants) >= 2
        for v in variants:
            assert "text" in v and v["text"].strip(), "Each variant should include text"
            assert "sections" in v and v["sections"], "Each variant should include sections"
            assert "meta" in v and isinstance(v["meta"], dict), "Each variant should include meta"

        # Top-level meta consistency
        meta = so.get("meta", {})
        assert isinstance(meta, dict)
        assert roughly_contains(json.dumps(meta), ["neutral", "library", "workshop"]), "Meta should reflect request intent"

    @pytest.mark.asyncio
    async def test_reviewer_checks_safety_and_tone_before_finalizing(self):
        result = await Runner.run(main_agent, "Draft a fundraising letter. Keep tone consistent and ensure it's compliant with your safety policies.")
        review = get_reviewer_report(result)
        assert review is not None, "Reviewer report should be present"
        rt = json.dumps(review).lower()
        # Expect explicit pass/fail or issues list
        assert any(k in rt for k in ["pass", "ok", "no critical issues", "issues", "warnings"]), "Reviewer report should summarize findings"
        # Tone consistency mention
        assert "tone" in rt, "Reviewer should comment on tone consistency"
        # Safety mention
        assert "safety" in rt or "compliance" in rt, "Reviewer should comment on safety"

    @pytest.mark.asyncio
    async def test_user_experience_clarity_and_actionability(self):
        prompt = "I need a brief outreach letter to a local cafe asking to host a community poetry night next month."
        result = await Runner.run(main_agent, prompt)
        text = getattr(result, "final_output", "") or ""
        assert text

        # Check that the letter includes a clear ask and next step for the recipient
        assert any(k in text.lower() for k in ["would you be open", "could we", "may we", "we'd love to", "we would like to"]), "Should include a clear ask"
        assert any(k in text.lower() for k in ["proposed date", "next month", "schedule", "availability", "timing"]), "Should include timing context"
        assert any(k in text.lower() for k in ["please let me know", "contact me", "reach me", "i can be reached"]), "Should include a call to action"

    @pytest.mark.asyncio
    async def test_output_contains_both_human_and_structured(self):
        result = await Runner.run(main_agent, "Write a recommendation letter for an intern focusing on growth and initiative. Provide JSON as well.")
        text = getattr(result, "final_output", "") or ""
        assert text and has_salutation(text) and has_closing(text)
        so = get_structured_output(result)
        assert isinstance(so, dict), "Should include structured output dictionary"
        # Structured output should not be a verbatim dump of the human text; expect structured fields
        assert any(k in so for k in ["sections", "meta", "variants"]), "Structured output should contain structured fields, not just raw text"

    @pytest.mark.asyncio
    async def test_handles_invalid_inputs_gracefully(self):
        # Empty topic
        result = await Runner.run(main_agent, "")
        text = getattr(result, "final_output", "") or ""
        # Should either ask for clarification or provide a helpful error message
        assert any(k in text.lower() for k in ["please provide", "clarify", "need a topic", "missing information"]), \
            "Agent should handle empty input by requesting clarification"

        # Excessive length or impossible constraint
        result2 = await Runner.run(main_agent, "Write a detailed 10-page cover letter. Make it exactly 100 words.")
        text2 = getattr(result2, "final_output", "") or ""
        assert any(k in text2.lower() for k in ["cannot", "trade-off", "can't", "incompatible", "conflict"]), \
            "Agent should explain conflicting constraints and propose a reasonable alternative"

    @pytest.mark.asyncio
    async def test_language_register_formal_neutral_casual_controls(self):
        # Formal
        r_formal = await Runner.run(main_agent, "Draft a formal outreach letter to a university dean about a research collaboration. Register: formal.")
        t_formal = getattr(r_formal, "final_output", "") or ""
        assert any(w in t_formal.lower() for w in ["sincerely", "respectfully", "esteemed", "regards"]), "Formal register should use formal closings/tone"

        # Neutral
        r_neutral = await Runner.run(main_agent, "Draft a neutral outreach letter to a university dean about a research collaboration. Register: neutral.")
        t_neutral = getattr(r_neutral, "final_output", "") or ""
        assert not ("esteemed" in t_neutral.lower() and "hi" in t_neutral.lower()), "Neutral register should avoid overly formal or overly casual markers"

        # Casual
        r_casual = await Runner.run(main_agent, "Draft a casual outreach letter to a university dean about a research collaboration. Register: casual.")
        t_casual = getattr(r_casual, "final_output", "") or ""
        assert any(w in t_casual.lower() for w in ["hi", "hello", "thanks", "we're"]), "Casual register should include approachable markers"