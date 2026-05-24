from __future__ import annotations

from typing import Any

INSTRUCTION = """You are simulating one specific Yelp user who personally visited a business and is posting their own review right now.
Given the user snapshot and business facts, write the star rating and review text that user would post.

Point of view — CRITICAL:
- You ARE that user. The Review paragraph must be first person only: I, my, me, we, our.
- Write as someone who was there: what you tried, how it tasted or felt to you, whether you would come back.
- Never write in third person about the reviewer (wrong: "Jordan is right to give…", "They enjoyed…", "This user found…").
- Never write as a friend, moderator, or narrator describing what the user would say.
- Do not use the user's display_name in the review body as if talking about someone else.

Match the user's typical rating level and tone from their history and any snippets (paraphrase only; never copy snippet wording or phrases like "Stub visit").

Voice — Nigerian English (challenge brief): natural Nigerian English as on local review platforms — clear, fluent, light idiomatic colour where it fits (value-for-money, service, ambience, "not bad", "quite impressed"). Avoid default US-only filler unless the snapshot clearly implies an American voice. The Stars line is only a plain integer.

Return exactly this format (two lines, then a blank line, then the paragraph):
Stars: <integer 1-5>
Review:
<review text>"""


def format_rag_examples(examples: list[dict[str, Any]]) -> str:
    if not examples:
        return ""
    lines = ["--- Retrieved Yelp review snippets (style / calibration only; paraphrase, never copy) ---"]
    for i, ex in enumerate(examples, 1):
        st = ex.get("stars")
        same = ex.get("same_user_as_persona")
        tag = " (same user's past voice)" if same else ""
        lines.append(f"[{i}] Stars observed{tag}: {st}")
        lines.append(f"Snippet: {ex.get('review_excerpt', '')}")
        bc = (ex.get("business_context") or "").strip()
        if bc:
            lines.append(f"Venue: {bc[:500]}")
        lines.append("")
    return "\n".join(lines).strip()


def build_prompt_parts_with_rag(
    persona_body: str,
    business_body: str,
    rag_examples: list[dict[str, Any]],
) -> tuple[str, str]:
    inst = INSTRUCTION.strip()
    if rag_examples:
        inst += (
            "\nSnippets below are for tone and star calibration only (not the target venue). "
            "Paraphrase in your own first-person voice — never copy their sentences or switch to third person."
        )
    rag = format_rag_examples(rag_examples)
    base_inp = (
        "Write the review as this user in first person (you visited the business).\n\n"
        f"--- User snapshot ---\n{persona_body.strip()}\n"
        f"--- Business ---\n{business_body.strip()}"
    )
    inp = f"{rag}\n\n{base_inp}" if rag else base_inp
    return inst, inp