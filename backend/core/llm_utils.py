"""LLM response helpers shared by Anthropic-compatible providers."""
from typing import Any, Iterable, List


def extract_text_content(content: Iterable[Any]) -> str:
    """Return text from Anthropic-compatible response blocks.

    Thinking/reasoning blocks are deliberately excluded: only final answer text
    may be returned to users or parsed as JSON.
    """
    texts: List[str] = []
    for block in content or []:
        if isinstance(block, str):
            texts.append(block)
            continue

        block_type = getattr(block, "type", None)
        text = getattr(block, "text", None)
        if isinstance(block, dict):
            block_type = block.get("type", block_type)
            text = block.get("text", text)

        if isinstance(text, str) and block_type in (None, "text"):
            texts.append(text)

    return "\n".join(t for t in texts if t)
