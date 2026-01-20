from typing import List, Optional

from qdrant_client import models


def generate_rag_prompt(points: List[models.ScoredPoint]) -> str:
    lines = list()

    lines.append("## Additional Context")
    lines.append("The following information were added based on the users request.")
    lines.append("Use this information as base to generate the response.")
    lines.append("")

    for point in points:
        lines.append("---")
        lines.append(_format_point(point))

    return "\n".join(lines)


def _format_point(point: models.ScoredPoint) -> str:
    score = point.score
    pid = point.id
    story = _from_payload(point.payload, "story")
    content = _from_payload(point.payload, "content")

    header_bits = list(f"score={score:.4f}")
    header_bits.append(f"id={pid}")
    if story:
        header_bits.append(f"story={story}")

    header = " | ".join(header_bits)
    return f"{header}\n{content}"


def _from_payload(payload: models.Payload | None, key: str) -> Optional[str]:
    return payload.get(key) if payload else None
