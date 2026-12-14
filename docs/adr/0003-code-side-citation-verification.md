# ADR 0003 - Verify citations in code, not with prompts

- Status: accepted
- Date: 2026-12-14

## Context

LLMs happily invent source ids or quote text that is not in the source. A
prompt that says "only cite real sources" is a suggestion, not a guarantee.

## Decision

The model returns structured claims (`text`, `chunk_ids`, `quote`). A pure
function then checks, for every claim:

1. every cited chunk id exists in the retrieved set;
2. the quote is a verbatim span of the cited chunk (case- and
   whitespace-insensitive substring match).

Claims failing either check are rejected and excluded from the answer's
citations. If nothing survives and the answer text is empty, the service
abstains.

## Consequences

- Hallucinated citations cannot reach the API response.
- The verifier is deterministic and unit-tested - no LLM in the loop.
- Only exact-span quotes pass; a paraphrased "quote" is rejected. This trades
  recall for precision, which is the right trade for a citation feature.
- Citation validity is a directly measurable eval metric.
