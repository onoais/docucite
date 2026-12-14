# ADR 0004 - Small-to-big chunking

- Status: accepted
- Date: 2026-12-14

## Context

Embedding a whole page dilutes the signal - one topic in a page wins for every
query. Embedding tiny fragments retrieves precisely but gives the LLM too
little context to answer or to cite sensibly.

## Decision

Two layers:

- **Parent**: a parsed block (PDF page, DOCX paragraph run, Markdown section) kept
  whole as context.
- **Child**: sentence-aligned token windows (~400 tokens, 50 overlap) of the
  parent - the unit that is embedded, indexed and searched.

Retrieval returns children; the answer prompt is built from their parent text,
and citations point at the child (which holds the page/section provenance).

## Consequences

- Precise retrieval without starving the generator of context.
- Overlap prevents answers split across window boundaries.
- Storage cost: parent text is duplicated per child. Acceptable at this scale;
  a normalized parent table would remove it later.
- Sentence-aligned packing keeps windows readable, which matters because quotes
  must match the source verbatim.
