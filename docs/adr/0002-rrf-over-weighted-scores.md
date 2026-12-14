# ADR 0002 - Reciprocal Rank Fusion instead of weighted scores

- Status: accepted
- Date: 2026-12-14

## Context

Hybrid retrieval combines two rankings: cosine similarity from pgvector and
`ts_rank` from full-text search. These scores live on different, non-comparable
scales and shift with query length and corpus size.

## Decision

Fuse rankings with Reciprocal Rank Fusion: `score = Σ 1 / (k + rank)`, k = 60.

## Consequences

- Only rank order matters, so no per-corpus score normalization is needed.
- An item found by both retrievers is promoted; one strong signal still surfaces.
- Ties are broken deterministically by chunk id, keeping eval runs reproducible.
- Each fused chunk keeps its best raw similarity, so abstention thresholds stay
  meaningful even though the fused ordering uses RRF.
- Weighting the two retrievers is not possible without extending the formula;
  if one retriever proves much stronger, add a weighted variant and compare it
  with the eval harness.
