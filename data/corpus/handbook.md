# DocuCite Handbook

## Support Policy

Customers can request a refund for any purchase. The refund window is 30 days from purchase.
After that window, refunds are handled case by case by the support lead.

## Shipping

Orders leave the warehouse the same day. Shipping takes 5 business days for domestic
addresses and 12 business days for international ones.

## Operations

### Deployments

Every deploy ships an immutable image tag. If a release misbehaves, roll back to the previous
image tag first, then open an incident and page the owning team.

### Ownership

The payments on-call is owned by the platform team. Data pipeline incidents go to the data team.

## Retrieval Architecture

Documents are chunked into overlapping token windows and stored in PostgreSQL. Retrieval uses
an HNSW index over cosine distance in pgvector, fused with full-text search through
Reciprocal Rank Fusion.
