---
title: Public API Rate Limits
department: engineering
acl: [engineering]
owner: api-team
---

# Public API Rate Limits

The Northwind public API is rate limited per API key and per tenant. Limits are
enforced at `api-gateway` using Redis counters.

## Default limits

| Plan | Sustained | Burst | Concurrent requests |
|---|---|---|---|
| Starter | 60 req/min | 20 | 5 |
| Growth | 600 req/min | 100 | 25 |
| Enterprise | 3,000 req/min | 500 | 100 |

The sustained limit is a sliding window. Burst allowance refills continuously at
the sustained rate; it is not a separate daily bucket. Enterprise limits can be
raised for a specific integration after a capacity review.

## Response headers

Every response includes:

- `X-RateLimit-Limit` — the sustained limit for the key.
- `X-RateLimit-Remaining` — requests left in the current window.
- `X-RateLimit-Reset` — Unix seconds until the window resets.
- `Retry-After` — present on 429 responses, in seconds.

## 429 behaviour

A throttled request returns HTTP **429** with error code `E_RATE_LIMIT`. Clients
must back off exponentially with jitter and must not retry faster than the
`Retry-After` value. Retrying immediately can extend the block.

## Authentication errors

An expired or malformed token returns **401** with `E_AUTH_EXPIRED` or
`E_AUTH_INVALID`. A valid token without the required scope returns **403** with
`E_FORBIDDEN_SCOPE`. Do not retry 401 responses without refreshing the token;
repeated auth failures are logged and may trigger key suspension.

## Webhooks

Outbound webhooks are limited to **100 deliveries per minute per endpoint**.
Failed deliveries retry at 1, 5, 30, and 120 minutes, then move to the dead-letter
queue. The dead-letter queue is retained for 7 days and can be replayed from the
dashboard. A webhook endpoint that fails for 24 hours is disabled and the tenant
admin is emailed.

## Idempotency

Write endpoints accept an `Idempotency-Key` header. Keys are retained for 24
hours. Reusing a key with a different body returns **409** with
`E_IDEMPOTENCY_CONFLICT`. This is the recommended way to make retries safe.

## Special endpoints

The bulk export endpoint is limited to **5 concurrent exports per tenant** and
returns `E_EXPORT_BUSY` when the limit is reached. The search endpoint has a
separate limit of 120 req/min regardless of plan because it is backed by the
pgvector cluster.

## Requesting a limit increase

Open a support ticket with the integration name, expected request rate, and
traffic pattern. Growth increases are approved by support engineering; Enterprise
increases require an architecture review and are usually provisioned within five
business days.
