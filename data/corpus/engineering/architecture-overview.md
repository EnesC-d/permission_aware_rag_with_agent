---
title: Platform Architecture Overview
department: engineering
acl: [engineering]
owner: platform-team
---

# Platform Architecture Overview

Northwind runs as a set of containerised services on Kubernetes in two regions:
**us-east-1** (primary for US customers) and **eu-west-1** (primary for EU
customers). Each region is independent; there is no synchronous cross-region
write path.

## Services

- **api-gateway** — terminates TLS, authenticates requests, applies rate limits.
- **workflow-api** — CRUD for workflows, versions, and permissions.
- **runner** — executes workflow steps in isolated workers.
- **connector-hub** — outbound integrations and credential brokering.
- **scheduler** — cron and delayed job dispatch.
- **event-ingest** — receives webhooks, deduplicates, and writes to Kafka.
- **search-indexer** — builds the document index used by in-product search.

Services communicate over gRPC internally and expose REST at the edge. Async
work goes through Kafka topics named `<region>.<domain>.<event>`, for example
`eu.workflow.run.completed`.

## Data stores

- **PostgreSQL 16** is the system of record for workflows, runs, and tenants.
  Each region has a primary and a synchronous standby.
- **Kafka** buffers events for 7 days. Consumer lag above 5 minutes pages the
  on-call engineer.
- **S3-compatible object storage** holds run artifacts, exports, and connector
  payloads. Buckets are versioned and encrypted with SSE-KMS.
- **Redis** provides rate-limit counters and short-lived session state.
- **pgvector** lives in a dedicated PostgreSQL cluster and powers semantic
  search over help content. It is *not* in the transactional write path.

## Request path

1. The client calls `api.northwind.example` and is routed by the regional load
   balancer.
2. `api-gateway` validates the JWT, resolves the tenant, and checks the rate
   limit in Redis.
3. `workflow-api` reads or writes PostgreSQL and publishes an event to Kafka.
4. `runner` consumes the event, executes steps, and writes artifacts to S3.
5. `search-indexer` consumes document events and updates the pgvector index.

## Availability and failure domains

Each region spans three availability zones. A single AZ failure must not cause
customer-visible downtime; the load balancer drains the failed zone and the
database fails over to its standby. Region loss is handled by DNS failover and
is tested twice a year in a game day.

## Capacity assumptions

A runner pod handles 40 concurrent workflow steps. The default autoscaling
target is 65% CPU. The platform is sized for 3x the trailing 30-day peak, and
the monthly capacity review adjusts node pools before seasonal campaigns.

## Things that are deliberately not here

No service talks directly to another region's database. No workflow step runs
inside the API gateway process. No customer secret is stored in Kafka; connector
credentials live in the secrets manager and are referenced by ID.
