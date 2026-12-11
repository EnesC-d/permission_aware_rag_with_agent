---
title: Database Migration Guide
department: engineering
acl: [engineering]
owner: data-platform
---

# Database Migration Guide

All schema changes go through the migration pipeline. Production migrations are
reviewed by the data platform team and must be backward compatible with the
currently deployed application version.

## Expand and contract

Use three phases for any breaking change:

1. **Expand** — add the new column or table, nullable, with no default rewrite.
2. **Migrate** — dual-write from the application and backfill in bounded batches.
3. **Contract** — stop reading the old shape, then drop it in a later release.

Never combine an expand and a contract in the same deploy. A rollback must always
find a schema the previous application version can read.

## Rules

- No `ALTER TABLE ... ADD COLUMN ... NOT NULL DEFAULT` on tables over 10 million
  rows without a lock review; use a nullable column plus a backfill.
- Index creation on production uses `CREATE INDEX CONCURRENTLY`.
- No destructive migration during the change freeze or an active incident.
- Every migration has a down script, even if it is only documented as "restore
  from backup".
- Migrations run before the application deploy, never inside the app process.

## Timeouts and error codes

The migration runner enforces a **30 minute** statement timeout and a **2 hour**
job timeout. A statement that exceeds the timeout fails with `E_DB_TIMEOUT` and
the migration is marked failed; fix the query rather than retrying it. A lock
wait longer than 60 seconds fails with `E_DB_LOCK_TIMEOUT`, which almost always
means a long-running transaction is blocking the DDL.

## Backfills

Backfill in batches of **5,000 rows** with a short sleep between batches. Track
progress in the migration log. A backfill that runs longer than 30 minutes must
be moved to a background job with a resumable cursor. Never backfill in the same
transaction as the schema change.

## Testing

Run the migration against a production-sized snapshot in staging. Check the
query plan for new indexes and confirm that the migration is idempotent. The
pipeline runs `migrate up`, `migrate down`, and `migrate up` again before it
allows a production run.

## Rollback

Application rollback is always safe if expand/contract was followed. Schema
rollback is a forward fix in almost every case: write a new migration that
reverses the change. Restoring from a backup is a last resort and requires an
incident commander decision.

## Ownership

Each migration has an owner in the migration file header. The owner is
responsible for the backfill, the cleanup migration, and the post-deploy check.
Orphaned migrations older than 30 days are reported weekly.
