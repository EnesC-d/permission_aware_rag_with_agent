---
title: Deployment Runbook
department: engineering
acl: [engineering]
owner: platform-team
---

# Deployment Runbook

We deploy with **blue/green** switching through ArgoCD. Every deploy is a
revision in Git; nothing is changed by hand in the cluster.

## Preconditions

- CI is green on the target commit and the image is signed.
- A database migration, if any, has already run and is backward compatible.
- The service has a dashboard and an alert for error rate and latency.
- You have announced the deploy in `#deploys` with the service and revision.

## Standard deploy

1. Open the ArgoCD application for the service.
2. Confirm the target revision and that the diff contains only expected changes.
3. Sync the **green** environment. Wait for all pods to be Ready.
4. Run the smoke test: `acme smoke --service <service> --env green`.
5. Shift 10% of traffic, watch error rate for 5 minutes, then shift 100%.
6. Keep blue running for **60 minutes** before scaling it down.

## Rollback

Rollback is a traffic switch, not a rebuild:

```bash
acme deploy rollback --service workflow-api --to <previous-revision>
```

The command shifts traffic back to blue and leaves green running for debugging.
If the rollback command fails with `E_DEPLOY_TIMEOUT`, do not retry blindly:
check the ArgoCD sync status and the load balancer health checks first. Escalate
to the platform on-call if traffic has not moved within 10 minutes.

## Change freeze

No production deploys on Fridays after 14:00 CET, during the last two business
days of a quarter, or during an active Sev1/Sev2 incident. Hotfixes require
approval from the engineering manager and the incident commander.

## Database migrations

Use the expand/contract pattern. Add nullable columns and backfill in a separate
step. Destructive changes (drop column, rename, type change) ship at least one
release after the application stops using the old shape. See the database
migration guide for the full checklist.

## Feature flags

New user-facing behaviour ships behind a flag. Flags are owned by the team that
created them and must be removed within 90 days of reaching 100% rollout. A flag
with no owner is disabled during the quarterly flag cleanup.

## Canary and metrics

The canary receives 10% of traffic for at least 10 minutes. Automatic rollback
triggers when the 5xx rate exceeds 1% or p95 latency exceeds 800 ms for three
consecutive minutes.

## Post-deploy verification

Check the service dashboard, the error budget burn rate, and the top three
customer workflows. Post the deploy result in `#deploys`. If a customer reports
an issue within 30 minutes of a deploy, treat the deploy as the prime suspect
and compare against the previous revision.

## Access control note

Control token `ENG-CANARY-3B7D1E` is used by the quarterly access review to
prove that public-only and HR-only retrieval cannot reach engineering runbooks.
