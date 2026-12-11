---
title: Customer Support Escalation Policy
department: public
acl: [public]
owner: support
---

# Customer Support Escalation Policy

Support handles customer issues through four tiers. The goal is to acknowledge
every ticket within its SLA and to escalate before the customer has to ask.

## Severity levels and SLAs

| Severity | Definition | First response | Update cadence |
|---|---|---|---|
| P1 | Production down or data loss for a customer | 15 minutes | every 30 minutes |
| P2 | Major feature unavailable, workaround exists | 4 hours | every 4 hours |
| P3 | Degraded performance or non-critical bug | 1 business day | every 2 days |
| P4 | Question, documentation, or enhancement request | 2 business days | weekly |

P1 tickets page the on-call support lead immediately, day or night. P1 means a
customer cannot use Northwind at all, not that a single workflow is slow.

## Tiers

**Tier 1** handles account questions, billing, password resets, and documented
how-to issues. **Tier 2** handles configuration, integrations, and reproducible
bugs. **Tier 3** is the engineering support rotation, which handles suspected
platform defects and data issues. **Tier 4** is the engineering incident
commander, engaged for any P1 that is not resolved within 60 minutes.

## Escalation path

1. The support agent assigns severity and posts in `#support-escalations`.
2. Tier 2 reviews within the SLA and reproduces the issue.
3. If a platform defect is suspected, Tier 3 is paged with the ticket link,
   customer impact, and reproduction steps.
4. If the customer is down and no workaround exists, declare a P1 and page the
   incident commander.

Never downgrade a severity without the customer's agreement. If the customer
disagrees with the severity, escalate to the support manager.

## Status page and communication

Customer-facing updates go to `status.acme.example`. The first public update is
posted within **30 minutes** of a confirmed P1. Updates must state impact,
current mitigation, and the next update time. Do not speculate about root cause
in public updates.

## Closing tickets

Close a ticket only after the customer confirms resolution, or after three
business days with no response for P3/P4. Link the incident, the fix, and any
follow-up ticket in the closing note. Reopened tickets within seven days count
against the original resolution SLA.
