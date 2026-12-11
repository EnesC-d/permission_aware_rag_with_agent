---
title: On-Call Handbook
department: engineering
acl: [engineering]
owner: sre
---

# On-Call Handbook

On-call is a shared responsibility across engineering. The rotation is weekly
and changes on **Monday at 10:00 CET**. The schedule lives in PagerDuty, and the
handoff note is written in the `#oncall` channel.

## Rotation and compensation

Primary on-call is one week, with a secondary as backup. On-call compensation is
**€350 per week** for primary and **€150 per week** for secondary, paid with the
next payroll. A page that requires work outside 08:00–20:00 local time earns
time off in lieu at the engineer's discretion, approved by the manager.

## Responsibilities

- Acknowledge pages within **15 minutes** for Sev1/Sev2, 1 hour for Sev3.
- Triage, mitigate, and communicate. You are not expected to fix everything
  alone; escalating is part of the job.
- Keep the handoff note current: open incidents, risks, and anything that needs
  a follow-up.
- Do not start risky deploys during your on-call week unless they are part of an
  incident mitigation.

## Runbooks

Every alert links to a runbook. If a runbook is missing or wrong, fix it during
the shift or open a ticket the same day. The on-call engineer owns runbook
quality for their services for the week.

## Escalation ladder

1. Primary on-call.
2. Secondary on-call after 10 minutes without acknowledgement.
3. Service owner / team lead after 20 minutes.
4. Engineering manager and incident commander for Sev1, or if the customer
   impact is still unknown after 30 minutes.

Security incidents page the security on-call in parallel; do not wait for the
normal ladder.

## Alert hygiene

An alert that fires more than three times a week without action is noise. Tune
it or delete it. Every page should be actionable, have a runbook, and identify
the service and environment. Dashboards are not alerts.

## Handoff

The outgoing engineer posts a handoff note by 10:00 on Monday with:

- Open incidents and their current state.
- Recent changes that could affect reliability.
- Known risky areas for the coming week.
- Any planned maintenance or deploys.

The incoming engineer acknowledges the handoff in the channel. A handoff without
an acknowledgement is not complete.

## After hours

If you are paged while asleep, you are not expected to be at a keyboard within
15 minutes; acknowledge, assess, and escalate if needed. Safety comes first. Do
not drive while handling an incident.
