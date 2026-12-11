---
title: Incident Response Plan
department: engineering
acl: [engineering, hr]
owner: sre
---

# Incident Response Plan

This plan applies to all production incidents. The incident commander (IC) owns
the response; nobody else directs traffic or decides severity.

## Severity definitions

- **Sev1** — customer data at risk, full outage, or a security breach. Page the
  IC immediately and open a war room.
- **Sev2** — major feature unavailable for many customers, or a P1 support ticket
  confirmed as a platform defect.
- **Sev3** — degraded performance or a workaround exists.
- **Sev4** — minor bug or internal-only impact.

## First 15 minutes

1. Acknowledge the page within **15 minutes**.
2. Declare the incident in `#incidents` using the bot command
   `/incident declare severity=Sev2 service=runner`.
3. Assign an IC, a communications lead, and a scribe. The IC does not debug.
4. Post an initial customer-impact statement within 30 minutes.
5. Open a timeline document from the incident template.

## Roles

**Incident commander** coordinates, decides, and escalates. **Communications
lead** owns the status page and customer updates. **Scribe** records timestamps,
decisions, and hypotheses. **Subject matter experts** investigate and propose
mitigations. On a Sev1, the VP of Engineering is notified automatically.

## Mitigate first, diagnose second

Prefer the fastest reversible mitigation: roll back the deploy, shift traffic,
disable the feature flag, or scale the affected service. Do not block mitigation
on finding the root cause. Every mitigation is announced in the channel with the
time and the expected effect.

## Escalation

If there is no mitigation within **30 minutes** for a Sev1, or **2 hours** for a
Sev2, escalate to the engineering manager and then the director. For suspected
security incidents, page the security on-call and preserve logs before rotating
credentials.

## Communication cadence

Update the status page and `#incidents` every 30 minutes for Sev1 and every 2
hours for Sev2, even when there is no new information. State impact, mitigation
in progress, and the next update time. Never speculate about root cause in
customer-facing updates.

## Resolution and postmortem

An incident is resolved when the customer impact has stopped and monitoring is
stable for 30 minutes. A blameless postmortem is due within **5 business days**
for Sev1 and Sev2, and within 10 business days for a recurring Sev3. The
postmortem includes a timeline, contributing factors, what went well, and action
items with owners and due dates.

## HR involvement

People Ops is engaged when an incident involves employee data, workplace safety,
or a conduct concern. HR does not join the technical war room; the IC briefs the
HR business partner privately and records only the fact that HR was engaged.

## After-action review

Action items are tracked in Jira with the `incident-followup` label and reviewed
in the weekly reliability meeting. An action item that slips twice is escalated
to the engineering director.
