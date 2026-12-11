---
title: Information Security Policy
department: public
acl: [public]
owner: security
---

# Information Security Policy

This policy applies to every employee, contractor, and vendor with access to
Acme systems. Security questions go to `security@acme.example` or `#security`.

## Passwords and MFA

Use the Acme password manager to generate and store credentials. Passwords must
be at least **16 characters** and unique per service. Multi-factor
authentication is mandatory for Google Workspace, GitHub, AWS, and the HR
portal. Hardware security keys are required for production AWS access.

## Devices

Laptops must have full-disk encryption enabled, the corporate endpoint agent
installed, and automatic screen lock after **5 minutes**. Personal devices may
access email and Slack only through the managed mobile profile. Do not install
unapproved browser extensions on a work laptop.

## Data classification

Acme uses four classifications:

- **Public** — approved for external distribution, such as the marketing site.
- **Internal** — all employees, such as this handbook.
- **Confidential** — named teams or roles, such as customer contracts.
- **Restricted** — HR records, compensation, credentials, and incident evidence.

Restricted data must never be copied into chat, tickets, or third-party tools.
Access is granted by role and reviewed quarterly.

## Phishing and incidents

Report suspicious email with the Report Phishing button. Do not forward the
message. If you clicked a link or entered credentials, call the Security hotline
immediately; there is no penalty for reporting a mistake quickly. Confirmed
account compromise is a **Sev1** security incident.

## Clean desk and screen locking

Lock your screen whenever you leave your desk, even for a minute. Clear paper
and whiteboards that contain confidential information at the end of the day.
Visitor badges must be worn visibly in the office.

## Software and vendors

New SaaS tools require a security review before use. Submit the vendor request
form with the data types involved. Tools that process Restricted data require a
DPA and an architecture review. Shadow IT is a policy violation.

## Access reviews

Managers review team access every quarter. Access that is no longer needed must
be removed within **five business days** of a role change or departure. IT runs
an automated report and follows up on exceptions.

## Reporting a vulnerability

Do not test production systems without written authorization. Report suspected
vulnerabilities to `security@acme.example`. The security team acknowledges
reports within one business day and pays bounties for qualifying findings.
