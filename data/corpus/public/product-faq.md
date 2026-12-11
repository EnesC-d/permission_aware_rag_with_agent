---
title: Northwind Product FAQ
department: public
acl: [public]
owner: product
---

# Northwind Product FAQ

Northwind is Acme's workflow automation platform. This FAQ answers the questions
customers and new employees ask most often.

## What does Northwind do?

Northwind connects business systems, listens for events, and runs deterministic
workflows with human approval steps. Typical uses are invoice routing, customer
onboarding, incident ticketing, and compliance evidence collection.

## Editions and limits

| Edition | Workflows | Runs per month | Support |
|---|---|---|---|
| Starter | 10 | 10,000 | P3/P4 only |
| Growth | 100 | 250,000 | P2–P4 |
| Enterprise | Unlimited | Contracted | P1–P4, named CSM |

Enterprise contracts include a 99.95% monthly uptime commitment. Starter and
Growth are best-effort with a 99.5% target. The public status page reports
90-day availability.

## How does pricing work?

Pricing is per active workflow plus a monthly run allowance. Overage is billed
at **$0.002 per run**. Annual commitments receive a 15% discount. Nonprofits
receive 20% off the Growth edition.

## Integrations

Northwind ships connectors for Slack, Jira, Salesforce, HubSpot, Zendesk,
ServiceNow, PostgreSQL, and generic webhooks. The connector catalogue lists
authentication methods and rate limits. Custom connectors use the Connector SDK
and must pass the partner review before listing.

## Data residency

Customers choose **US (us-east-1)** or **EU (eu-west-1)** at provisioning time.
Data does not leave the chosen region, including backups. Cross-region disaster
recovery copies are encrypted and stored in the paired region only for
Enterprise customers who opt in.

## Security and compliance

Northwind is SOC 2 Type II certified and GDPR compliant. Penetration tests are
performed annually by an external firm. Enterprise customers can request the
latest summary report under NDA. Customer data is encrypted at rest with AES-256
and in transit with TLS 1.2 or newer.

## What happens during an outage?

The status page is updated within 30 minutes of a confirmed customer-impacting
incident. Customers on Enterprise receive proactive email updates. Post-incident
reports are available within five business days for P1 incidents.

## Can I export my data?

Yes. Admins can export workflows, run history, and configuration as JSON or CSV
from Settings → Data Export. Exports are available for 30 days by download link.
Deleted workspaces are retained for 30 days and then permanently erased.

## Roadmap

The public roadmap is published quarterly. Upcoming work includes a visual
debugger, deeper Salesforce sync, and region-pinned webhooks. Dates are estimates,
not commitments.
