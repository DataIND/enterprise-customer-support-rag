# Acme Cloud: Integrations and Webhooks

## Built-in integrations

Acme Cloud connects to Slack, Microsoft Teams, Jira and GitHub. Admins turn integrations on
from **Settings → Integrations**. The Starter plan includes two integrations; Pro and
Enterprise include all of them.

## Webhooks

Webhooks send an HTTP POST to your endpoint when something changes in your workspace, such
as a project being created or a task being completed. You can register up to 20 webhook
endpoints per workspace.

Every request carries an `X-Acme-Signature` header: an HMAC-SHA256 of the request body
signed with your webhook secret. Verify it before trusting the payload.

Your endpoint must answer with a 2xx status within 10 seconds. Failed deliveries are
retried with exponential backoff for up to 24 hours. After 50 consecutive failures the
webhook is disabled and the workspace admins are emailed.

## Zapier and custom apps

A Zapier app covers the most common automations without code. For anything else, build a
custom app with the REST API and an API key from **Settings → API keys**.
