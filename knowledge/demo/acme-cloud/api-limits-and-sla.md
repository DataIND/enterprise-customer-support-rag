# Acme Cloud: API Rate Limits and Service Levels

## Rate limits

API requests are limited per workspace:

| Plan | Requests per minute | Burst |
|---|---|---|
| Starter | 60 | 10 |
| Pro | 600 | 100 |
| Enterprise | 3,000 (can be raised by contract) | 500 |

When you exceed the limit, the API returns HTTP **429 Too Many Requests** with a
`Retry-After` header that says how many seconds to wait. Clients should back off
exponentially and retry after that time.

Bulk endpoints count each item in the batch as one request.

## Uptime commitment (SLA)

- **Pro**: 99.9% monthly uptime.
- **Enterprise**: 99.95% monthly uptime.
- **Starter**: no uptime commitment.

If monthly uptime falls below the commitment, Enterprise customers can claim service
credits: 10% of the monthly fee below 99.95%, and 25% below 99.0%. Claims must be made
within 30 days of the end of the affected month.

Live status and incident history are published on the Acme Cloud status page.

## Support hours

Starter has community support only. Pro customers get email support from Monday to
Friday, 8:00 to 20:00 UTC, with a first response within one business day. Enterprise
customers get 24/7 support with a one-hour first response for critical incidents.
