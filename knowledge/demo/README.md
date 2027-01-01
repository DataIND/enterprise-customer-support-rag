# Demo knowledge base

Fictional support documents for two demo tenants. `make seed` uploads each folder to
its tenant through the API (tenant IDs are in `ui/demo.py`).

| Folder | Tenant | Tenant ID |
|---|---|---|
| `acme-cloud/` | Acme Cloud, a SaaS product | `11111111-1111-4111-8111-111111111111` |
| `globex-retail/` | Globex Retail, an online store | `22222222-2222-4222-8222-222222222222` |

The companies, prices and policies are made up. The two tenants share no documents, so
asking Globex about Acme's API limits shows tenant isolation: the assistant abstains.

`eval/golden.json` quotes these files. If you change a document, update the golden rows
that cite it, or the evaluation refuses to run.
