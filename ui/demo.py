"""Demo tenants shared by the Streamlit app and the seed script.

The UUIDs are fixed so that ``make seed`` and the UI's tenant picker agree.
"""

from dataclasses import dataclass
from pathlib import Path

DEMO_DOCS_DIR = Path(__file__).resolve().parents[1] / "knowledge" / "demo"


@dataclass(frozen=True)
class DemoTenant:
    name: str
    tenant_id: str
    folder: str
    sample_questions: tuple[str, ...]


DEMO_TENANTS: tuple[DemoTenant, ...] = (
    DemoTenant(
        name="Acme Cloud (SaaS)",
        tenant_id="11111111-1111-4111-8111-111111111111",
        folder="acme-cloud",
        sample_questions=(
            "How long do refunds take after I cancel?",
            "What is the API rate limit on the Pro plan?",
            "How do I reset two-factor authentication?",
            "Do you ship physical products to Canada?",
        ),
    ),
    DemoTenant(
        name="Globex Retail (e-commerce)",
        tenant_id="22222222-2222-4222-8222-222222222222",
        folder="globex-retail",
        sample_questions=(
            "How many days do I have to return an item?",
            "How long is the warranty on electronics?",
            "How can I track my order?",
            "What is the API rate limit on the Pro plan?",
        ),
    ),
)


def tenant_by_id(tenant_id: str) -> DemoTenant | None:
    return next((t for t in DEMO_TENANTS if t.tenant_id == tenant_id), None)
