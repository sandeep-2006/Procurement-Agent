import json
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

from backend.app.state import Requisition, VendorCandidate

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "vendors.db"

_SEED_VENDORS: tuple[dict[str, Any], ...] = (
    {
        "vendor_id": "sensor-001",
        "name": "Apex Sensing Technologies",
        "contact_email": "sales@apexsensing.example",
        "region": "North America",
        "categories": ["industrial sensors", "proximity sensors", "automation"],
        "certifications": ["ISO-9001", "IP67", "RoHS"],
        "min_order_quantity": 10,
        "base_unit_price": 215.0,
        "currency": "USD",
        "lead_time_days": 14,
        "reliability_score": 0.97,
        "payment_terms": "Net 30",
    },
    {
        "vendor_id": "sensor-002",
        "name": "Continental Industrial Controls",
        "contact_email": "quotes@continentalcontrols.example",
        "region": "Europe",
        "categories": ["industrial sensors", "pressure sensors", "automation"],
        "certifications": ["ISO-9001", "IP67", "CE"],
        "min_order_quantity": 25,
        "base_unit_price": 198.5,
        "currency": "USD",
        "lead_time_days": 21,
        "reliability_score": 0.94,
        "payment_terms": "Net 45",
    },
    {
        "vendor_id": "sensor-003",
        "name": "Pacific Measurement Group",
        "contact_email": "sales@pacificmeasurement.example",
        "region": "Asia Pacific",
        "categories": ["industrial sensors", "temperature sensors", "automation"],
        "certifications": ["ISO-9001", "IP67", "RoHS"],
        "min_order_quantity": 100,
        "base_unit_price": 176.0,
        "currency": "USD",
        "lead_time_days": 28,
        "reliability_score": 0.95,
        "payment_terms": "Net 30",
    },
    {
        "vendor_id": "sensor-004",
        "name": "Summit Sensor Works",
        "contact_email": "orders@summitsensor.example",
        "region": "North America",
        "categories": ["industrial sensors", "proximity sensors"],
        "certifications": ["ISO-9001", "RoHS"],
        "min_order_quantity": 50,
        "base_unit_price": 229.0,
        "currency": "USD",
        "lead_time_days": 10,
        "reliability_score": 0.90,
        "payment_terms": "Net 30",
    },
    {
        "vendor_id": "electronics-001",
        "name": "Embedded Edge Components",
        "contact_email": "sales@embeddededge.example",
        "region": "North America",
        "categories": ["electronics", "embedded hardware", "microcontrollers"],
        "certifications": ["ISO-9001", "RoHS"],
        "min_order_quantity": 20,
        "base_unit_price": 42.0,
        "currency": "USD",
        "lead_time_days": 12,
        "reliability_score": 0.93,
        "payment_terms": "Net 30",
    },
    {
        "vendor_id": "electronics-002",
        "name": "EuroCircuit Supply",
        "contact_email": "procurement@eurocircuit.example",
        "region": "Europe",
        "categories": ["electronics", "printed circuit boards", "embedded hardware"],
        "certifications": ["ISO-9001", "CE", "RoHS"],
        "min_order_quantity": 100,
        "base_unit_price": 18.75,
        "currency": "USD",
        "lead_time_days": 18,
        "reliability_score": 0.91,
        "payment_terms": "Net 45",
    },
    {
        "vendor_id": "electronics-003",
        "name": "Vector Embedded Systems",
        "contact_email": "sales@vectorembedded.example",
        "region": "Asia Pacific",
        "categories": ["embedded hardware", "electronics", "development boards"],
        "certifications": ["ISO-9001", "RoHS", "CE"],
        "min_order_quantity": 5,
        "base_unit_price": 89.0,
        "currency": "USD",
        "lead_time_days": 9,
        "reliability_score": 0.88,
        "payment_terms": "Prepaid",
    },
    {
        "vendor_id": "packaging-001",
        "name": "Evergreen Protective Packaging",
        "contact_email": "quotes@evergreenpackaging.example",
        "region": "North America",
        "categories": ["packaging materials", "protective packaging", "corrugated boxes"],
        "certifications": ["ISO-9001", "FSC"],
        "min_order_quantity": 500,
        "base_unit_price": 2.4,
        "currency": "USD",
        "lead_time_days": 7,
        "reliability_score": 0.96,
        "payment_terms": "Net 30",
    },
    {
        "vendor_id": "packaging-002",
        "name": "Global Transit Materials",
        "contact_email": "sales@globaltransitmaterials.example",
        "region": "Europe",
        "categories": ["packaging materials", "pallets", "shipping supplies"],
        "certifications": ["ISO-9001", "FSC"],
        "min_order_quantity": 100,
        "base_unit_price": 8.6,
        "currency": "USD",
        "lead_time_days": 16,
        "reliability_score": 0.89,
        "payment_terms": "Net 45",
    },
    {
        "vendor_id": "it-001",
        "name": "Northstar IT Hardware",
        "contact_email": "orders@northstarit.example",
        "region": "North America",
        "categories": ["IT hardware", "network switches", "servers"],
        "certifications": ["ISO-9001", "Energy Star"],
        "min_order_quantity": 1,
        "base_unit_price": 780.0,
        "currency": "USD",
        "lead_time_days": 5,
        "reliability_score": 0.98,
        "payment_terms": "Net 30",
    },
    {
        "vendor_id": "it-002",
        "name": "Enterprise Compute Partners",
        "contact_email": "sales@enterprisecompute.example",
        "region": "Europe",
        "categories": ["IT hardware", "workstations", "servers"],
        "certifications": ["ISO-9001", "Energy Star", "EPEAT"],
        "min_order_quantity": 2,
        "base_unit_price": 1240.0,
        "currency": "USD",
        "lead_time_days": 11,
        "reliability_score": 0.92,
        "payment_terms": "Net 60",
    },
)


def _ensure_parent_directory(db_path: str | Path) -> Path:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def init_vendor_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    path = _ensure_parent_directory(db_path)
    connection = sqlite3.connect(path)
    try:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS vendors (
                    vendor_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    contact_email TEXT NOT NULL,
                    region TEXT NOT NULL,
                    categories TEXT NOT NULL,
                    certifications TEXT NOT NULL,
                    min_order_quantity INTEGER NOT NULL,
                    base_unit_price REAL NOT NULL,
                    currency TEXT NOT NULL,
                    lead_time_days INTEGER NOT NULL,
                    reliability_score REAL NOT NULL
                        CHECK (reliability_score >= 0.0 AND reliability_score <= 1.0),
                    payment_terms TEXT NOT NULL
                )
                """
            )
    finally:
        connection.close()


def seed_vendors(db_path: str | Path = DEFAULT_DB_PATH) -> int:
    init_vendor_db(db_path)
    path = Path(db_path)
    connection = sqlite3.connect(path)
    try:
        with connection:
            connection.executemany(
                """
                INSERT OR IGNORE INTO vendors (
                    vendor_id, name, contact_email, region, categories,
                    certifications, min_order_quantity, base_unit_price,
                    currency, lead_time_days, reliability_score, payment_terms
                ) VALUES (
                    :vendor_id, :name, :contact_email, :region, :categories,
                    :certifications, :min_order_quantity, :base_unit_price,
                    :currency, :lead_time_days, :reliability_score, :payment_terms
                )
                """,
                [
                    {
                        **vendor,
                        "categories": json.dumps(vendor["categories"]),
                        "certifications": json.dumps(vendor["certifications"]),
                    }
                    for vendor in _SEED_VENDORS
                ],
            )
            total = connection.execute(
                "SELECT COUNT(*) FROM vendors"
            ).fetchone()[0]
        return int(total)
    finally:
        connection.close()


def _vendor_from_row(row: sqlite3.Row) -> VendorCandidate:
    certifications = json.loads(row["certifications"])
    macro_risk_notes = [f"Region: {row['region']}"]
    if certifications:
        macro_risk_notes.append(
            f"Certifications: {', '.join(certifications)}"
        )

    return VendorCandidate(
        vendor_id=row["vendor_id"],
        vendor_name=row["name"],
        contact_email=row["contact_email"],
        estimated_lead_time_days=row["lead_time_days"],
        moq=row["min_order_quantity"],
        historical_reliability_score=row["reliability_score"],
        macro_risk_notes=macro_risk_notes,
    )


def search_vendors(
    item_query: str,
    quantity: float | int,
    required_certifications: list[str] | None = None,
    max_lead_time_days: int | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[VendorCandidate]:
    init_vendor_db(db_path)
    path = Path(db_path)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        count = connection.execute("SELECT COUNT(*) FROM vendors").fetchone()[0]
    finally:
        connection.close()

    if count == 0:
        seed_vendors(path)

    query = item_query.strip().casefold()
    required = {
        certification.strip().casefold()
        for certification in (required_certifications or [])
    }

    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT vendor_id, name, contact_email, region, categories,
                   certifications, min_order_quantity, base_unit_price,
                   currency, lead_time_days, reliability_score, payment_terms
            FROM vendors
            WHERE min_order_quantity <= ?
              AND (? IS NULL OR lead_time_days <= ?)
            """,
            (quantity, max_lead_time_days, max_lead_time_days),
        ).fetchall()
    finally:
        connection.close()

    matches: list[tuple[sqlite3.Row, list[str]]] = []
    for row in rows:
        categories = json.loads(row["categories"])
        certifications = json.loads(row["certifications"])
        if query and not any(
            query in text.casefold()
            for text in [row["name"], *categories]
        ):
            continue
        held_certifications = {cert.casefold() for cert in certifications}
        if not required.issubset(held_certifications):
            continue
        matches.append((row, certifications))

    matches.sort(
        key=lambda item: (
            -item[0]["reliability_score"],
            item[0]["base_unit_price"],
            item[0]["vendor_id"],
        )
    )
    return [_vendor_from_row(row) for row, _ in matches]


def find_vendors_for_requisition(
    requisition: Requisition,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[VendorCandidate]:
    deadline = requisition.delivery_deadline
    max_lead_time_days = max((deadline.date() - date.today()).days, 0)
    return search_vendors(
        item_query=requisition.item_name,
        quantity=requisition.quantity,
        required_certifications=requisition.compliance_or_quality_reqs,
        max_lead_time_days=max_lead_time_days,
        db_path=db_path,
    )

