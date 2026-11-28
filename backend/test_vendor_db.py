import tempfile
import unittest
from pathlib import Path

from backend.app.state import VendorCandidate
from backend.app.tools.vendor_db import (
    init_vendor_db,
    search_vendors,
    seed_vendors,
)


class VendorDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory(prefix="vendor-db-test-")
        self.db_path = Path(self.temp_dir.name) / "nested" / "vendors.sqlite"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_initialization_and_seeding_are_idempotent(self) -> None:
        init_vendor_db(self.db_path)
        first_count = seed_vendors(self.db_path)
        second_count = seed_vendors(self.db_path)

        self.assertEqual(first_count, 11)
        self.assertEqual(second_count, first_count)

    def test_sensor_search_filters_quantity_and_certifications(self) -> None:
        results = search_vendors(
            "industrial sensors",
            quantity=50,
            required_certifications=["ISO-9001"],
            db_path=self.db_path,
        )

        self.assertTrue(results)
        self.assertTrue(all(isinstance(vendor, VendorCandidate) for vendor in results))
        self.assertEqual(
            [vendor.vendor_id for vendor in results],
            ["sensor-001", "sensor-002", "sensor-004"],
        )

    def test_ineligible_moq_and_lead_time_are_filtered(self) -> None:
        too_small_quantity = search_vendors(
            "industrial sensors",
            quantity=1,
            db_path=self.db_path,
        )
        impossible_lead_time = search_vendors(
            "industrial sensors",
            quantity=1000,
            max_lead_time_days=1,
            db_path=self.db_path,
        )

        self.assertEqual(too_small_quantity, [])
        self.assertEqual(impossible_lead_time, [])

    def test_nonexistent_category_returns_empty_list(self) -> None:
        results = search_vendors(
            "underwater bakery equipment",
            quantity=1000,
            db_path=self.db_path,
        )

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
