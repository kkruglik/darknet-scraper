import io
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from sqlalchemy import create_engine, func, select, text

from darknet_scraper.db_loader import SchemaChanged, connect, load_all
from darknet_scraper.models import Product, Review, Shop, SourceFile

REVIEW_COLUMNS = ["author", "product", "comment", "city", "meta_info", "shop_id"]
PRODUCT_COLUMNS = ["product_url", "title", "price", "rating", "shop_id", "shop_title", "shop_deals"]
URL_1 = "/shop/item/c77b9df4-e80d-4fa7-9b24-74c18fe46339/?from=sklep"
URL_2 = "/shop/item/cad8dbb6-e01e-40ca-946e-e03a9e0622da/?from=sklep"
PRODUCT = {"product_url": URL_1, "title": "t", "price": "от 3898 руб. / 1.00г", "rating": "4.9"}
META_1 = "1.5 г | 01.06.2025 в 03:23"
META_2 = "2.0 г | 03.10.2026 в 07:05"
META_3 = "0.0 null | 10.06.2023 в 04:55"
REVIEW = {"author": "a", "product": "p", "comment": "c", "city": "M", "meta_info": META_1}


class DbLoaderTests(unittest.TestCase):
    def setUp(self):
        temporary_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_dir.cleanup)
        root = Path(temporary_dir.name)
        self.shops_file = root / "shops.csv"
        self.products_dir = root / "products"
        self.reviews_dir = root / "reviews"
        self.products_dir.mkdir()
        self.reviews_dir.mkdir()
        pd.DataFrame({"shop_id": ["s1", "s2"]}).to_csv(self.shops_file, index=False)
        self.db_path = root / "test.db"
        self.engine = connect(self.db_path)
        self.addCleanup(self.engine.dispose)
        self.enterContext(patch("sys.stdout", new=io.StringIO()))
        self.enterContext(patch("sys.stderr", new=io.StringIO()))

    def write_reviews(self, shop_id, rows):
        path = self.reviews_dir / f"{shop_id}.csv"
        pd.DataFrame(
            [{**r, "shop_id": shop_id} for r in rows], columns=REVIEW_COLUMNS
        ).to_csv(path, index=False)
        return path

    def write_products(self, shop_id, rows, title="Shop", deals="123"):
        path = self.products_dir / f"{shop_id}.csv"
        pd.DataFrame(
            [{**r, "shop_id": shop_id, "shop_title": title, "shop_deals": deals} for r in rows],
            columns=PRODUCT_COLUMNS,
        ).to_csv(path, index=False)
        return path

    def load(self):
        load_all(self.engine, self.shops_file, self.products_dir, self.reviews_dir)

    def count(self, model):
        with self.engine.connect() as conn:
            return conn.execute(select(func.count()).select_from(model)).scalar()

    def test_duplicate_reviews_including_nulls_are_inserted_once(self):
        anonymous = {"author": None, "product": "p", "comment": "ok", "city": None, "meta_info": META_1}
        named = {"author": "a", "product": "p", "comment": "good", "city": "M", "meta_info": META_2}
        self.write_reviews("s1", [anonymous, anonymous, named, named, {**named, "meta_info": META_3}])

        self.load()

        self.assertEqual(self.count(Review), 3)
        with self.engine.connect() as conn:
            authors = conn.execute(select(Review.author).order_by(Review.reviewed_at)).scalars().all()
        self.assertEqual(authors, ["a", None, "a"])

    def test_values_like_na_and_null_stay_text(self):
        self.write_reviews(
            "s1", [{"author": "null", "product": "p", "comment": "NA", "city": "None", "meta_info": META_1}]
        )

        self.load()

        with self.engine.connect() as conn:
            row = conn.execute(select(Review.author, Review.comment, Review.city)).one()
        self.assertEqual(tuple(row), ("null", "NA", "None"))

    def test_second_run_skips_unchanged_files_and_adds_nothing(self):
        self.write_reviews("s1", [REVIEW])
        self.write_products("s1", [PRODUCT])
        self.load()

        with patch("darknet_scraper.db_loader.read_rows") as read_rows:
            self.load()

        read_rows.assert_not_called()
        self.assertEqual((self.count(Review), self.count(Product), self.count(SourceFile)), (1, 1, 2))

    def test_changed_file_adds_only_new_rows(self):
        first = {**REVIEW, "comment": "c1"}
        path = self.write_reviews("s1", [first])
        self.load()

        self.write_reviews("s1", [first, {**first, "comment": "c2"}])
        os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 10))
        self.load()

        self.assertEqual(self.count(Review), 2)

    def test_shop_info_comes_from_products_and_unknown_shops_still_load(self):
        self.write_products("s1", [PRODUCT], title="Best shop", deals="1 234")
        self.write_reviews("s9", [REVIEW])

        self.load()

        with self.engine.connect() as conn:
            shops = {s.shop_id: (s.title, s.deals) for s in conn.execute(select(Shop))}
        self.assertEqual(shops["s1"], ("Best shop", "1 234"))
        self.assertEqual(shops["s2"], (None, None))
        self.assertEqual(shops["s9"], (None, None))
        self.assertEqual(self.count(Review), 1)

    def test_same_product_in_one_shop_is_stored_once(self):
        self.write_products("s1", [PRODUCT, PRODUCT, {**PRODUCT, "product_url": URL_2}])

        self.load()

        self.assertEqual(self.count(Product), 2)

    def test_product_price_id_and_rating_are_parsed(self):
        self.write_products("s1", [PRODUCT, {**PRODUCT, "product_url": URL_2, "price": "от 5000 руб. / 1.00шт"},
                                   {**PRODUCT, "product_url": URL_2.replace("cad8", "aaaa"),
                                    "price": "от 300 руб. / 50.00-"}])

        self.load()

        with self.engine.connect() as conn:
            rows = conn.execute(
                select(Product.product_id, Product.price, Product.currency, Product.price_amount,
                       Product.price_unit, Product.rating).order_by(Product.price)
            ).all()
        self.assertEqual([tuple(r) for r in rows], [
            ("aaaadbb6-e01e-40ca-946e-e03a9e0622da", 300, "RUB", 50.0, None, 4.9),
            ("c77b9df4-e80d-4fa7-9b24-74c18fe46339", 3898, "RUB", 1.0, "г", 4.9),
            ("cad8dbb6-e01e-40ca-946e-e03a9e0622da", 5000, "RUB", 1.0, "шт", 4.9),
        ])

    def test_review_meta_is_parsed(self):
        self.write_reviews("s1", [REVIEW, {**REVIEW, "comment": "c2", "meta_info": META_3},
                                  {**REVIEW, "comment": "c3", "meta_info": "1.0E7 - | 23.10.2025 в 12:34"}])

        self.load()

        with self.engine.connect() as conn:
            rows = conn.execute(
                select(Review.reviewed_at, Review.amount, Review.unit).order_by(Review.reviewed_at)
            ).all()
        self.assertEqual([tuple(r) for r in rows], [
            (datetime(2023, 6, 10, 4, 55), 0.0, None),
            (datetime(2025, 6, 1, 3, 23), 1.5, "г"),
            (datetime(2025, 10, 23, 12, 34), 10_000_000.0, None),
        ])

    def test_unknown_formats_are_stored_as_null_and_reported(self):
        self.write_products("s1", [{**PRODUCT, "price": "договорная", "rating": "n/a"}])
        self.write_reviews("s1", [{**REVIEW, "meta_info": "вчера"}, {**REVIEW, "meta_info": None},
                                  {**REVIEW, "meta_info": "0.5 г | 31.02.2025 в 20:26"}])

        with patch("sys.stdout", new=io.StringIO()) as out:
            self.load()

        with self.engine.connect() as conn:
            product = conn.execute(select(Product.price, Product.currency, Product.rating)).one()
            metas = conn.execute(select(Review.reviewed_at, Review.amount, Review.unit)).all()
        self.assertEqual(tuple(product), (None, None, None))
        # An impossible date loses only the date, not the amount bought.
        self.assertCountEqual([tuple(m) for m in metas], [(None, None, None)] * 2 + [(None, 0.5, "г")])
        self.assertIn("products: 1 files loaded", out.getvalue())
        self.assertIn("3 values in an unknown format", out.getvalue())
        self.assertIn("unparsed s1.csv: meta_info 'вчера'", out.getvalue())

    def test_database_from_old_schema_is_refused(self):
        self.engine.dispose()
        with create_engine(f"sqlite:///{self.db_path}").begin() as conn:
            conn.execute(text("ALTER TABLE reviews ADD COLUMN meta_info VARCHAR"))

        with self.assertRaises(SchemaChanged):
            connect(self.db_path)

    def test_half_written_tmp_files_are_ignored(self):
        (self.reviews_dir / ".s1.csv.tmp").write_text("author,product\nhalf")

        self.load()

        self.assertEqual(self.count(Review), 0)
        self.assertEqual(self.count(SourceFile), 0)


if __name__ == "__main__":
    unittest.main()
