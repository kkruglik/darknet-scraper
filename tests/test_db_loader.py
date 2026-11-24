import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from sqlalchemy import func, select

from darknet_scraper.db_loader import connect, load_all
from darknet_scraper.models import Product, Review, Shop, SourceFile

REVIEW_COLUMNS = ["author", "product", "comment", "city", "meta_info", "shop_id"]
PRODUCT_COLUMNS = ["product_url", "title", "price", "rating", "shop_id", "shop_title", "shop_deals"]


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
        self.engine = connect(root / "test.db")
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
        anonymous = {"author": None, "product": "p", "comment": "ok", "city": None, "meta_info": "d1"}
        named = {"author": "a", "product": "p", "comment": "good", "city": "M", "meta_info": "d2"}
        self.write_reviews("s1", [anonymous, anonymous, named, named, {**named, "meta_info": "d3"}])

        self.load()

        self.assertEqual(self.count(Review), 3)
        with self.engine.connect() as conn:
            authors = conn.execute(select(Review.author).order_by(Review.meta_info)).scalars().all()
        self.assertEqual(authors, [None, "a", "a"])

    def test_values_like_na_and_null_stay_text(self):
        self.write_reviews(
            "s1", [{"author": "null", "product": "p", "comment": "NA", "city": "None", "meta_info": "d"}]
        )

        self.load()

        with self.engine.connect() as conn:
            row = conn.execute(select(Review.author, Review.comment, Review.city)).one()
        self.assertEqual(tuple(row), ("null", "NA", "None"))

    def test_second_run_skips_unchanged_files_and_adds_nothing(self):
        self.write_reviews("s1", [{"author": "a", "product": "p", "comment": "c", "city": "M", "meta_info": "d"}])
        self.write_products("s1", [{"product_url": "/shop/item/1/", "title": "t", "price": "1", "rating": "5"}])
        self.load()

        with patch("darknet_scraper.db_loader.read_rows") as read_rows:
            self.load()

        read_rows.assert_not_called()
        self.assertEqual((self.count(Review), self.count(Product), self.count(SourceFile)), (1, 1, 2))

    def test_changed_file_adds_only_new_rows(self):
        first = {"author": "a", "product": "p", "comment": "c1", "city": "M", "meta_info": "d1"}
        path = self.write_reviews("s1", [first])
        self.load()

        self.write_reviews("s1", [first, {**first, "comment": "c2"}])
        os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 10))
        self.load()

        self.assertEqual(self.count(Review), 2)

    def test_shop_info_comes_from_products_and_unknown_shops_still_load(self):
        self.write_products("s1", [{"product_url": "/shop/item/1/", "title": "t", "price": "1", "rating": "5"}],
                            title="Best shop", deals="1 234")
        self.write_reviews("s9", [{"author": "a", "product": "p", "comment": "c", "city": "M", "meta_info": "d"}])

        self.load()

        with self.engine.connect() as conn:
            shops = {s.shop_id: (s.title, s.deals) for s in conn.execute(select(Shop))}
        self.assertEqual(shops["s1"], ("Best shop", "1 234"))
        self.assertEqual(shops["s2"], (None, None))
        self.assertEqual(shops["s9"], (None, None))
        self.assertEqual(self.count(Review), 1)

    def test_same_product_url_in_one_shop_is_stored_once(self):
        product = {"product_url": "/shop/item/1/", "title": "t", "price": "1", "rating": "5"}
        self.write_products("s1", [product, product, {**product, "product_url": "/shop/item/2/"}])

        self.load()

        self.assertEqual(self.count(Product), 2)

    def test_half_written_tmp_files_are_ignored(self):
        (self.reviews_dir / ".s1.csv.tmp").write_text("author,product\nhalf")

        self.load()

        self.assertEqual(self.count(Review), 0)
        self.assertEqual(self.count(SourceFile), 0)


if __name__ == "__main__":
    unittest.main()
