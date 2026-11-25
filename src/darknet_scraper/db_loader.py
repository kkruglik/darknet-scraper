"""Load the scraped CSVs into an SQLite database without duplicates.

Safe to re-run after every sync: a CSV already loaded is skipped while its
size and mtime are unchanged, and every insert ignores rows that are already
there (reviews by a hash of all their fields, products by shop and URL),
which also drops the ~1% duplicate reviews the scraper picks up when new
reviews shift the pages mid-scrape.

Prices, product ids and review meta lines are parsed into typed columns; a
value in an unknown format is stored as NULL and reported in the summary.
"""

import argparse
import hashlib
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from sqlalchemy import Engine, create_engine, event, func, insert, inspect, select, text
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from tqdm import tqdm

from darknet_scraper.models import Base, Product, Review, Shop, SourceFile

REVIEW_FIELDS = ["author", "product", "comment", "city", "meta_info"]

# "от 10000 руб. / 1.00г": price, currency, quantity and unit it buys.
PRICE_RE = re.compile(r"от (\d+) (\S+) / (\d+(?:\.\d+)?)(\D.*)")
# "/shop/item/c77b9df4-e80d-4fa7-9b24-74c18fe46339/?from=sklep"
PRODUCT_ID_RE = re.compile(r"/shop/item/([0-9a-f-]{36})/.*")
# "1.5 г | 01.06.2025 в 03:23": amount and unit bought, date, time. Huge
# amounts come in scientific notation ("1.0E7 -"), which float() reads.
META_RE = re.compile(r"(\d+(?:\.\d+)?(?:E\d+)?) (\S+) \| (\d\d\.\d\d\.\d{4}) в (\d\d:\d\d)")
CURRENCIES = {"руб.": "RUB"}
# The site shows these where the listing has no unit.
NO_UNIT = {"null", "-"}
MAX_EXAMPLES = 5


def parse_price(text: str | None) -> dict | None:
    m = PRICE_RE.fullmatch(text or "")
    if not m:
        return None
    price, currency, amount, unit = m.groups()
    return {
        "price": int(price),
        "currency": CURRENCIES.get(currency, currency),
        "price_amount": float(amount),
        "price_unit": None if unit in NO_UNIT else unit,
    }


def parse_product_id(url: str | None) -> str | None:
    m = PRODUCT_ID_RE.fullmatch(url or "")
    return m.group(1) if m else None


def parse_rating(text: str | None) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def parse_meta(text: str | None) -> dict | None:
    m = META_RE.fullmatch(text or "")
    if not m:
        return None
    amount, unit, date, time = m.groups()
    try:
        reviewed_at = datetime.strptime(f"{date} {time}", "%d.%m.%Y %H:%M")
    except ValueError:
        # The site shows a few impossible dates (31.02, 31.11); the amount
        # bought is still good, so only the date is left NULL.
        reviewed_at = None
    return {
        "reviewed_at": reviewed_at,
        "amount": float(amount),
        "unit": None if unit in NO_UNIT else unit,
    }


class SchemaChanged(RuntimeError):
    pass


def check_schema(engine: Engine, db_path: Path) -> None:
    """create_all only adds missing tables, so an existing database made by an
    older version of the models would fail on the first insert."""
    existing = inspect(engine)
    for table in Base.metadata.sorted_tables:
        if not existing.has_table(table.name):
            continue
        columns = {c["name"] for c in existing.get_columns(table.name)}
        if columns != set(table.columns.keys()):
            raise SchemaChanged(
                f"database schema changed (table {table.name}): delete {db_path} "
                f"and run make db again"
            )


def connect(db_path: Path) -> Engine:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path}")

    @event.listens_for(engine, "connect")
    def _pragmas(dbapi_connection, _record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    check_schema(engine, db_path)
    Base.metadata.create_all(engine)
    return engine


def review_key(shop_id: str, row: dict) -> bytes:
    """Hash of the raw scraped fields, including the unparsed meta line."""
    # \x00 stands in for NULL so a missing value and an empty one never hash alike.
    parts = [shop_id] + ["\x00" if row[f] is None else row[f] for f in REVIEW_FIELDS]
    return hashlib.sha1("\x1f".join(parts).encode()).digest()


def read_rows(path: Path) -> list[dict]:
    # Only empty fields are missing values: pandas' default would also turn
    # a review that just says "NA" or "null" into NULL.
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    except pd.errors.EmptyDataError:
        return []
    return df.astype(object).where(df.notna(), None).to_dict("records")


def is_loaded(conn, key: str, path: Path) -> bool:
    stat = path.stat()
    known = conn.execute(
        select(SourceFile.size, SourceFile.mtime).where(SourceFile.path == key)
    ).first()
    return known is not None and known.size == stat.st_size and known.mtime == stat.st_mtime


def mark_loaded(conn, key: str, path: Path, rows: int) -> None:
    stat = path.stat()
    values = {
        "path": key,
        "size": stat.st_size,
        "mtime": stat.st_mtime,
        "rows": rows,
        "loaded_at": datetime.now(),
    }
    stmt = sqlite_insert(SourceFile).values(values)
    conn.execute(
        stmt.on_conflict_do_update(index_elements=["path"], set_={k: stmt.excluded[k] for k in values})
    )


def ensure_shop(conn, shop_id: str, title: str | None = None, deals: str | None = None) -> None:
    """Create the shop if missing; fill title/deals without erasing known ones."""
    stmt = sqlite_insert(Shop).values(shop_id=shop_id, title=title, deals=deals)
    conn.execute(
        stmt.on_conflict_do_update(
            index_elements=["shop_id"],
            set_={
                "title": func.coalesce(stmt.excluded.title, Shop.title),
                "deals": func.coalesce(stmt.excluded.deals, Shop.deals),
            },
        )
    )


def insert_ignoring_duplicates(conn, model, rows: list[dict]) -> int:
    """Insert rows, skipping ones that hit a unique constraint; returns rows added."""
    if not rows:
        return 0
    before = conn.execute(text("SELECT total_changes()")).scalar()
    conn.execute(insert(model).prefix_with("OR IGNORE"), rows)
    return conn.execute(text("SELECT total_changes()")).scalar() - before


NO_PRICE = dict.fromkeys(["price", "currency", "price_amount", "price_unit"])
NO_META = dict.fromkeys(["reviewed_at", "amount", "unit"])


def load_products(conn, path: Path) -> tuple[int, int, list[str]]:
    """Returns (rows read, rows inserted, raw values that didn't parse)."""
    rows = read_rows(path)
    shop_id = path.stem
    first = rows[0] if rows else {}
    ensure_shop(conn, shop_id, first.get("shop_title"), first.get("shop_deals"))
    products, unparsed = [], []
    for row in rows:
        price = parse_price(row.get("price"))
        product_id = parse_product_id(row.get("product_url"))
        rating = parse_rating(row.get("rating"))
        if price is None and row.get("price") is not None:
            unparsed.append(f"price {row['price']!r}")
        if product_id is None:
            # Also means no dedup on re-load: NULLs never collide in UNIQUE.
            unparsed.append(f"product_url {row.get('product_url')!r}")
        if rating is None and row.get("rating") is not None:
            unparsed.append(f"rating {row['rating']!r}")
        products.append(
            {
                "shop_id": shop_id,
                "product_id": product_id,
                "title": row.get("title"),
                **(price or NO_PRICE),
                "rating": rating,
            }
        )
    return len(rows), insert_ignoring_duplicates(conn, Product, products), unparsed


def load_reviews(conn, path: Path) -> tuple[int, int, list[str]]:
    """Returns (rows read, rows inserted, raw values that didn't parse)."""
    rows = read_rows(path)
    shop_id = path.stem
    ensure_shop(conn, shop_id)
    reviews, unparsed = [], []
    for row in rows:
        raw = {f: row.get(f) for f in REVIEW_FIELDS}
        meta = parse_meta(raw["meta_info"])
        if meta is None or meta["reviewed_at"] is None:
            unparsed.append(f"meta_info {raw['meta_info']!r}")
        reviews.append(
            {
                "shop_id": shop_id,
                "author": raw["author"],
                "product": raw["product"],
                "comment": raw["comment"],
                "city": raw["city"],
                **(meta or NO_META),
                "review_key": review_key(shop_id, raw),
            }
        )
    return len(rows), insert_ignoring_duplicates(conn, Review, reviews), unparsed


def load_dir(engine: Engine, kind: str, directory: Path, load_file) -> dict:
    """Load every CSV in a directory, one transaction per file."""
    stats = {"loaded": 0, "skipped": 0, "rows": 0, "inserted": 0, "unparsed": 0, "examples": []}
    # *.csv leaves out the scraper's half-written .<name>.csv.tmp files.
    files = sorted(directory.glob("*.csv")) if directory.exists() else []
    for path in tqdm(files, desc=f"{kind} files", unit="file"):
        key = f"{kind}/{path.name}"
        with engine.begin() as conn:
            if is_loaded(conn, key, path):
                stats["skipped"] += 1
                continue
            rows, inserted, unparsed = load_file(conn, path)
            # Same transaction: a crash mid-file never marks it loaded.
            mark_loaded(conn, key, path, rows)
        stats["loaded"] += 1
        stats["rows"] += rows
        stats["inserted"] += inserted
        stats["unparsed"] += len(unparsed)
        room = MAX_EXAMPLES - len(stats["examples"])
        stats["examples"] += [f"{path.name}: {u}" for u in unparsed[:room]]
    return stats


def load_shop_list(engine: Engine, shops_file: Path) -> int:
    if not shops_file.exists():
        return 0
    shop_ids = pd.read_csv(shops_file, dtype=str)["shop_id"].dropna().unique()
    with engine.begin() as conn:
        return insert_ignoring_duplicates(conn, Shop, [{"shop_id": s} for s in shop_ids])


def load_all(engine: Engine, shops_file: Path, products_dir: Path, reviews_dir: Path) -> None:
    new_shops = load_shop_list(engine, shops_file)
    print(f"shops from {shops_file.name}: {new_shops} new")
    for kind, directory, load_file in (
        ("products", products_dir, load_products),
        ("reviews", reviews_dir, load_reviews),
    ):
        s = load_dir(engine, kind, directory, load_file)
        print(
            f"{kind}: {s['loaded']} files loaded, {s['skipped']} unchanged and skipped; "
            f"{s['rows']} rows read, {s['inserted']} inserted, "
            f"{s['rows'] - s['inserted']} duplicates or already loaded; "
            f"{s['unparsed']} values in an unknown format stored as NULL"
        )
        for example in s["examples"]:
            print(f"  unparsed {example}")
    with engine.connect() as conn:
        for model in (Shop, Product, Review):
            total = conn.execute(select(func.count()).select_from(model)).scalar()
            print(f"total {model.__tablename__}: {total}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("./config.yaml"))
    parser.add_argument("--db", type=Path, default=Path("data/darknet.db"))
    args = parser.parse_args()

    # Same path resolution as darknet_scraper.main(): relative to the config.
    repo_root = args.config.resolve().parent

    def resolve(p: str | Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else (repo_root / p).resolve()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    try:
        engine = connect(resolve(args.db))
    except SchemaChanged as exc:
        raise SystemExit(str(exc))
    load_all(
        engine,
        resolve(config["scrape_reviews"]["input_file"]),
        resolve(config["scrape_products"]["output_dir"]),
        resolve(config["scrape_reviews"]["output_dir"]),
    )


if __name__ == "__main__":
    main()
