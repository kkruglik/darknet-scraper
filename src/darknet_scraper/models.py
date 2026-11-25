"""SQLite schema for the scraped data: shops, their products and reviews.

Prices, product ids and review dates/amounts are parsed out of the scraped
text by db_loader; a value that doesn't match the known format is stored as
NULL rather than guessed. Shop deal counts stay raw text ("1000+").
"""

from datetime import datetime

from sqlalchemy import ForeignKey, LargeBinary, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Shop(Base):
    __tablename__ = "shops"

    shop_id: Mapped[str] = mapped_column(String, primary_key=True)
    # From the shop's product pages; NULL until its product CSV is loaded.
    title: Mapped[str | None]
    deals: Mapped[str | None]

    products: Mapped[list["Product"]] = relationship(back_populates="shop")
    reviews: Mapped[list["Review"]] = relationship(back_populates="shop")


class Product(Base):
    __tablename__ = "products"
    __table_args__ = (UniqueConstraint("shop_id", "product_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    shop_id: Mapped[str] = mapped_column(ForeignKey("shops.shop_id"), index=True)
    # The item uuid from the product link /shop/item/<uuid>/?from=sklep.
    product_id: Mapped[str | None]
    title: Mapped[str | None]
    # From "от 10000 руб. / 1.00г": the cheapest option's price ("от" = from),
    # its currency, and the quantity that price buys (1.00 + "г").
    price: Mapped[int | None]
    currency: Mapped[str | None]
    price_amount: Mapped[float | None]
    price_unit: Mapped[str | None]
    rating: Mapped[float | None]

    shop: Mapped[Shop] = relationship(back_populates="products")


class Review(Base):
    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(primary_key=True)
    shop_id: Mapped[str] = mapped_column(ForeignKey("shops.shop_id"), index=True)
    author: Mapped[str | None]
    # The product's name as shown on the review; reviews link no product URL,
    # so there's no reliable foreign key to products.
    product: Mapped[str | None]
    comment: Mapped[str | None]
    city: Mapped[str | None]
    # From the scraped meta line "1.5 г | 01.06.2025 в 03:23": when the
    # review was posted and how much was bought (1.5 + "г").
    reviewed_at: Mapped[datetime | None]
    amount: Mapped[float | None]
    unit: Mapped[str | None]
    # Hash of shop_id and the raw scraped fields (author, product, comment,
    # city, meta line). A plain UNIQUE over the columns wouldn't deduplicate:
    # SQLite treats NULLs (anonymous author, no city) as distinct from each
    # other. Raw 20-byte SHA-1, half the size of hex in both the table and
    # its index.
    review_key: Mapped[bytes] = mapped_column(LargeBinary(20), unique=True)

    shop: Mapped[Shop] = relationship(back_populates="reviews")


class SourceFile(Base):
    """A CSV already loaded; skipped next time while its size and mtime match."""

    __tablename__ = "source_files"

    path: Mapped[str] = mapped_column(String, primary_key=True)
    size: Mapped[int]
    mtime: Mapped[float]
    rows: Mapped[int]
    loaded_at: Mapped[datetime]
