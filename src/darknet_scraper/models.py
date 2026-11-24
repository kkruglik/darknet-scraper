"""SQLite schema for the scraped data: shops, their products and reviews.

Values are stored as scraped (prices, ratings and deal counts are raw text):
their exact formats on the site aren't pinned down, so parsing them into
numbers is left to the queries that need it.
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
    __table_args__ = (UniqueConstraint("shop_id", "product_url"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    shop_id: Mapped[str] = mapped_column(ForeignKey("shops.shop_id"), index=True)
    # Relative URL; it holds the item id, so it identifies the product.
    product_url: Mapped[str | None]
    title: Mapped[str | None]
    price: Mapped[str | None]
    rating: Mapped[str | None]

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
    meta_info: Mapped[str | None]
    # Hash of shop_id and every field above. A plain UNIQUE over the columns
    # wouldn't deduplicate: SQLite treats NULLs (anonymous author, no city)
    # as distinct from each other. Raw 20-byte SHA-1, half the size of hex
    # in both the table and its index.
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
