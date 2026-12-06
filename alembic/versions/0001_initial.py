"""initial schema — documents, chunks, entities, regulations, jobs, rbi index

Revision ID: 0001_initial
Revises:
Create Date: 2026-06-11

Creates the full relational schema from the SQLAlchemy ORM metadata. Using
metadata.create_all keeps the migration perfectly in sync with app/models.py
for the initial bootstrap; subsequent revisions should use explicit ops.
"""
from alembic import op
import sqlalchemy as sa  # noqa: F401

from app.models import Base

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)


def downgrade() -> None:
    bind = op.get_bind()
    Base.metadata.drop_all(bind=bind)
