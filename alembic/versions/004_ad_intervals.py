"""Add ad_intervals table (audio-level advertisement detector).

Revision ID: 004
Revises: 003
Create Date: 2026-12-17

Stores ``[start, end)`` advertisement spans produced by the optional
``detect_ads`` pipeline step. Empty when ad detection is disabled.
"""

from alembic import op
import sqlalchemy as sa

revision = "004"
down_revision = "003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "ad_intervals",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("episode_id", sa.Integer(), nullable=False),
        sa.Column("start_seconds", sa.Float(), nullable=False),
        sa.Column("end_seconds", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(["episode_id"], ["episodes.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("idx_ad_intervals_episode", "ad_intervals", ["episode_id"])


def downgrade() -> None:
    op.drop_index("idx_ad_intervals_episode", table_name="ad_intervals")
    op.drop_table("ad_intervals")
