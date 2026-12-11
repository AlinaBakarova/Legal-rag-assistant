"""Add structural metadata to index generations and route labels to chat."""

import sqlalchemy as sa
from alembic import op

revision = "0005_hierarchical_index"
down_revision = "0004_chat"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("chunks", sa.Column("parent_key", sa.Integer(), nullable=True))
    op.add_column("chunks", sa.Column("chapter", sa.String(24), nullable=True))
    op.add_column("chunks", sa.Column("article", sa.String(24), nullable=True))
    op.add_column("chunks", sa.Column("structure", sa.JSON(), nullable=True))
    op.add_column("chunks", sa.Column("ranges", sa.JSON(), nullable=True))
    op.create_index("ix_chunks_parent", "chunks", ["generation_id", "parent_key", "ordinal"])
    op.create_index("ix_chunks_chapter", "chunks", ["generation_id", "chapter", "ordinal"])
    op.create_index("ix_chunks_article", "chunks", ["generation_id", "article", "ordinal"])
    op.add_column("chat_messages", sa.Column("route", sa.String(16), nullable=True))
    op.execute(
        "UPDATE chat_messages SET route = 'RESOURCE' "
        "WHERE role = 'assistant' AND status IN ('completed', 'insufficient')"
    )


def downgrade():
    op.drop_column("chat_messages", "route")
    for index in ("ix_chunks_article", "ix_chunks_chapter", "ix_chunks_parent"):
        op.drop_index(index, table_name="chunks")
    for column in ("ranges", "structure", "article", "chapter", "parent_key"):
        op.drop_column("chunks", column)
