import hashlib
import json
import logging
import time
from importlib.metadata import version
from itertools import islice
from uuid import uuid4

import numpy as np
from sqlalchemy import delete, func, select, text, update

from legal_workspace.jobs.queue import Claim
from legal_workspace.persistence.models import Chunk, Document, IndexGeneration, Job, SourceSpan
from legal_workspace.retrieval.chunking import CHUNKING_VERSION, chunk_document, normalize
from legal_workspace.retrieval.embeddings import SearchError, get_embedder
from legal_workspace.retrieval.evidence import (
    ARTICLE_REFERENCE,
    evidence_priority,
    matches_money,
    query_terms,
    structural_only,
)

AVAILABLE = ("ready", "needs_review")
logger = logging.getLogger(__name__)


class SearchService:
    def __init__(self, database, embedder=None):
        self.db = database
        self._embedder = embedder

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = get_embedder(
                self.db.settings.data_dir, self.db.settings.embedding_threads
            )
        return self._embedder

    @property
    def fingerprint(self):
        config = {
            "embedding": self.embedder.identity,
            "dimension": self.embedder.dimension,
            "chunking": CHUNKING_VERSION,
            "normalization": "snowball-ru-v1:" + version("snowballstemmer"),
            "format": "float32-normalized-v1",
        }
        return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def enqueue(connection, document_id):
        # Serialize callers with the same writer transaction to avoid duplicate jobs.
        pending = connection.execute(
            select(Job.payload).where(
                Job.kind == "search.index", Job.status.in_(["queued", "running"])
            )
        ).scalars()
        if any(payload.get("document_id") == document_id for payload in pending):
            return False
        for job_id, payload in connection.execute(
            select(Job.id, Job.payload).where(Job.kind == "search.index", Job.status == "failed")
        ).all():
            if payload.get("document_id") == document_id:
                connection.execute(delete(Job).where(Job.id == job_id))
        now = time.time()
        connection.execute(
            Job.__table__.insert().values(
                id=uuid4().hex,
                kind="search.index",
                payload={"document_id": document_id},
                status="queued",
                priority=-1,
                attempts=0,
                max_attempts=3,
                created_at=now,
                updated_at=now,
                available_at=now,
            )
        )
        return True

    def schedule_missing(self, force=False):
        fingerprint = self.fingerprint  # Fail early if the model hasn't been prepared.
        with self.db.transaction(immediate=True) as connection:
            documents = connection.execute(
                select(Document.id, Document.active_index_id).where(
                    Document.status.in_(AVAILABLE), Document.text_revision.is_not(None)
                )
            ).all()
            count = 0
            for document_id, active in documents:
                current = connection.scalar(
                    select(IndexGeneration.fingerprint).where(IndexGeneration.id == active)
                )
                if force or current != fingerprint:
                    count += self.enqueue(connection, document_id)
            return count

    def _live(self, connection, claim, revision):
        job = connection.scalar(
            select(Job.id).where(
                Job.id == claim.id,
                Job.lease_token == claim.token,
                Job.status == "running",
                Job.lease_expires_at > time.time(),
            )
        )
        document = connection.scalar(
            select(Document.id).where(
                Document.id == claim.payload["document_id"],
                Document.text_revision == revision,
                Document.status.in_(AVAILABLE),
            )
        )
        if not job or not document:
            raise SearchError("stale_index_job")

    def process(self, claim: Claim):
        document_id = claim.payload["document_id"]
        generation = uuid4().hex
        with self.db.engine.connect() as connection:
            document = connection.execute(
                select(Document.text_revision, Document.kind).where(
                    Document.id == document_id, Document.status.in_(AVAILABLE)
                )
            ).first()
        if document is None or not document.text_revision:
            return {"skipped": True}
        revision = document.text_revision
        # Load the real model outside any write transaction.
        fingerprint = self.fingerprint
        try:
            with self.db.transaction(immediate=True) as connection:
                self._live(connection, claim, revision)
                connection.execute(
                    delete(IndexGeneration).where(
                        IndexGeneration.document_id == document_id,
                        IndexGeneration.state == "building",
                        IndexGeneration.job_id == claim.id,
                    )
                )
                connection.execute(
                    IndexGeneration.__table__.insert().values(
                        id=generation,
                        document_id=document_id,
                        text_revision=revision,
                        fingerprint=fingerprint,
                        dimension=self.embedder.dimension,
                        state="building",
                        job_id=claim.id,
                        lease_token=claim.token,
                        created_at=time.time(),
                    )
                )
            ordinal = 0
            pieces = chunk_document(
                self._spans(document_id), self.embedder, legal=document.kind == "base"
            )
            while batch := list(islice(pieces, 16)):
                vectors = self.embedder.embed([piece.embedding_text for piece in batch])
                if (
                    vectors.shape != (len(batch), self.embedder.dimension)
                    or not np.isfinite(vectors).all()
                ):
                    raise SearchError("invalid_embeddings")
                norms = np.linalg.norm(vectors, axis=1)
                if np.any(norms == 0):
                    raise SearchError("invalid_embeddings")
                rows = []
                for piece, vector, norm in zip(batch, vectors, norms, strict=True):
                    first = piece.ranges[0]
                    rows.append(
                        dict(
                            generation_id=generation,
                            span_id=first["span_id"],
                            ordinal=ordinal,
                            start=first["start"],
                            end=first["end"],
                            text=piece.text,
                            heading=piece.heading,
                            parent_key=piece.parent_key,
                            chapter=piece.chapter,
                            article=piece.article,
                            structure=piece.structure,
                            ranges=piece.ranges,
                            terms=normalize(piece.heading + " " + piece.text),
                            embedding=np.asarray(vector / norm, dtype="<f4").tobytes(),
                        )
                    )
                    ordinal += 1
                with self.db.transaction(immediate=True) as connection:
                    self._live(connection, claim, revision)
                    connection.execute(Chunk.__table__.insert(), rows)
            with self.db.transaction(immediate=True) as connection:
                self._live(connection, claim, revision)
                count = connection.scalar(
                    select(func.count()).select_from(Chunk).where(Chunk.generation_id == generation)
                )
                if count != ordinal:
                    raise SearchError("incomplete_index")
                connection.execute(
                    update(IndexGeneration)
                    .where(IndexGeneration.id == generation)
                    .values(state="ready")
                )
                connection.execute(
                    update(Document)
                    .where(Document.id == document_id)
                    .values(active_index_id=generation)
                )
                connection.execute(
                    delete(IndexGeneration).where(
                        IndexGeneration.document_id == document_id, IndexGeneration.id != generation
                    )
                )
            logger.info(
                "index_built document_id=%s generation_id=%s chunks=%s",
                document_id,
                generation,
                ordinal,
            )
            return {"indexed": True, "chunks": ordinal}
        except (Exception, KeyboardInterrupt):
            with self.db.transaction() as connection:
                connection.execute(
                    delete(IndexGeneration).where(
                        IndexGeneration.id == generation, IndexGeneration.state == "building"
                    )
                )
            raise

    def _spans(self, document_id):
        last = -1
        while True:
            with self.db.engine.connect() as connection:
                batch = (
                    connection.execute(
                        select(SourceSpan.__table__)
                        .where(SourceSpan.document_id == document_id, SourceSpan.ordinal > last)
                        .order_by(SourceSpan.ordinal)
                        .limit(32)
                    )
                    .mappings()
                    .all()
                )
            if not batch:
                return
            yield from batch
            last = batch[-1]["ordinal"]

    def recover(self):
        # Remove only abandoned builds: never remove another live worker's staging data.
        with self.db.transaction(immediate=True) as connection:
            builds = connection.execute(
                select(
                    IndexGeneration.id, IndexGeneration.job_id, IndexGeneration.lease_token
                ).where(IndexGeneration.state == "building")
            ).all()
            for build in builds:
                live = connection.scalar(
                    select(Job.id).where(
                        Job.id == build.job_id,
                        Job.status == "running",
                        Job.lease_token == build.lease_token,
                        Job.lease_expires_at > time.time(),
                    )
                )
                if not live:
                    connection.execute(
                        delete(IndexGeneration).where(IndexGeneration.id == build.id)
                    )

    def status(self):
        with self.db.engine.connect() as connection:
            available = connection.scalar(
                select(func.count()).select_from(Document).where(Document.status.in_(AVAILABLE))
            )
        try:
            _ = self.fingerprint
        except SearchError:
            return {"model_ready": False, "available": available, "indexed": 0, "failed": 0}
        with self.db.engine.connect() as connection:
            indexed_ids = set(
                connection.execute(
                    select(Document.id)
                    .join(IndexGeneration, IndexGeneration.id == Document.active_index_id)
                    .where(*self._eligible())
                ).scalars()
            )
            failed_ids = {
                payload["document_id"]
                for payload in connection.execute(
                    select(Job.payload).where(Job.kind == "search.index", Job.status == "failed")
                ).scalars()
            }
            eligible_ids = set(
                connection.execute(
                    select(Document.id).where(Document.status.in_(AVAILABLE))
                ).scalars()
            )
        return {
            "model_ready": True,
            "available": available,
            "indexed": len(indexed_ids),
            "failed": len((failed_ids & eligible_ids) - indexed_ids),
        }

    def _eligible(self):
        return (
            Document.status.in_(AVAILABLE),
            IndexGeneration.id == Document.active_index_id,
            IndexGeneration.state == "ready",
            IndexGeneration.fingerprint == self.fingerprint,
            IndexGeneration.text_revision == Document.text_revision,
        )

    def search(
        self,
        query: str,
        *,
        mode="hybrid",
        document_ids=None,
        limit=10,
        evidence=False,
        trace=None,
        chapter=None,
    ):
        if mode not in {"hybrid", "lexical", "semantic"} or not query.strip() or len(query) > 1500:
            raise SearchError("invalid_query")
        terms = query_terms(query) if evidence else normalize(query).split()[:50]
        if not terms:
            return []
        fingerprint = self.fingerprint
        candidate_limit = max(limit, self.db.settings.retrieval_candidates)
        if mode != "lexical" and self.embedder.token_count(query) > self.embedder.max_tokens:
            raise SearchError("query_too_long")
        allowed = set(document_ids) if document_ids is not None else None
        with self.db.engine.connect() as connection:
            candidates = select(Document.id).where(Document.status.in_(["uploaded", *AVAILABLE]))
            active = (
                select(Document.id)
                .join(IndexGeneration, IndexGeneration.id == Document.active_index_id)
                .where(*self._eligible())
            )
            if allowed is not None:
                candidates = candidates.where(Document.id.in_(allowed))
                active = active.where(Document.id.in_(allowed))
            has_candidates = connection.execute(candidates.limit(1)).first() is not None
            has_active = connection.execute(active.limit(1)).first() is not None
        if has_candidates and not has_active:
            raise SearchError("index_not_ready")
        # Keep memory bounded by scanning vectors in batches, rather than caching the whole corpus.
        rankings = []
        metrics = {}
        structural_ids = set()
        precision_ids = []
        exact_ids = []
        with self.db.engine.connect() as connection:
            articles = list(dict.fromkeys(ARTICLE_REFERENCE.findall(query))) if evidence else []
            if articles:
                statement = (
                    self._available_chunks(Chunk.id, document_ids, chapter)
                    .where(Chunk.article.in_(articles))
                    .order_by(Chunk.ordinal, Chunk.id)
                    .limit(candidate_limit)
                )
                exact_ids = list(connection.scalars(statement))
            if mode in {"hybrid", "lexical"}:
                fts_query = " OR ".join(
                    '"' + term.replace('"', '""') + '"' for term in dict.fromkeys(terms)
                )
                sql = text("""
                    SELECT c.id, c.text, c.heading, c.chapter, d.id AS document_id,
                           bm25(chunk_fts) AS rank
                    FROM chunk_fts JOIN chunks c ON c.id=chunk_fts.rowid
                    JOIN index_generations g ON g.id=c.generation_id
                    JOIN documents d ON d.id=g.document_id
                    WHERE chunk_fts MATCH :query AND d.status IN ('ready','needs_review')
                    AND d.active_index_id=g.id AND g.state='ready'
                    AND g.text_revision=d.text_revision AND g.fingerprint=:fingerprint
                    ORDER BY rank, c.id
                """)
                rows = connection.execute(sql, {"query": fts_query, "fingerprint": fingerprint})
                lexical = []
                for row in rows:
                    if (allowed is None or row.document_id in allowed) and (
                        chapter is None or row.chapter == chapter
                    ):
                        if evidence and structural_only(row.text, row.heading):
                            structural_ids.add(row.id)
                            continue
                        metrics.setdefault(row.id, {}).update(
                            fts_rank=len(lexical) + 1, bm25=row.rank
                        )
                        lexical.append(row.id)
                        if len(lexical) == candidate_limit:
                            break
                rankings.append(lexical)
                if evidence and len(terms) > 1:
                    precise_query = " AND ".join('"' + t + '"' for t in dict.fromkeys(terms))
                    for row in connection.execute(
                        sql, {"query": precise_query, "fingerprint": fingerprint}
                    ):
                        if chapter is not None and row.chapter != chapter:
                            continue
                        if allowed is not None and row.document_id not in allowed:
                            continue
                        if structural_only(row.text, row.heading):
                            structural_ids.add(row.id)
                            continue
                        precision_ids.append(row.id)
                        if len(precision_ids) == candidate_limit:
                            break
            if mode in {"hybrid", "semantic"}:
                vectors = self.embedder.embed([query])
                if vectors.shape != (1, self.embedder.dimension) or not np.isfinite(vectors).all():
                    raise SearchError("invalid_embeddings")
                vector = vectors[0]
                norm = np.linalg.norm(vector)
                if not norm:
                    raise SearchError("invalid_embeddings")
                vector = vector / norm
                scores = []
                statement = (
                    select(Chunk.id, Chunk.embedding, Chunk.text, Chunk.heading)
                    .join(IndexGeneration, IndexGeneration.id == Chunk.generation_id)
                    .join(Document, Document.id == IndexGeneration.document_id)
                    .where(*self._eligible())
                )
                if allowed is not None:
                    statement = statement.where(Document.id.in_(allowed))
                if chapter is not None:
                    statement = statement.where(Chunk.chapter == chapter)
                result = connection.execute(statement).yield_per(256)
                for batch in result.partitions(256):
                    if any(len(row.embedding) != self.embedder.dimension * 4 for row in batch):
                        raise SearchError("incompatible_index")
                    matrix = np.stack([np.frombuffer(row.embedding, dtype="<f4") for row in batch])
                    if matrix.shape[1] != self.embedder.dimension or not np.isfinite(matrix).all():
                        raise SearchError("incompatible_index")
                    for score, row in zip(matrix @ vector, batch, strict=True):
                        if evidence and structural_only(row.text, row.heading):
                            structural_ids.add(row.id)
                            continue
                        scores.append((float(score), row.id))
                    scores = sorted(scores, key=lambda item: (-item[0], item[1]))[:candidate_limit]
                rankings.append([chunk_id for _score, chunk_id in scores])
                for rank, (score, chunk_id) in enumerate(scores, 1):
                    metrics.setdefault(chunk_id, {}).update(vector_rank=rank, cosine=score)
        fused = {}
        for ranking in rankings:
            for rank, chunk_id in enumerate(ranking, 1):
                fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (60 + rank)
        rrf_order = sorted(fused, key=lambda chunk_id: (-fused[chunk_id], chunk_id))
        for rank, chunk_id in enumerate(rrf_order, 1):
            metrics.setdefault(chunk_id, {}).update(rrf_rank=rank, rrf_score=fused[chunk_id])
        for chunk_id in precision_ids + exact_ids:
            fused.setdefault(chunk_id, 0.0)
        selected = sorted(fused, key=lambda chunk_id: (-fused[chunk_id], chunk_id))
        if not evidence:
            selected = selected[:limit]
        if evidence and selected:
            with self.db.engine.connect() as connection:
                rows = connection.execute(
                    select(Chunk.id, Chunk.text, Chunk.heading, Chunk.article).where(
                        Chunk.id.in_(selected)
                    )
                ).mappings()
                exact = set(exact_ids)
                ranked = sorted(
                    rows,
                    key=lambda row: (
                        row["id"] in exact,
                        *evidence_priority(dict(row, score=fused[row["id"]]), terms, query),
                        -row["id"],
                    ),
                    reverse=True,
                )
                selected = [row["id"] for row in ranked if not structural_only(row["text"])]
        results = self.sources(selected[:limit])
        for item in results:
            item["score"] = fused[item["id"]]
        if evidence and trace:
            trace.emit(
                "retrieval_ranking",
                channels={str(i): detail for i, detail in metrics.items()},
                structural_chunk_ids=sorted(structural_ids)[:candidate_limit],
                structural_count=len(structural_ids),
                precision_chunk_ids=precision_ids,
                selected_chunk_ids=[item["id"] for item in results],
            )
        return results

    def _available_chunks(self, columns, document_ids, chapter):
        statement = (
            (select(*columns) if isinstance(columns, tuple) else select(columns))
            .select_from(Chunk)
            .join(IndexGeneration, IndexGeneration.id == Chunk.generation_id)
            .join(Document, Document.id == IndexGeneration.document_id)
            .where(*self._eligible())
        )
        if document_ids is not None:
            statement = statement.where(Document.id.in_(document_ids))
        if chapter is not None:
            statement = statement.where(Chunk.chapter == chapter)
        return statement

    def chapter_sources(self, document_ids, chapter, limit):
        # One leading substantive child per article before parent expansion.
        statement = (
            self._available_chunks(Chunk.id, document_ids, chapter)
            .where(Chunk.article.is_not(None))
            .group_by(Chunk.generation_id, Chunk.parent_key)
            .with_only_columns(func.min(Chunk.id))
            .order_by(func.min(Chunk.id))
            .limit(limit + 1)
        )
        with self.db.engine.connect() as connection:
            ids = list(connection.scalars(statement))
        return self.sources(ids[:limit]), len(ids) > limit

    def numeric_sources(self, document_ids, chapter, constraint, limit):
        statement = (
            self._available_chunks((Chunk.id, Chunk.text), document_ids, chapter)
            .where(Chunk.text.ilike("%руб%") | Chunk.text.contains("₽"))
            .order_by(Chunk.id)
        )
        ids = []
        with self.db.engine.connect() as connection:
            for row in connection.execute(statement).yield_per(128):
                if matches_money(row.text, constraint):
                    ids.append(row.id)
                    if len(ids) > limit:
                        break
        return self.sources(ids[:limit]), len(ids) > limit

    def parent_sources(self, item, limit):
        statement = (
            select(Chunk.id)
            .where(
                Chunk.generation_id == item["generation_id"], Chunk.parent_key == item["parent_key"]
            )
            .order_by(func.abs(Chunk.ordinal - item["ordinal"]), Chunk.ordinal)
            .limit(limit + 1)
        )
        with self.db.engine.connect() as connection:
            ids = list(connection.scalars(statement))
        return self.sources(ids[:limit]), len(ids) > limit

    def sources(self, ids):
        result = []
        for chunk_id in ids:
            try:
                result.append(self.source(chunk_id))
            except SearchError as exc:
                if str(exc) != "source_not_found":
                    raise
        return result

    def source(self, chunk_id):
        with self.db.engine.connect() as connection:
            row = (
                connection.execute(
                    select(
                        Chunk.id,
                        Chunk.generation_id,
                        Chunk.ordinal,
                        Chunk.text,
                        Chunk.heading,
                        Chunk.start,
                        Chunk.end,
                        Chunk.parent_key,
                        Chunk.chapter,
                        Chunk.article,
                        Chunk.structure,
                        Chunk.ranges,
                        SourceSpan.id.label("span_id"),
                        Document.text_revision,
                        SourceSpan.locator,
                        Document.id.label("document_id"),
                        Document.filename,
                        Document.source,
                        Document.warnings,
                        Document.sha256,
                    )
                    .join(SourceSpan, SourceSpan.id == Chunk.span_id)
                    .join(IndexGeneration, IndexGeneration.id == Chunk.generation_id)
                    .join(Document, Document.id == IndexGeneration.document_id)
                    .where(Chunk.id == chunk_id, *self._eligible())
                )
                .mappings()
                .first()
            )
            if row is None:
                raise SearchError("source_not_found")
            ranges = row["ranges"]
            spans = connection.execute(
                select(SourceSpan.id, SourceSpan.text, SourceSpan.locator, SourceSpan.start).where(
                    SourceSpan.id.in_({r["span_id"] for r in ranges}),
                    SourceSpan.document_id == row["document_id"],
                )
            ).all()
            by_id = {span.id: span for span in spans}
            segments, text_parts = [], []
            cursor = 0
            previous_span = None
            for location in ranges:
                span = by_id.get(location["span_id"])
                if span is None:
                    raise SearchError("source_mismatch")
                left, right = location["start"], location["end"]
                if (
                    not 0 <= left < right <= len(span.text)
                    or span.start + left != location["document_start"]
                    or span.start + right != location["document_end"]
                ):
                    raise SearchError("source_mismatch")
                if previous_span is not None and previous_span != span.id:
                    cursor += 1
                    text_parts.append("\n")
                value = span.text[left:right]
                previous_span = span.id
                text_parts.append(value)
                if segments and segments[-1]["span_id"] == span.id and segments[-1]["end"] == left:
                    segments[-1]["end"] = right
                    segments[-1]["text_end"] = cursor + len(value)
                else:
                    segments.append(
                        {
                            **location,
                            "locator": span.locator,
                            "text_start": cursor,
                            "text_end": cursor + len(value),
                        }
                    )
                cursor += len(value)
            if "".join(text_parts) != row["text"]:
                raise SearchError("source_mismatch")
            item = dict(row)
            item["title"] = item["source"].get("title", item["filename"])
            item["segments"] = segments
            return item
