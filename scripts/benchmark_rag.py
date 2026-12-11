"""Compare RAG revisions on the same locally supplied copy of the КоАП РФ."""

import argparse
import json
import resource
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

import httpx

from legal_workspace.config import Settings
from legal_workspace.documents.service import DocumentService
from legal_workspace.jobs.queue import JobQueue
from legal_workspace.jobs.worker import Worker
from legal_workspace.persistence.database import Database
from legal_workspace.rag.trace import rag_log_file
from legal_workspace.retrieval.embeddings import model_path
from legal_workspace.retrieval.service import SearchService

QUESTIONS = [
    "Что такое административный штраф по КоАП РФ?",
    "Что написано в главе 5 КоАП РФ?",
    "За что можно получить штраф?",
    "Перечисли нарушения ПДД со штрафом больше 10 000 рублей",
    "На какие вопросы ты умеешь отвечать?",
    "Какой штраф по КоАП РФ за телепортацию на Луну?",
]


def process_rss_kib(pid):
    """Sum sampled RSS for the Ollama server and its runner descendants."""
    try:
        snapshot = subprocess.check_output(["ps", "-eo", "pid=,ppid=,rss="], text=True)
    except (OSError, subprocess.CalledProcessError):
        return 0
    rss, children = {}, {}
    for line in snapshot.splitlines():
        process, parent, memory = map(int, line.split())
        rss[process] = memory
        children.setdefault(parent, []).append(process)
    if pid not in rss:
        return 0
    pending, total = [pid], 0
    while pending:
        process = pending.pop()
        total += rss[process]
        pending.extend(children.get(process, []))
    return total


def benchmark(settings, corpus):
    with TemporaryDirectory(prefix="legal-rag-benchmark-") as directory:
        work = settings.model_copy(update={"data_dir": Path(directory), "lease_seconds": 900})
        prepared = model_path(settings.data_dir)
        models = model_path(work.data_dir)
        models.parent.mkdir(parents=True)
        models.symlink_to(prepared, target_is_directory=True)
        db = Database(work)
        db.initialize()
        try:
            from legal_workspace.rag.service import ChatService

            documents = DocumentService(db)
            with corpus.open("rb") as stream:
                doc_id = documents.upload_stream(
                    "КоАП РФ" + corpus.suffix.lower(), stream, corpus_key="koap-rf"
                )
            Worker(db, work).run_once()
            queue = JobQueue(db)
            search = SearchService(db)
            claim = queue.claim("benchmark-index", 900)
            start = perf_counter()
            index = search.process(claim)
            queue.finish(claim, index)
            index_seconds = perf_counter() - start
            chat = ChatService(db, search=search)
            report = []
            for question in QUESTIONS:
                search_start = perf_counter()
                findings = search.search(question, document_ids=[doc_id], limit=20, evidence=True)
                retrieval_seconds = perf_counter() - search_start
                session_id = chat.create_session()
                chat.send(session_id, question)
                claim = queue.claim("benchmark-answer", 900)
                chat_start = perf_counter()
                with rag_log_file(work.data_dir):
                    result = chat.process(claim)
                elapsed = perf_counter() - chat_start
                path = work.data_dir / "logs" / "rag.jsonl"
                stages = [json.loads(line) for line in path.read_text().splitlines()]
                path.unlink()
                context = next(
                    (event for event in stages if event["event"] == "context_selection"), {}
                )
                selected = (
                    search.sources(context.get("selected_chunk_ids", []))
                    if hasattr(search, "sources")
                    else [search.source(i) for i in context.get("selected_chunk_ids", [])]
                )
                if result.get("status") == "failed":
                    queue.fail(claim, result["error_code"], retryable=False)
                else:
                    queue.finish(claim, result)
                message = chat.messages(session_id)[-1]
                citations = [chat.citation(item["id"]) for item in message["citations"]]
                report.append(
                    {
                        "question": question,
                        "route": message.get("route"),
                        "status": message["status"],
                        "result": message["content"] or message.get("error"),
                        "hybrid_seconds": round(retrieval_seconds, 4),
                        "hybrid_headings": [item["heading"] for item in findings],
                        "elapsed_seconds": round(elapsed, 4),
                        "selected_context_headings": [item["heading"] for item in selected],
                        "usage": message["usage"],
                        "verified_citations": [
                            {
                                "heading": item["heading"],
                                "locator": item["locator"],
                                "quote": item["quote"],
                            }
                            for item in citations
                        ],
                    }
                )
            return {
                "index_seconds": round(index_seconds, 4),
                "chunks": index["chunks"],
                "cases": report,
            }
        finally:
            db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("koap", type=Path, help="Local copy of КоАП РФ (PDF, DOCX, or TXT)")
    parser.add_argument("--ollama-pid", type=int, help="Optional Linux PID to sample RSS")
    args = parser.parse_args()
    if not args.koap.is_file():
        parser.error("Provide a local source file")
    settings = Settings()
    if not model_path(settings.data_dir).is_dir():
        parser.error("Prepare MiniLM first with legal-workspace prepare-model")
    with httpx.Client(base_url=settings.ollama_url, trust_env=False, timeout=10) as client:
        response = client.get("/api/tags")
        response.raise_for_status()
        if not any(model["name"] == settings.llm_model for model in response.json()["models"]):
            parser.error(f"Pull {settings.llm_model} before benchmarking")
    stop, peak = Event(), []

    def sample():
        largest = 0
        while not stop.is_set():
            largest = max(largest, process_rss_kib(args.ollama_pid))
            stop.wait(0.2)
        peak.append(largest)

    sampler = Thread(target=sample) if args.ollama_pid else None
    if sampler:
        sampler.start()
    try:
        report = benchmark(settings, args.koap)
    finally:
        stop.set()
        if sampler:
            sampler.join()
    report["python_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["ollama_sampled_peak_rss_kib"] = (peak[0] or None) if peak else None
    report["model"] = settings.llm_model
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
