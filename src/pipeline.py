"""End-to-end hybrid router pipeline and minimal CLI entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import Settings
from src.llm import GeminiClient, GeminiEmbeddingClient
from src.merger import MergedAnswer, ResultMerger
from src.retrieval import DocumentRetriever, FromScratchVectorStore
from src.router import QueryRouter, Route
from src.text_to_sql import SQLGenerationResult, SQLiteDatabase, TextToSQLGenerator


class HybridRouterPipeline:
    """Routes questions to SQLite Text-to-SQL, from-scratch RAG, or both."""

    def __init__(
        self,
        router: QueryRouter,
        sql_generator: TextToSQLGenerator,
        retriever: DocumentRetriever,
        merger: ResultMerger,
        database: SQLiteDatabase,
        rag_top_k: int = 4,
    ) -> None:
        self.router = router
        self.sql_generator = sql_generator
        self.retriever = retriever
        self.merger = merger
        self.database = database
        self.rag_top_k = rag_top_k

    def answer(self, question: str) -> MergedAnswer:
        schema = self.database.get_schema_summary() if self.database.db_path.exists() else ""
        decision = self.router.route(question, schema_summary=schema)

        sql_result: SQLGenerationResult | None = None
        doc_results = []

        if decision.route in (Route.SQL, Route.BOTH):
            sql_result = self.sql_generator.run(question)
        if decision.route in (Route.RAG, Route.BOTH):
            doc_results = self.retriever.retrieve(question, top_k=self.rag_top_k)

        return self.merger.merge(
            question=question,
            route=decision.route,
            sql_result=sql_result,
            doc_results=doc_results,
        )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hybrid Text-to-SQL (SQLite) and from-scratch RAG router CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    index_cmd = sub.add_parser("index", help="Index .txt/.md docs into the JSON vector store")
    index_cmd.add_argument("docs_dir", type=Path, help="Directory containing documents")

    ask_cmd = sub.add_parser("ask", help="Route and answer a question")
    ask_cmd.add_argument("question", type=str, help="Natural language question")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    settings = Settings.from_env()

    embedder = GeminiEmbeddingClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_embedding_model,
    )
    store = (
        FromScratchVectorStore.load(settings.vector_store_path)
        if settings.vector_store_path.exists()
        else FromScratchVectorStore()
    )
    retriever = DocumentRetriever(embedder=embedder, store=store)

    if args.command == "index":
        count = retriever.index_directory(args.docs_dir)
        store.save(settings.vector_store_path)
        print(f"Indexed {count} chunk(s) into {settings.vector_store_path}.")
        return 0

    llm = GeminiClient(api_key=settings.gemini_api_key, model=settings.gemini_model)
    database = SQLiteDatabase(settings.sqlite_db_path)
    pipeline = HybridRouterPipeline(
        router=QueryRouter(llm=llm),
        sql_generator=TextToSQLGenerator(
            llm=llm,
            database=database,
            max_rows=settings.sql_max_rows,
            max_retries=settings.sql_max_retries,
        ),
        retriever=retriever,
        merger=ResultMerger(llm=llm),
        database=database,
        rag_top_k=settings.rag_top_k,
    )
    result = pipeline.answer(args.question)
    print(f"[Route: {result.route.value}]\n{result.answer}")
    if result.sql_result is not None:
        print(f"\nSQL executed:\n  {result.sql_result.sql}")
    if result.doc_results:
        print("\nDocument sources:")
        for hit in result.doc_results:
            print(f"  - {hit.source} (score={hit.score:.3f})")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
