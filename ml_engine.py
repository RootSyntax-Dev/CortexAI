"""
ml_engine.py — CortexAI Lightweight AI/ML & Semantic RAG Engine.

Provides fast, memory-safe pipelines with zero heavy deep-learning dependencies:
1. DocumentRAGEngine: Page-aware PDF/TXT/MD extraction, overlapping chunking,
   TF-IDF vectorization (1-2 n-grams, English stop words, sublinear TF), and
   cosine similarity retrieval with page citations and 0-100% confidence.
2. TabularMLEngine: Automated CSV/DataFrame statistical profiling, missing value
   auditing, feature correlation ranking, and Chart.js-ready dataset generation.
"""

from __future__ import annotations

import ast
import io
import math
import operator
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


SUPPORTED_DOC_EXTENSIONS = {".pdf", ".txt", ".md"}


class DocumentRAGEngine:
    """Lightweight TF-IDF semantic RAG engine for PDF, TXT, and Markdown files."""

    def __init__(
        self,
        chunk_size: int = 450,
        chunk_overlap: int = 80,
        similarity_threshold: float = 0.01,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.similarity_threshold = similarity_threshold
        self.chunks: List[Dict[str, Any]] = []
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Any = None

    def clear(self) -> None:
        """Reset all indexed documents, chunks, and TF-IDF state."""
        self.chunks.clear()
        self.documents.clear()
        self.vectorizer = None
        self.tfidf_matrix = None

    def remove_document(self, filename: str) -> bool:
        """Remove a document by filename and rebuild the TF-IDF matrix."""
        if filename not in self.documents:
            return False
        self.chunks = [c for c in self.chunks if c["filename"] != filename]
        del self.documents[filename]
        self._fit_index()
        return True

    def ingest_file(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """Extract, chunk, and index a .pdf, .txt, or .md file from disk."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Document not found: {path}")
        return self.ingest(path, filename=path.name)

    def ingest_bytes(self, data: bytes, filename: str) -> Dict[str, Any]:
        """Extract, chunk, and index document bytes given a filename."""
        return self.ingest(data, filename=filename)

    def ingest(
        self,
        source: Union[str, Path, bytes, BinaryIO],
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Unified entry point to ingest a path, raw bytes, or binary stream."""
        resolved_name, pages = self._extract_pages(source, filename=filename)

        # Replace existing chunks if the same filename is re-ingested.
        if resolved_name in self.documents:
            self.chunks = [c for c in self.chunks if c["filename"] != resolved_name]

        added_chunks = 0
        total_chars = 0

        for page_num, page_text in pages:
            page_chunks = self._chunk_text(page_text)
            for chunk_text in page_chunks:
                self.chunks.append(
                    {
                        "chunk_id": len(self.chunks),
                        "text": chunk_text,
                        "filename": resolved_name,
                        "page": page_num,
                        "citation": f"{resolved_name} (Page {page_num})",
                    }
                )
                added_chunks += 1
                total_chars += len(chunk_text)

        self.documents[resolved_name] = {
            "filename": resolved_name,
            "page_count": len(pages),
            "chunk_count": added_chunks,
            "char_count": total_chars,
        }

        self._fit_index()

        return {
            "filename": resolved_name,
            "pages_processed": len(pages),
            "chunks_added": added_chunks,
            "total_chunks": len(self.chunks),
        }

    _STOP_TERMS = frozenset(
        {
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
            "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to",
            "was", "were", "what", "when", "where", "which", "who", "will", "with", "my",
        }
    )
    _BROAD_QUERY_RE = re.compile(
        r"\b(summarize|summary|overview|tl;dr|tldr|main\s+points?|about\s+this\s+(doc|document|file|pdf))\b",
        re.IGNORECASE,
    )

    def query(self, text: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Return top-k matching passages via hybrid TF-IDF + keyword overlap scoring.

        Falls back to the top 2 leading Page-1 chunks tagged 'Context Fallback' for
        broad summary queries or when no chunk meets the similarity threshold.
        """
        if not text or not text.strip() or top_k <= 0 or not self.chunks:
            return []

        cleaned_query = text.strip()
        is_broad_summary = bool(self._BROAD_QUERY_RE.search(cleaned_query))
        query_terms = {
            tok
            for tok in re.findall(r"[a-z0-9]{2,}", cleaned_query.lower())
            if tok not in self._STOP_TERMS
        }

        results: List[Dict[str, Any]] = []
        if not is_broad_summary and self.vectorizer is not None and self.tfidf_matrix is not None:
            query_vec = self.vectorizer.transform([cleaned_query])
            similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

            scored_chunks: List[Tuple[float, float, int]] = []
            for idx, sim_val in enumerate(similarities):
                sim = float(sim_val)
                overlap_boost = 0.0
                if query_terms:
                    chunk_terms = set(re.findall(r"[a-z0-9]{2,}", self.chunks[idx]["text"].lower()))
                    overlap_ratio = len(query_terms & chunk_terms) / len(query_terms)
                    overlap_boost = 0.15 * overlap_ratio

                hybrid_score = sim + overlap_boost
                if hybrid_score > self.similarity_threshold:
                    scored_chunks.append((hybrid_score, sim, idx))

            scored_chunks.sort(key=lambda item: item[0], reverse=True)

            for hybrid_score, _raw_sim, idx in scored_chunks[:top_k]:
                chunk = self.chunks[idx]
                confidence = round(float(np.clip(hybrid_score * 100.0, 0.0, 100.0)), 1)
                results.append(
                    {
                        "passage": chunk["text"],
                        "filename": chunk["filename"],
                        "page": chunk["page"],
                        "citation": chunk["citation"],
                        "confidence": confidence,
                        "tag": "Semantic Match",
                    }
                )

        if not results:
            return self._leading_context_fallback(limit=min(2, top_k))

        return results

    def _leading_context_fallback(self, limit: int = 2) -> List[Dict[str, Any]]:
        """Return up to `limit` leading Page-1 chunks across active documents."""
        if not self.chunks or limit <= 0:
            return []

        # Group leading chunks by document (preferring Page 1), preserving ingestion order.
        per_doc: Dict[str, List[Dict[str, Any]]] = {}
        for chunk in self.chunks:
            fname = chunk["filename"]
            per_doc.setdefault(fname, [])
            if chunk["page"] == 1:
                per_doc[fname].append(chunk)

        for fname, doc_chunks in per_doc.items():
            if not doc_chunks:
                per_doc[fname] = [c for c in self.chunks if c["filename"] == fname]

        selected: List[Dict[str, Any]] = []
        doc_queues = list(per_doc.values())
        round_idx = 0
        while len(selected) < limit:
            added_in_round = False
            for queue in doc_queues:
                if round_idx < len(queue):
                    chunk = queue[round_idx]
                    selected.append(
                        {
                            "passage": chunk["text"],
                            "filename": chunk["filename"],
                            "page": chunk["page"],
                            "citation": f"{chunk['citation']} — Context Fallback",
                            "confidence": 0.0,
                            "tag": "Context Fallback",
                        }
                    )
                    added_in_round = True
                    if len(selected) >= limit:
                        break
            if not added_in_round:
                break
            round_idx += 1

        return selected

    def get_status(self) -> Dict[str, Any]:
        """Return current index statistics and ingested document summaries."""
        return {
            "document_count": len(self.documents),
            "total_chunks": len(self.chunks),
            "documents": list(self.documents.values()),
        }

    def format_context(self, results: List[Dict[str, Any]]) -> str:
        """Format query results into a citation-tagged context block for LLM prompts."""
        if not results:
            return ""
        blocks = [
            f"[{i}] {item['citation']} (Confidence: {item['confidence']}%)\n{item['passage']}"
            for i, item in enumerate(results, start=1)
        ]
        return "\n\n".join(blocks)

    def synthesize_local_answer(
        self,
        query: str,
        results: List[Dict[str, Any]],
        limit: int = 4,
    ) -> str:
        """Synthesize clean, concise bullet points with [Filename (Page X)] citations."""
        if not results:
            return ""

        query_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9]{2,}", (query or "").lower())
            if tok not in self._STOP_TERMS
        }

        scored: List[Tuple[float, str]] = []
        for item in results:
            base_cite = f"{item['filename']} (Page {item['page']})"
            base_conf = float(item.get("confidence", 0.0)) / 100.0
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", item["passage"])
                if len(s.strip()) >= 15
            ]
            if not sentences:
                snippet = item["passage"].strip()
                if len(snippet) > 220:
                    snippet = snippet[:217].rstrip() + "..."
                scored.append((base_conf, f"- {snippet} [{base_cite}]"))
                continue

            for sent in sentences:
                sent_tokens = set(re.findall(r"[a-z0-9]{2,}", sent.lower()))
                overlap = len(query_tokens & sent_tokens)
                score = overlap + base_conf
                scored.append((score, f"- {sent} [{base_cite}]"))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        seen: set[str] = set()
        bullets: List[str] = []
        for _, bullet in scored:
            if bullet not in seen:
                seen.add(bullet)
                bullets.append(bullet)
            if len(bullets) >= limit:
                break

        return "\n".join(bullets)

    def _fit_index(self) -> None:
        """Fit the TF-IDF matrix across all currently stored chunks."""
        if not self.chunks:
            self.vectorizer = None
            self.tfidf_matrix = None
            return

        for idx, chunk in enumerate(self.chunks):
            chunk["chunk_id"] = idx

        corpus = [chunk["text"] for chunk in self.chunks]
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        try:
            self.tfidf_matrix = vectorizer.fit_transform(corpus)
            self.vectorizer = vectorizer
        except ValueError:
            # Handle edge case where chunks contain only stop words or punctuation.
            fallback_vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            try:
                self.tfidf_matrix = fallback_vectorizer.fit_transform(corpus)
                self.vectorizer = fallback_vectorizer
            except ValueError:
                self.vectorizer = None
                self.tfidf_matrix = None

    def _extract_pages(
        self,
        source: Union[str, Path, bytes, BinaryIO],
        filename: Optional[str] = None,
    ) -> Tuple[str, List[Tuple[int, str]]]:
        """Extract (page_number, text) pairs from .pdf, .txt, or .md inputs."""
        if isinstance(source, (str, Path)):
            path = Path(source)
            resolved_name = filename or path.name
            ext = Path(resolved_name).suffix.lower()
            self._validate_extension(ext)
            if ext == ".pdf":
                return resolved_name, self._read_pdf_pages(str(path))
            raw_bytes = path.read_bytes()
            return resolved_name, self._read_text_pages(raw_bytes)

        if not filename:
            raise ValueError("filename is required when ingesting bytes or streams.")
        ext = Path(filename).suffix.lower()
        self._validate_extension(ext)

        if isinstance(source, bytes):
            raw_bytes = source
        else:
            raw_bytes = source.read()

        if ext == ".pdf":
            return filename, self._read_pdf_pages(io.BytesIO(raw_bytes))
        return filename, self._read_text_pages(raw_bytes)

    @staticmethod
    def _validate_extension(ext: str) -> None:
        if ext not in SUPPORTED_DOC_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_DOC_EXTENSIONS))
            raise ValueError(f"Unsupported document type '{ext}'. Supported: {supported}")

    @staticmethod
    def _read_pdf_pages(pdf_input: Union[str, io.BytesIO]) -> List[Tuple[int, str]]:
        reader = PdfReader(pdf_input)
        pages: List[Tuple[int, str]] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            pages.append((page_num, text))
        return pages

    @staticmethod
    def _read_text_pages(raw_bytes: bytes) -> List[Tuple[int, str]]:
        text = None
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            text = raw_bytes.decode("utf-8", errors="replace")

        segments = text.split("\f") if "\f" in text else [text]
        return [(idx, segment) for idx, segment in enumerate(segments, start=1)]

    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping ~450-char chunks with 80-char overlap."""
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        chunks: List[str] = []
        start = 0
        length = len(cleaned)

        while start < length:
            end = min(start + self.chunk_size, length)
            if end < length:
                window = cleaned[start:end]
                snap = max(
                    window.rfind(". "),
                    window.rfind("! "),
                    window.rfind("? "),
                    window.rfind(" "),
                )
                if snap >= int(self.chunk_size * 0.65):
                    end = start + snap + 1

            chunk = cleaned[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= length:
                break

            next_start = end - self.chunk_overlap
            if next_start <= start:
                next_start = start + max(1, self.chunk_size - self.chunk_overlap)
            start = next_start

        return chunks


class TabularMLEngine:
    """Automated CSV & tabular data analyzer producing stats and Chart.js datasets."""

    MAX_CHART_CATEGORIES = 8
    MAX_LINE_POINTS = 60
    TOP_CORRELATIONS = 5

    @staticmethod
    def _safe_float(value: Any, decimals: int = 4) -> Optional[float]:
        if value is None or pd.isna(value):
            return None
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return None
        return round(num, decimals)

    def analyze_csv(
        self,
        source: Union[str, Path, bytes, BinaryIO],
        filename: str = "dataset.csv",
    ) -> Dict[str, Any]:
        """Load a CSV from a path, bytes, or binary stream and run full analysis."""
        df = self._load_csv(source, filename=filename)
        return self.analyze_dataframe(df, filename=filename)

    def analyze_dataframe(
        self,
        df: pd.DataFrame,
        filename: str = "dataset.csv",
    ) -> Dict[str, Any]:
        """Compute shape, missing stats, numeric stats, correlations, and Chart.js datasets."""
        row_count, column_count = int(df.shape[0]), int(df.shape[1])

        missing_stats = self._compute_missing_stats(df, row_count, column_count)
        numeric_summary = self._compute_numeric_summary(df)
        categorical_summary = self._compute_categorical_summary(df)
        correlations = self._compute_correlations(df)
        charts = self._generate_charts(df)

        column_overview = [
            {
                "name": str(col),
                "dtype": str(df[col].dtype),
                "missing_count": int(df[col].isna().sum()),
                "unique_count": int(df[col].nunique(dropna=True)),
            }
            for col in df.columns
        ]

        summary_text = self._build_summary_text(
            filename=filename,
            row_count=row_count,
            column_count=column_count,
            missing_stats=missing_stats,
            numeric_summary=numeric_summary,
            correlations=correlations,
        )

        return {
            "filename": filename,
            "row_count": row_count,
            "column_count": column_count,
            "columns": column_overview,
            "missing_stats": missing_stats,
            "numeric_summary": numeric_summary,
            "categorical_summary": categorical_summary,
            "correlations": correlations,
            "charts": charts,
            "summary_text": summary_text,
        }

    def _load_csv(
        self,
        source: Union[str, Path, bytes, BinaryIO],
        filename: str,
    ) -> pd.DataFrame:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise FileNotFoundError(f"CSV file not found: {path}")
            raw_bytes = path.read_bytes()
        elif isinstance(source, bytes):
            raw_bytes = source
        else:
            raw_bytes = source.read()

        if not raw_bytes or not raw_bytes.strip():
            raise ValueError(f"CSV file '{filename}' is empty.")

        last_error: Optional[Exception] = None
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
            except UnicodeDecodeError as exc:
                last_error = exc
            except pd.errors.EmptyDataError as exc:
                raise ValueError(f"CSV file '{filename}' contains no parseable data.") from exc

        raise ValueError(f"Unable to decode CSV file '{filename}': {last_error}")

    def _compute_missing_stats(
        self,
        df: pd.DataFrame,
        row_count: int,
        column_count: int,
    ) -> Dict[str, Any]:
        total_cells = row_count * column_count
        missing_series = df.isna().sum()
        total_missing = int(missing_series.sum())
        missing_pct = round(float(total_missing / total_cells * 100.0), 2) if total_cells > 0 else 0.0

        by_column: Dict[str, Dict[str, Any]] = {}
        for col, cnt in missing_series.items():
            count_int = int(cnt)
            if count_int > 0:
                col_pct = round(float(count_int / row_count * 100.0), 2) if row_count > 0 else 0.0
                by_column[str(col)] = {
                    "count": count_int,
                    "percentage": col_pct,
                }

        return {
            "total_missing": total_missing,
            "total_cells": total_cells,
            "missing_percentage": missing_pct,
            "columns_with_missing": by_column,
        }

    def _compute_numeric_summary(self, df: pd.DataFrame) -> Dict[str, Dict[str, Optional[float]]]:
        numeric_df = df.select_dtypes(include=[np.number])
        summary: Dict[str, Dict[str, Optional[float]]] = {}

        for col in numeric_df.columns:
            series = pd.to_numeric(numeric_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if series.empty:
                continue

            std_val = float(series.std(ddof=1)) if len(series) > 1 else 0.0
            summary[str(col)] = {
                "count": int(series.shape[0]),
                "mean": self._safe_float(series.mean()),
                "min": self._safe_float(series.min()),
                "max": self._safe_float(series.max()),
                "std": self._safe_float(std_val),
                "median": self._safe_float(series.median()),
            }

        return summary

    def _compute_categorical_summary(
        self, df: pd.DataFrame, top_n: int = 5
    ) -> Dict[str, List[Dict[str, Any]]]:
        cat_cols = list(df.select_dtypes(include=["object", "category", "string", "bool"]).columns)
        summary: Dict[str, List[Dict[str, Any]]] = {}
        for col in cat_cols:
            non_null = df[col].dropna()
            if non_null.empty:
                continue
            counts = non_null.astype(str).value_counts().head(top_n)
            total = len(non_null)
            summary[str(col)] = [
                {
                    "value": str(val),
                    "count": int(cnt),
                    "percentage": round(float(cnt / total * 100.0), 1) if total > 0 else 0.0,
                }
                for val, cnt in counts.items()
            ]
        return summary

    def _compute_correlations(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        numeric_df = df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
        valid_cols = [
            col
            for col in numeric_df.columns
            if numeric_df[col].dropna().nunique() > 1
        ]
        if len(valid_cols) < 2:
            return []

        corr_matrix = numeric_df[valid_cols].corr()
        pairs: List[Dict[str, Any]] = []

        for i in range(len(valid_cols)):
            for j in range(i + 1, len(valid_cols)):
                col_a = str(valid_cols[i])
                col_b = str(valid_cols[j])
                val = corr_matrix.iloc[i, j]
                safe_val = self._safe_float(val, decimals=4)
                if safe_val is None:
                    continue
                abs_val = abs(safe_val)
                strength = (
                    "strong" if abs_val >= 0.7 else ("moderate" if abs_val >= 0.4 else "weak")
                )
                pairs.append(
                    {
                        "feature_1": col_a,
                        "feature_2": col_b,
                        "correlation": safe_val,
                        "abs_correlation": round(abs_val, 4),
                        "strength": strength,
                        "direction": "positive" if safe_val >= 0 else "negative",
                    }
                )

        pairs.sort(key=lambda item: item["abs_correlation"], reverse=True)
        return pairs[: self.TOP_CORRELATIONS]

    def _generate_charts(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        charts: List[Dict[str, Any]] = []

        bar_chart = self._build_categorical_bar_chart(df)
        if bar_chart is not None:
            charts.append(bar_chart)

        line_chart = self._build_numeric_line_chart(df)
        if line_chart is not None:
            charts.append(line_chart)

        return charts

    def _build_categorical_bar_chart(self, df: pd.DataFrame) -> Optional[Dict[str, Any]]:
        if df.empty:
            return None

        cat_cols = list(df.select_dtypes(include=["object", "category", "string", "bool"]).columns)
        if not cat_cols:
            return None

        row_count = len(df)
        best_col = None
        best_score = -1.0

        for col in cat_cols:
            non_null = df[col].dropna()
            if non_null.empty:
                continue
            nunique = int(non_null.nunique())
            if nunique < 1:
                continue

            # Prefer readable categorical columns (2-20 distinct values) over unique IDs.
            is_id_like = nunique == row_count and row_count > 12
            completeness = len(non_null) / row_count
            cardinality_score = 1.0 if 2 <= nunique <= 20 else (0.4 if not is_id_like else 0.1)
            score = completeness + cardinality_score

            if score > best_score:
                best_score = score
                best_col = col

        if best_col is None:
            return None

        counts = (
            df[best_col]
            .dropna()
            .astype(str)
            .value_counts()
            .head(self.MAX_CHART_CATEGORIES)
        )
        if counts.empty:
            return None

        return {
            "id": "categorical_bar",
            "type": "bar",
            "title": f"Top {best_col} Distribution",
            "column": str(best_col),
            "labels": [str(label) for label in counts.index],
            "datasets": [
                {
                    "label": f"{best_col} Count",
                    "data": [int(val) for val in counts.values],
                }
            ],
        }

    def _build_numeric_line_chart(self, df: pd.DataFrame) -> Optional[Dict[str, Any]]:
        if df.empty:
            return None

        numeric_df = df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
        candidates = [
            col
            for col in numeric_df.columns
            if numeric_df[col].dropna().nunique() > 1
        ]
        if not candidates:
            return None

        # Avoid picking plain index/ID columns when substantive numeric features exist.
        non_id_candidates = [
            col
            for col in candidates
            if not any(token in str(col).lower() for token in ("unnamed:", "index"))
            and str(col).lower() != "id"
        ]
        pool = non_id_candidates or candidates

        best_col = max(
            pool,
            key=lambda c: float(numeric_df[c].dropna().std(ddof=0) or 0.0),
        )

        # Downsample evenly for large datasets so Chart.js remains crisp and fast.
        total_rows = len(df)
        if total_rows > self.MAX_LINE_POINTS:
            indices = np.linspace(0, total_rows - 1, self.MAX_LINE_POINTS, dtype=int)
            sampled_df = df.iloc[indices]
            sampled_series = numeric_df[best_col].iloc[indices]
        else:
            sampled_df = df
            sampled_series = numeric_df[best_col]

        labels = self._select_line_labels(sampled_df)
        data_points = [self._safe_float(val, decimals=4) for val in sampled_series.tolist()]

        return {
            "id": "numeric_line",
            "type": "line",
            "title": f"{best_col} Trend",
            "column": str(best_col),
            "labels": labels,
            "datasets": [
                {
                    "label": str(best_col),
                    "data": data_points,
                }
            ],
        }

    @staticmethod
    def _select_line_labels(sampled_df: pd.DataFrame) -> List[str]:
        time_tokens = ("date", "time", "month", "year", "day", "week", "period")
        for col in sampled_df.columns:
            if pd.api.types.is_datetime64_any_dtype(sampled_df[col]) or any(
                tok in str(col).lower() for tok in time_tokens
            ):
                if sampled_df[col].notna().any():
                    return [
                        str(val) if pd.notna(val) else f"Row {idx + 1}"
                        for idx, val in zip(sampled_df.index, sampled_df[col])
                    ]
        return [f"Row {int(idx) + 1}" if isinstance(idx, (int, np.integer)) else str(idx) for idx in sampled_df.index]

    @staticmethod
    def _build_summary_text(
        filename: str,
        row_count: int,
        column_count: int,
        missing_stats: Dict[str, Any],
        numeric_summary: Dict[str, Dict[str, Optional[float]]],
        correlations: List[Dict[str, Any]],
    ) -> str:
        lines = [
            f"Dataset '{filename}': {row_count} rows x {column_count} columns.",
            f"Missing values: {missing_stats['total_missing']} ({missing_stats['missing_percentage']}% of all cells).",
        ]
        if numeric_summary:
            num_cols = ", ".join(list(numeric_summary.keys())[:5])
            lines.append(f"Numeric features profiled ({len(numeric_summary)}): {num_cols}.")
        if correlations:
            top = correlations[0]
            lines.append(
                f"Strongest correlation: {top['feature_1']} vs {top['feature_2']} "
                f"(r = {top['correlation']}, {top['strength']} {top['direction']})."
            )
        return " ".join(lines)

    _CHART_INTENT_RE = re.compile(
        r"\b(chart|charts|plot|plots|graph|graphs|visual|visualize|visualise|visualization|"
        r"trend|trends|distribution|distributions|breakdown|overview|summary|summarize|"
        r"profile|compare|comparison|pie|doughnut|donut|bar|line|histogram)\b",
        re.IGNORECASE,
    )

    def should_return_charts(self, query: str) -> bool:
        """Return True only when the query asks for charts, trends, distributions, or an overview."""
        return bool(self._CHART_INTENT_RE.search(query or ""))

    def _find_mentioned_columns(self, df: pd.DataFrame, query: str) -> List[str]:
        q_lower = (query or "").lower()
        q_norm = re.sub(r"[^a-z0-9]+", " ", q_lower)
        matched: List[str] = []
        for col in df.columns:
            col_str = str(col)
            col_lower = col_str.lower()
            col_norm = re.sub(r"[^a-z0-9]+", " ", col_lower).strip()
            if col_lower in q_lower or (col_norm and re.search(rf"\b{re.escape(col_norm)}\b", q_norm)):
                matched.append(col_str)
        return matched

    def generate_query_charts(self, df: pd.DataFrame, query: str) -> List[Dict[str, Any]]:
        """Generate dynamic Chart.js datasets only when requested, tailored to query columns."""
        if df.empty or not self.should_return_charts(query):
            return []

        q_lower = (query or "").lower()
        mentioned = self._find_mentioned_columns(df, query)
        numeric_cols = set(str(c) for c in df.select_dtypes(include=[np.number]).columns)
        cat_cols = [c for c in df.columns if str(c) not in numeric_cols]

        mentioned_num = [c for c in mentioned if c in numeric_cols]
        mentioned_cat = [c for c in mentioned if c not in numeric_cols]

        wants_doughnut = bool(re.search(r"\b(doughnut|donut|pie|share|proportion)\b", q_lower))
        wants_line = bool(re.search(r"\b(line|trend|trends|over\s+time|time\s+series)\b", q_lower))
        wants_bar = bool(re.search(r"\b(bar|compare|comparison|top)\b", q_lower))

        charts: List[Dict[str, Any]] = []

        # Case 1: User referenced both a categorical/group column and a numeric metric
        if mentioned_cat and mentioned_num:
            group_col = mentioned_cat[0]
            metric_col = mentioned_num[0]
            grouped = (
                df.groupby(group_col, dropna=True)[metric_col]
                .sum(numeric_only=True)
                .sort_values(ascending=False)
                .head(self.MAX_CHART_CATEGORIES)
            )
            if not grouped.empty:
                chart_type = "doughnut" if wants_doughnut else ("line" if wants_line else "bar")
                charts.append(
                    {
                        "id": f"dynamic_{chart_type}",
                        "type": chart_type,
                        "title": f"{metric_col} by {group_col}",
                        "column": metric_col,
                        "labels": [str(k) for k in grouped.index],
                        "datasets": [
                            {
                                "label": f"Total {metric_col}",
                                "data": [self._safe_float(v, 2) or 0.0 for v in grouped.values],
                            }
                        ],
                    }
                )
                return charts

        # Case 2: User referenced one or more numeric columns
        if mentioned_num:
            for num_col in mentioned_num[:2]:
                chart_type = "bar" if wants_bar else "line"
                series = pd.to_numeric(df[num_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                if len(df) > self.MAX_LINE_POINTS:
                    indices = np.linspace(0, len(df) - 1, self.MAX_LINE_POINTS, dtype=int)
                    sampled_df = df.iloc[indices]
                    sampled_series = series.iloc[indices]
                else:
                    sampled_df = df
                    sampled_series = series
                charts.append(
                    {
                        "id": f"dynamic_{num_col}_{chart_type}",
                        "type": chart_type,
                        "title": f"{num_col} {'Distribution' if chart_type == 'bar' else 'Trend'}",
                        "column": num_col,
                        "labels": self._select_line_labels(sampled_df),
                        "datasets": [
                            {
                                "label": num_col,
                                "data": [self._safe_float(v, 4) for v in sampled_series.tolist()],
                            }
                        ],
                    }
                )
            return charts

        # Case 3: User referenced categorical column(s)
        if mentioned_cat:
            cat_col = mentioned_cat[0]
            counts = df[cat_col].dropna().astype(str).value_counts().head(self.MAX_CHART_CATEGORIES)
            if not counts.empty:
                chart_type = "doughnut" if wants_doughnut else "bar"
                charts.append(
                    {
                        "id": f"dynamic_{cat_col}_{chart_type}",
                        "type": chart_type,
                        "title": f"Top {cat_col} Distribution",
                        "column": cat_col,
                        "labels": [str(k) for k in counts.index],
                        "datasets": [
                            {
                                "label": f"{cat_col} Count",
                                "data": [int(v) for v in counts.values],
                            }
                        ],
                    }
                )
                return charts

        # Case 4: Generic overview/chart request without specific column names
        default_charts = self._generate_charts(df)
        if wants_doughnut:
            for chart in default_charts:
                if chart["type"] == "bar":
                    chart = dict(chart)
                    chart["type"] = "doughnut"
                    return [chart]
        if wants_line:
            line_only = [c for c in default_charts if c["type"] == "line"]
            if line_only:
                return line_only
        if wants_bar:
            bar_only = [c for c in default_charts if c["type"] == "bar"]
            if bar_only:
                return bar_only
        return default_charts

    def build_query_context(
        self,
        df: pd.DataFrame,
        query: str,
        filename: str = "dataset.csv",
        max_rows: int = 50,
    ) -> str:
        """Build a detailed CSV context brief with columns, group-by aggregations, and <=50 rows."""
        if df.empty:
            return f"Dataset {filename} is empty (0 rows)."

        col_list = ", ".join(f"{col} ({df[col].dtype})" for col in df.columns)
        lines = [f"Dataset `{filename}` ({len(df)} rows x {len(df.columns)} columns)", f"Columns: {col_list}"]

        mentioned = self._find_mentioned_columns(df, query)
        numeric_cols = [str(c) for c in df.select_dtypes(include=[np.number]).columns]
        cat_cols = [str(c) for c in df.columns if str(c) not in numeric_cols]

        group_col = next((c for c in mentioned if c in cat_cols), None)
        if group_col is None:
            for c in cat_cols:
                nunique = int(df[c].nunique(dropna=True))
                if 2 <= nunique <= 25:
                    group_col = c
                    break
            if group_col is None and cat_cols:
                group_col = cat_cols[0]

        agg_num_cols = [c for c in mentioned if c in numeric_cols] or numeric_cols[:3]
        if group_col and agg_num_cols:
            primary_num = agg_num_cols[0]
            try:
                grouped = (
                    df.groupby(group_col, dropna=True)[agg_num_cols]
                    .agg(["sum", "mean", "max"])
                    .sort_values(by=(primary_num, "sum"), ascending=False)
                    .head(12)
                )
                if not grouped.empty:
                    lines.append(f"Group-by `{group_col}` Aggregations:")
                    for idx_val, row in grouped.iterrows():
                        metrics = ", ".join(
                            f"{nc} (sum={self._safe_float(row[(nc, 'sum')], 2)}, "
                            f"mean={self._safe_float(row[(nc, 'mean')], 2)}, "
                            f"max={self._safe_float(row[(nc, 'max')], 2)})"
                            for nc in agg_num_cols
                        )
                        lines.append(f"- {idx_val}: {metrics}")
            except Exception:
                pass

        sample_csv = df.head(max_rows).to_csv(index=False).strip()
        if len(sample_csv) > 4500:
            sample_csv = sample_csv[:4500] + "\n... (truncated)"
        lines.append(f"Data Rows (up to {min(len(df), max_rows)} rows):\n{sample_csv}")

        return "\n".join(lines)

    def answer_query_offline(
        self,
        df: pd.DataFrame,
        query: str,
        filename: str = "dataset.csv",
    ) -> Optional[str]:
        """Answer factual CSV questions locally using exact pandas min/max/sum/mean/group-by ops."""
        if df.empty:
            return f"Dataset `{filename}` is empty."

        q_lower = (query or "").lower()
        mentioned = self._find_mentioned_columns(df, query)
        numeric_cols = [str(c) for c in df.select_dtypes(include=[np.number]).columns]
        cat_cols = [str(c) for c in df.columns if str(c) not in numeric_cols]

        target_num = next((c for c in mentioned if c in numeric_cols), None)
        if target_num is None and numeric_cols:
            non_id = [c for c in numeric_cols if c.lower() not in ("id", "index", "unnamed: 0")]
            target_num = non_id[0] if non_id else numeric_cols[0]

        target_cat = next((c for c in mentioned if c in cat_cols), None)
        if target_cat is None and cat_cols:
            target_cat = cat_cols[0]

        if re.search(r"\b(how\s+many\s+rows|row\s+count|total\s+rows)\b", q_lower):
            return f"`{filename}` has **{len(df)}** rows and **{len(df.columns)}** columns (`{', '.join(map(str, df.columns))}`)."

        if target_num and re.search(r"\b(highest|max|maximum|largest|top|peak|most)\b", q_lower):
            series = pd.to_numeric(df[target_num], errors="coerce").dropna()
            if not series.empty:
                if target_cat and target_cat in df.columns and re.search(
                    rf"\b(which|what)\s+{re.escape(target_cat.lower())}\b", q_lower
                ):
                    grouped = df.groupby(target_cat, dropna=True)[target_num].sum(numeric_only=True)
                    if not grouped.empty:
                        best_grp = grouped.idxmax()
                        best_val = self._safe_float(grouped.loc[best_grp], 4)
                        return (
                            f"In `{filename}`, `{best_grp}` has the highest `{target_num}` "
                            f"(total = **{best_val}**)."
                        )
                idx = series.idxmax()
                row = df.loc[idx]
                best_val = self._safe_float(row[target_num], 4)
                context_bits = ", ".join(
                    f"`{c}`: `{row[c]}`" for c in df.columns[:4] if str(c) != target_num
                )
                extra = f" ({context_bits})" if context_bits else ""
                return f"In `{filename}`, the highest `{target_num}` is **{best_val}**{extra}."

        if target_num and re.search(r"\b(lowest|min|minimum|smallest|least|bottom)\b", q_lower):
            series = pd.to_numeric(df[target_num], errors="coerce").dropna()
            if not series.empty:
                if target_cat and target_cat in df.columns and re.search(
                    rf"\b(which|what)\s+{re.escape(target_cat.lower())}\b", q_lower
                ):
                    grouped = df.groupby(target_cat, dropna=True)[target_num].sum(numeric_only=True)
                    if not grouped.empty:
                        low_grp = grouped.idxmin()
                        low_val = self._safe_float(grouped.loc[low_grp], 4)
                        return (
                            f"In `{filename}`, `{low_grp}` has the lowest `{target_num}` "
                            f"(total = **{low_val}**)."
                        )
                idx = series.idxmin()
                row = df.loc[idx]
                low_val = self._safe_float(row[target_num], 4)
                context_bits = ", ".join(
                    f"`{c}`: `{row[c]}`" for c in df.columns[:4] if str(c) != target_num
                )
                extra = f" ({context_bits})" if context_bits else ""
                return f"In `{filename}`, the lowest `{target_num}` is **{low_val}**{extra}."

        if target_num and re.search(r"\b(sum|total)\b", q_lower):
            total_val = self._safe_float(pd.to_numeric(df[target_num], errors="coerce").sum(), 4)
            return f"The total `{target_num}` in `{filename}` is **{total_val}**."

        if target_num and re.search(r"\b(mean|average|avg)\b", q_lower):
            mean_val = self._safe_float(pd.to_numeric(df[target_num], errors="coerce").mean(), 4)
            return f"The average `{target_num}` in `{filename}` is **{mean_val}**."

        if target_num and re.search(r"\bmedian\b", q_lower):
            med_val = self._safe_float(pd.to_numeric(df[target_num], errors="coerce").median(), 4)
            return f"The median `{target_num}` in `{filename}` is **{med_val}**."

        return None


_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_MATH_FUNCS = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "ceil": math.ceil,
    "floor": math.floor,
}
_SAFE_MATH_CONSTS = {"pi": math.pi, "e": math.e}


def _eval_math_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_MATH_CONSTS:
        return float(_SAFE_MATH_CONSTS[node.id])
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return float(_SAFE_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return float(_SAFE_UNARY_OPS[type(node.op)](_eval_math_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_MATH_FUNCS:
        args = [_eval_math_node(arg) for arg in node.args]
        return float(_SAFE_MATH_FUNCS[node.func.id](*args))
    raise ValueError("Unsupported math expression.")


def safe_eval_math(text: str) -> Optional[str]:
    """Safely evaluate basic arithmetic/math queries for local fallback responses."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None

    # Extract expression from prompts like "what is 12 * 8?" or "calculate (5 + 3) / 2"
    expr = re.sub(
        r"^(what\s+is|calculate|compute|evaluate|solve)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" ?=!.")
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/")

    # Require at least one digit and one operator or math function to avoid matching plain words.
    if not re.search(r"\d", expr) or not (
        re.search(r"[+\-*/%]", expr) or re.search(r"\b(sqrt|sin|cos|tan|log|abs|round)\b", expr)
    ):
        return None
    if len(expr) > 120:
        return None

    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval_math_node(tree)
        if math.isnan(result) or math.isinf(result):
            return None
        if result.is_integer():
            return str(int(result))
        return f"{round(result, 6):g}"
    except Exception:
        return None


def generate_offline_code_snippet(query: str) -> Optional[str]:
    """Return clean Python/SQL starter snippets for common offline coding queries."""
    q = (query or "").lower()
    if "palindrome" in q:
        return (
            "```python\n"
            "def is_palindrome(text: str) -> bool:\n"
            "    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n"
            "    return cleaned == cleaned[::-1]\n"
            "```\n"
            "Strips non-alphanumeric characters and compares the normalized string to its reverse."
        )
    if "fibonacci" in q:
        return (
            "```python\n"
            "def fibonacci(n: int) -> list[int]:\n"
            "    seq = []\n"
            "    a, b = 0, 1\n"
            "    for _ in range(max(0, n)):\n"
            "        seq.append(a)\n"
            "        a, b = b, a + b\n"
            "    return seq\n"
            "```\n"
            "Generates the first `n` Fibonacci numbers iteratively in $O(n)$ time."
        )
    if "binary search" in q:
        return (
            "```python\n"
            "def binary_search(nums: list[int], target: int) -> int:\n"
            "    left, right = 0, len(nums) - 1\n"
            "    while left <= right:\n"
            "        mid = (left + right) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        if nums[mid] < target:\n"
            "            left = mid + 1\n"
            "        else:\n"
            "            right = mid - 1\n"
            "    return -1\n"
            "```\n"
            "Returns the index of `target` in a sorted list in $O(\\log n)$ time, or `-1` if absent."
        )
    if "factorial" in q:
        return (
            "```python\n"
            "def factorial(n: int) -> int:\n"
            "    if n < 0:\n"
            "        raise ValueError('n must be non-negative')\n"
            "    res = 1\n"
            "    for i in range(2, n + 1):\n"
            "        res *= i\n"
            "    return res\n"
            "```\n"
            "Computes `n!` iteratively without recursion depth limits."
        )
    if "sql" in q or "select" in q or "group by" in q:
        return (
            "```sql\n"
            "SELECT category, COUNT(*) AS total_orders, SUM(revenue) AS total_revenue\n"
            "FROM sales\n"
            "GROUP BY category\n"
            "ORDER BY total_revenue DESC;\n"
            "```\n"
            "Aggregates row counts and revenue per category sorted from highest to lowest."
        )
    if "prime" in q:
        return (
            "```python\n"
            "def is_prime(n: int) -> bool:\n"
            "    if n < 2:\n"
            "        return False\n"
            "    for d in range(2, int(n ** 0.5) + 1):\n"
            "        if n % d == 0:\n"
            "            return False\n"
            "    return True\n"
            "```\n"
            "Checks divisibility up to `sqrt(n)` in $O(\\sqrt{n})$ time."
        )
    return None


_IST_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")
_OFFLINE_GREETING_RE = re.compile(
    r"^(hi+|hii+|hello+|hey+|heyy+|namaste|hola|yo+|sup|hiya|"
    r"good\s+(morning|afternoon|evening|night)|"
    r"kaise\s+(ho|hain)|kya\s+haal(?:\s+hai)?|how\s+are\s+you)"
    r"(\s+(bro|dude|mate|buddy|there|cortexai|ai|sir|maam|friend|all|everyone|bhai|yaar))?"
    r"[\s!?.,]*$",
    re.IGNORECASE,
)
_DATETIME_QUERY_RE = re.compile(
    r"\b("
    r"today'?s\s+date|todays\s+date|what'?s?\s+(?:is\s+)?(?:the\s+)?(?:date|day|time)|"
    r"current\s+(?:date|time)|time\s+(?:and\s+)?date|date\s+(?:and\s+)?time|"
    r"(?:date|time|day)\s+today|today\s+(?:date|day|time)|"
    r"which\s+(?:date|day)|tell\s+me\s+(?:the\s+)?(?:date|time|day)|"
    r"aaj\s+(?:ki|ka)\s+(?:taa?rikh|din|date|time|samay)|"
    r"kitne\s+baje|samay|taa?rikh"
    r")\b",
    re.IGNORECASE,
)


def get_ist_datetime_str() -> str:
    """Return the current date, day, and time formatted cleanly in IST (UTC+05:30)."""
    now_ist = datetime.now(_IST_TZ)
    return now_ist.strftime("%A, %d %B %Y at %I:%M %p (IST)")


def answer_general_offline(
    message: str,
    detected_lang: str = "en-IN",
    client_datetime: Optional[str] = None,
) -> Optional[str]:
    """Handle conversational greetings, IST date/day/time, and math offline cleanly."""
    cleaned = (message or "").strip()
    if not cleaned:
        return None
    q_lower = cleaned.lower()

    if _OFFLINE_GREETING_RE.fullmatch(q_lower):
        is_hinglish_greeting = any(tok in q_lower for tok in ("namaste", "kaise", "kya haal", "bhai", "yaar"))
        if detected_lang == "hi-IN" or is_hinglish_greeting:
            if "kaise" in q_lower or "kya haal" in q_lower:
                return "Namaste! Main bilkul theek hoon. Aaj main aapki kis tarah madad kar sakta hoon?"
            return "Namaste! Main CortexAI hoon — bataiye aaj main aapki kaise madad kar sakta hoon?"
        if "how are you" in q_lower:
            return "I'm doing great and ready to help! What would you like to work on today?"
        return "Hello! How can I help you today?"

    if re.search(r"\b(who\s+are\s+you|what\s+are\s+you|your\s+name|tum\s+kaun\s+ho|aap\s+kaun\s+ho)\b", q_lower):
        return (
            "Main CortexAI hoon — aapka hybrid RAG, Data Analytics, Weather, aur Coding Assistant."
            if detected_lang == "hi-IN"
            else "I'm CortexAI — your hybrid RAG, Data Analytics, Weather, and Coding assistant."
        )

    if _DATETIME_QUERY_RE.search(q_lower):
        now_str = (client_datetime or "").strip() or get_ist_datetime_str()
        return f"Abhi {now_str} hai." if detected_lang == "hi-IN" else f"It is currently {now_str}."

    math_answer = safe_eval_math(cleaned)
    if math_answer is not None:
        return (
            f"Iska jawab `{math_answer}` hai."
            if detected_lang == "hi-IN"
            else f"The result is `{math_answer}`."
        )

    return None
