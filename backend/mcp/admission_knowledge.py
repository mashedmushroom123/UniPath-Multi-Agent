"""UniPath 留学申请知识库数据层。

P1 只负责 admission_knowledge 的文档 CRUD、分块和检索数据结构。
聊天 RAG 仍由 RAG_ENABLED=false 和 api.main._should_use_knowledge() 关闭。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import uuid
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import chromadb

logger = logging.getLogger(__name__)


DOCUMENT_FIELDS = (
    "title", "university", "programme", "country", "degree", "intake",
    "document_type", "source_url", "source_type", "retrieved_at", "language",
)

FILTER_FIELDS = {
    "university", "programme", "country", "degree", "intake",
    "document_type", "source_type", "language",
}
SOURCE_QUALITY = {
    "government": 1.0, "official": 0.9, "university_pdf": 0.8,
    "user_provided": 0.4, "manual": 0.2,
}
FRESHNESS_WINDOWS = {
    "deadline": (180, 365), "tuition": (180, 365), "scholarship": (180, 365),
    "entry_requirements": (180, 365), "language_requirements": (180, 365),
    "programme_overview": (365, 730), "curriculum": (365, 730),
    "writing_requirement": (365, 730), "general_guidance": (180, 365),
    "visa": (90, 180), "other": (180, 365),
}


class KnowledgeBaseError(Exception):
    """知识库业务异常基类。"""


class KnowledgeUnavailableError(KnowledgeBaseError):
    pass


class DocumentNotFoundError(KnowledgeBaseError):
    pass


class DocumentConflictError(KnowledgeBaseError):
    def __init__(self, message: str, document_id: str, reason: str):
        super().__init__(message)
        self.document_id = document_id
        self.reason = reason


class AdmissionKnowledgeBase:
    DEFAULT_COLLECTION_NAME = "admission_knowledge"

    def __init__(
        self,
        chroma_host: str = "localhost",
        chroma_port: int = 8000,
        chroma_path: str = "./data/chroma",
        collection_name: str = DEFAULT_COLLECTION_NAME,
        storage_mode: str = "server",
        load_default_docs: bool = False,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
    ):
        self.collection_name = collection_name or self.DEFAULT_COLLECTION_NAME
        self.storage_mode = (storage_mode or "server").strip().lower()
        self.chunk_size = max(200, min(int(chunk_size), 4000))
        self.chunk_overlap = max(0, min(int(chunk_overlap), self.chunk_size // 3))
        self.available = False
        self.error_summary = ""
        self._collection = None
        self._use_server = False

        try:
            if self.storage_mode == "local":
                self._client = chromadb.PersistentClient(
                    path=chroma_path,
                    settings=chromadb.Settings(anonymized_telemetry=False),
                )
            else:
                self._client = chromadb.HttpClient(
                    host=chroma_host,
                    port=chroma_port,
                    settings=chromadb.Settings(anonymized_telemetry=False),
                )
                self._client.heartbeat()
                self._use_server = True

            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "UniPath admission knowledge", "hnsw:space": "cosine"},
            )
            self.available = True
            logger.info(
                "RAG storage connected: storage_mode=%s host=%s port=%s collection=%s total_chunks=%s",
                self.storage_mode,
                chroma_host if self._use_server else "local",
                chroma_port if self._use_server else "n/a",
                self.collection_name,
                self._collection.count(),
            )

            # 默认不自动加载任何文档；资料必须经过显式校验和导入。
            if load_default_docs:
                logger.warning("load_default_docs 已忽略；UniPath 不自动导入任何默认知识")
        except Exception as ex:
            self.error_summary = self._safe_error(ex)
            logger.error(
                "RAG storage unavailable: storage_mode=%s host=%s port=%s collection=%s error=%s",
                self.storage_mode,
                chroma_host,
                chroma_port,
                self.collection_name,
                self.error_summary,
            )
            # server 模式绝不创建本地同名 collection。auto 仅保留 P0 兼容能力。
            if self.storage_mode == "auto":
                try:
                    self._client = chromadb.PersistentClient(
                        path=chroma_path,
                        settings=chromadb.Settings(anonymized_telemetry=False),
                    )
                    self._collection = self._client.get_or_create_collection(name=self.collection_name)
                    self.available = True
                    self.storage_mode = "local"
                    self.error_summary = ""
                except Exception as fallback_ex:
                    self.error_summary = self._safe_error(fallback_ex)

    # ── 文档 CRUD ───────────────────────────────────────────────────────────

    def create_document(self, document: Dict[str, Any]) -> Dict[str, Any]:
        self._require_available()
        normalized = self._normalize_document(document)
        content_hash = self._content_hash(normalized)
        business_key = self._business_key(normalized)
        self._raise_if_conflict(content_hash, business_key)

        now = self._now()
        document_id = str(uuid.uuid4())
        chunks = self._chunk_text(normalized["content"])
        ids, docs, metas = self._build_chunk_records(
            document_id, normalized, chunks, content_hash, business_key, now, now
        )
        self._collection.add(ids=ids, documents=docs, metadatas=metas)
        return {"document_id": document_id, "added_chunks": len(ids)}

    async def create_document_async(self, document: Dict[str, Any]) -> Dict[str, Any]:
        return await asyncio.to_thread(self.create_document, document)

    async def create_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """逐篇处理，确保批量调用可以分别报告成功、重复和失败。"""
        results = []
        for index, document in enumerate(documents):
            try:
                created = await self.create_document_async(document)
                results.append({"index": index, "status": "created", **created})
            except DocumentConflictError as ex:
                results.append({
                    "index": index,
                    "status": "conflict",
                    "reason": ex.reason,
                    "message": str(ex),
                    "existing_document_id": ex.document_id,
                })
            except Exception as ex:
                results.append({"index": index, "status": "failed", "message": self._safe_error(ex)})
        return results

    def list_documents(
        self,
        limit: int = 20,
        offset: int = 0,
        filters: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        self._require_available()
        records = self._all_records()
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for record in records:
            doc_id = str(record["metadata"].get("document_id", ""))
            if doc_id:
                grouped.setdefault(doc_id, []).append(record)

        items = []
        for document_id, chunks in grouped.items():
            chunks.sort(key=lambda item: int(item["metadata"].get("chunk_index", 0)))
            meta = chunks[0]["metadata"]
            if not self._matches_filters(meta, filters or {}):
                continue
            content = self._merge_chunks([item["document"] for item in chunks])
            items.append(self._document_summary(document_id, meta, content, len(chunks)))

        items.sort(key=lambda item: (item["updated_at"], item["document_id"]), reverse=True)
        total = len(items)
        return {"items": items[offset:offset + limit], "total": total, "limit": limit, "offset": offset}

    async def list_documents_async(self, **kwargs) -> Dict[str, Any]:
        return await asyncio.to_thread(self.list_documents, **kwargs)

    def get_document(self, document_id: str) -> Dict[str, Any]:
        self._require_available()
        records = self._records_for_document(document_id)
        if not records:
            raise DocumentNotFoundError(f"文档不存在: {document_id}")
        records.sort(key=lambda item: int(item["metadata"].get("chunk_index", 0)))
        meta = records[0]["metadata"]
        content = self._merge_chunks([item["document"] for item in records])
        return {
            "document_id": document_id,
            "title": meta.get("title", ""),
            "content": content,
            "metadata": self._public_metadata(meta),
            "content_hash": meta.get("content_hash", ""),
            "chunk_count": len(records),
            "chunks": [
                {
                    "chunk_id": item["id"],
                    "chunk_index": int(item["metadata"].get("chunk_index", 0)),
                    "content_preview": item["document"][:240],
                }
                for item in records
            ],
            "created_at": meta.get("created_at", ""),
            "updated_at": meta.get("updated_at", ""),
        }

    async def get_document_async(self, document_id: str) -> Dict[str, Any]:
        return await asyncio.to_thread(self.get_document, document_id)

    def update_document(self, document_id: str, document: Dict[str, Any]) -> Dict[str, Any]:
        self._require_available()
        old_records = self._records_for_document(document_id)
        if not old_records:
            raise DocumentNotFoundError(f"文档不存在: {document_id}")

        normalized = self._normalize_document(document)
        content_hash = self._content_hash(normalized)
        business_key = self._business_key(normalized)
        self._raise_if_conflict(content_hash, business_key, exclude_document_id=document_id)
        created_at = str(old_records[0]["metadata"].get("created_at", self._now()))
        updated_at = self._now()
        chunks = self._chunk_text(normalized["content"])
        new_ids, new_docs, new_metas = self._build_chunk_records(
            document_id, normalized, chunks, content_hash, business_key, created_at, updated_at
        )

        old_ids = [item["id"] for item in old_records]
        try:
            self._collection.delete(ids=old_ids)
            self._collection.add(ids=new_ids, documents=new_docs, metadatas=new_metas)
        except Exception:
            # 尽力回滚：先移除可能写入的新 chunks，再恢复完整旧快照。
            try:
                self._collection.delete(ids=new_ids)
            except Exception:
                pass
            try:
                self._collection.add(
                    ids=old_ids,
                    documents=[item["document"] for item in old_records],
                    metadatas=[item["metadata"] for item in old_records],
                )
            except Exception as rollback_ex:
                logger.critical("知识文档更新回滚失败: %s", self._safe_error(rollback_ex))
            raise

        return {"document_id": document_id, "updated_chunks": len(new_ids), "updated_at": updated_at}

    async def update_document_async(self, document_id: str, document: Dict[str, Any]) -> Dict[str, Any]:
        return await asyncio.to_thread(self.update_document, document_id, document)

    def delete_document(self, document_id: str) -> int:
        self._require_available()
        records = self._records_for_document(document_id)
        if not records:
            raise DocumentNotFoundError(f"文档不存在: {document_id}")
        ids = [item["id"] for item in records]
        self._collection.delete(ids=ids)
        return len(ids)

    async def delete_document_async(self, document_id: str) -> int:
        return await asyncio.to_thread(self.delete_document, document_id)

    @property
    def chunk_count(self) -> int:
        return self._collection.count() if self.available and self._collection is not None else 0

    @property
    def document_count(self) -> int:
        if not self.available or self._collection is None:
            return 0
        return len({
            str(meta.get("document_id", ""))
            for meta in (self._collection.get(include=["metadatas"]).get("metadatas") or [])
            if meta.get("document_id")
        })

    @property
    def doc_count(self) -> int:
        """V1 兼容字段：表示 chunk 数。"""
        return self.chunk_count

    async def doc_count_async(self) -> int:
        return await asyncio.to_thread(lambda: self.chunk_count)

    # ── 检索 ────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        if not self.available or self._collection is None or self.chunk_count == 0:
            return []
        where = self._build_chroma_where(filters or {})
        kwargs: Dict[str, Any] = {
            "query_texts": [query],
            "n_results": min(top_k, self.chunk_count),
        }
        if where:
            kwargs["where"] = where
        results = self._collection.query(**kwargs)
        items = []
        if results.get("documents") and results["documents"][0]:
            for chunk_id, doc, meta, dist in zip(
                results["ids"][0], results["documents"][0],
                results["metadatas"][0], results["distances"][0],
            ):
                raw_distance = float(dist)
                items.append({
                    "chunk_id": chunk_id,
                    "document_id": meta.get("document_id", ""),
                    "title": meta.get("title", ""),
                    "content": doc,
                    "similarity_score": round(self._clamp(1.0 - raw_distance), 4),
                    "raw_distance": round(raw_distance, 6),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    **{field: meta.get(field, "") for field in DOCUMENT_FIELDS if field != "title"},
                })
        return items

    async def search_async(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        return await asyncio.to_thread(self.search, query, top_k, filters)

    async def search_handler(self, params: Dict[str, Any], context: Any) -> List[Dict[str, Any]]:
        return await self.search_async(
            params.get("query", ""),
            top_k=int(params.get("top_k", 5)),
            filters=params.get("filters") or {},
        )

    def build_search_response(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int,
        requested_intake: str = "",
        min_similarity: float = 0.40,
        today: Optional[date] = None,
    ) -> Dict[str, Any]:
        """执行阈值、来源质量、intake、时效和来源去重治理。"""
        if not self.available:
            return self.unavailable_search_response(query)
        today = today or datetime.now(timezone.utc).date()
        total_candidates = len(candidates)
        governed = []
        for item in candidates:
            similarity = self._clamp(float(item.get("similarity_score", 0.0)))
            if similarity < min_similarity:
                continue
            source_type = str(item.get("source_type", "manual"))
            source_quality = SOURCE_QUALITY.get(source_type, 0.0)
            final_score = self._clamp(similarity * 0.9 + source_quality * 0.1)
            governed.append({
                **item,
                "similarity_score": round(similarity, 4),
                "source_quality": round(source_quality, 2),
                "final_score": round(final_score, 4),
                "is_verified": self._is_verified(item),
                "intake_status": self._intake_status(requested_intake, str(item.get("intake", ""))),
                "freshness_status": self._freshness_status(
                    str(item.get("retrieved_at", "")),
                    str(item.get("document_type", "other")),
                    today,
                ),
            })

        governed.sort(key=lambda item: item["final_score"], reverse=True)
        per_document: Dict[str, int] = {}
        results = []
        for item in governed:
            document_id = str(item.get("document_id", ""))
            if per_document.get(document_id, 0) >= 2:
                continue
            per_document[document_id] = per_document.get(document_id, 0) + 1
            results.append(item)
            if len(results) >= top_k:
                break

        sources_by_id: Dict[str, Dict[str, Any]] = {}
        for item in results:
            document_id = str(item.get("document_id", ""))
            source = sources_by_id.get(document_id)
            if source is None or item["final_score"] > source["highest_score"]:
                sources_by_id[document_id] = {
                    "document_id": document_id,
                    "title": item.get("title", ""),
                    "university": item.get("university", ""),
                    "programme": item.get("programme", ""),
                    "intake": item.get("intake", ""),
                    "document_type": item.get("document_type", ""),
                    "source_url": item.get("source_url", ""),
                    "source_type": item.get("source_type", ""),
                    "retrieved_at": item.get("retrieved_at", ""),
                    "highest_score": item["final_score"],
                    "is_verified": item["is_verified"],
                }
        sources = sorted(sources_by_id.values(), key=lambda item: item["highest_score"], reverse=True)
        rag_status, warning = self._overall_status(results, requested_intake)
        return {
            "query": query,
            "rag_status": rag_status,
            "knowledge_warning": warning,
            "results": results,
            "sources": sources,
            "total_candidates": total_candidates,
            "returned_count": len(results),
        }

    @staticmethod
    def unavailable_search_response(query: str) -> Dict[str, Any]:
        return {
            "query": query,
            "rag_status": "unavailable",
            "knowledge_warning": "留学知识库暂时不可用，请稍后重试。",
            "results": [],
            "sources": [],
            "total_candidates": 0,
            "returned_count": 0,
        }

    def status(self) -> Dict[str, Any]:
        return {
            "rag_available": self.available,
            "rag_storage_mode": self.storage_mode,
            "rag_collection": self.collection_name,
            "distance_space": "cosine",
            "embedding_model": "chroma-default/all-MiniLM-L6-v2",
            "document_count": self.document_count,
            "chunk_count": self.chunk_count,
            "error": self.error_summary if not self.available else "",
        }

    # ── 分块、哈希和内部方法 ────────────────────────────────────────────────

    def _chunk_text(self, text: str) -> List[str]:
        """按字符数分块，不把字符数冒充 token 数。

        先保留 Markdown 标题、列表项和表格行等行级单元；长行再按中英文句子切分，
        极长句最后硬切。相邻块加入少量字符 overlap。
        """
        text = self._normalize_content(text)
        if not text:
            return []

        units: List[str] = []
        for line in text.splitlines(keepends=True):
            if not line.strip():
                if units and not units[-1].endswith("\n\n"):
                    units[-1] = units[-1].rstrip("\n") + "\n\n"
                continue
            if len(line) <= self.chunk_size:
                units.append(line)
                continue
            sentences = re.split(r"(?<=[。！？.!?])(?=\s|[A-Z\u4e00-\u9fff])", line)
            for sentence in sentences:
                while len(sentence) > self.chunk_size:
                    units.append(sentence[:self.chunk_size])
                    sentence = sentence[self.chunk_size:]
                if sentence:
                    units.append(sentence)

        base_chunks: List[str] = []
        current = ""
        for unit in units:
            if current and len(current) + len(unit) > self.chunk_size:
                if current.strip():
                    base_chunks.append(current.rstrip())
                current = unit
            else:
                current += unit
        if current.strip():
            base_chunks.append(current.rstrip())

        chunks: List[str] = []
        for index, chunk in enumerate(base_chunks):
            if index > 0 and self.chunk_overlap:
                prefix = base_chunks[index - 1][-self.chunk_overlap:]
                chunk = prefix + chunk
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    def _build_chunk_records(
        self,
        document_id: str,
        document: Dict[str, str],
        chunks: List[str],
        content_hash: str,
        business_key: str,
        created_at: str,
        updated_at: str,
    ) -> tuple[List[str], List[str], List[Dict[str, Any]]]:
        total = len(chunks)
        ids, docs, metas = [], [], []
        for index, chunk in enumerate(chunks):
            chunk_hash = hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:16]
            chunk_id = f"{document_id}:{index}:{chunk_hash}"
            metadata: Dict[str, Any] = {
                field: str(document.get(field, "")) for field in DOCUMENT_FIELDS
            }
            metadata.update({
                f"filter_{field}": self._normalize_filter_value(document.get(field, ""))
                for field in FILTER_FIELDS
            })
            metadata.update({
                "document_id": document_id,
                "chunk_index": index,
                "total_chunks": total,
                "content_hash": content_hash,
                "business_key": business_key,
                "created_at": created_at,
                "updated_at": updated_at,
            })
            ids.append(chunk_id)
            docs.append(chunk)
            metas.append(metadata)
        return ids, docs, metas

    def _normalize_document(self, document: Dict[str, Any]) -> Dict[str, str]:
        normalized = {field: str(document.get(field, "") or "").strip() for field in DOCUMENT_FIELDS}
        normalized["content"] = self._normalize_content(str(document.get("content", "") or ""))
        return normalized

    @staticmethod
    def _normalize_content(content: str) -> str:
        return content.replace("\r\n", "\n").replace("\r", "\n").strip()

    def _content_hash(self, document: Dict[str, str]) -> str:
        payload = {field: document.get(field, "") for field in DOCUMENT_FIELDS}
        payload["content"] = document["content"]
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _business_key(self, document: Dict[str, str]) -> str:
        source_url = document.get("source_url", "").strip().rstrip("/").casefold()
        if not source_url:
            return ""
        values = [
            source_url,
            document.get("university", "").casefold(),
            document.get("programme", "").casefold(),
            document.get("intake", "").casefold(),
            document.get("document_type", "").casefold(),
        ]
        return hashlib.sha256("|".join(values).encode("utf-8")).hexdigest()

    def _raise_if_conflict(
        self,
        content_hash: str,
        business_key: str,
        exclude_document_id: str = "",
    ) -> None:
        for field, value, reason, message in (
            ("content_hash", content_hash, "content_hash", "完全相同的文档已经存在"),
            ("business_key", business_key, "business_key", "同一来源和申请批次的资料已经存在，请使用 PUT 更新"),
        ):
            if not value:
                continue
            result = self._collection.get(where={field: value}, include=["metadatas"], limit=1)
            metas = result.get("metadatas") or []
            if metas:
                existing_id = str(metas[0].get("document_id", ""))
                if existing_id and existing_id != exclude_document_id:
                    raise DocumentConflictError(message, existing_id, reason)

    def _records_for_document(self, document_id: str) -> List[Dict[str, Any]]:
        result = self._collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )
        return self._records_from_get(result)

    def _all_records(self) -> List[Dict[str, Any]]:
        return self._records_from_get(self._collection.get(include=["documents", "metadatas"]))

    @staticmethod
    def _records_from_get(result: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [
            {"id": item_id, "document": document, "metadata": metadata}
            for item_id, document, metadata in zip(
                result.get("ids") or [], result.get("documents") or [], result.get("metadatas") or []
            )
        ]

    def _merge_chunks(self, chunks: List[str]) -> str:
        if not chunks:
            return ""
        merged = chunks[0]
        for chunk in chunks[1:]:
            overlap = min(self.chunk_overlap, len(merged), len(chunk))
            while overlap > 0 and not merged.endswith(chunk[:overlap]):
                overlap -= 1
            merged += chunk[overlap:]
        return merged.strip()

    @staticmethod
    def _matches_filters(meta: Dict[str, Any], filters: Dict[str, str]) -> bool:
        for field, expected in filters.items():
            if expected and str(meta.get(field, "")).casefold() != str(expected).strip().casefold():
                return False
        return True

    def _build_chroma_where(self, filters: Dict[str, str]) -> Dict[str, Any]:
        conditions = []
        for field, value in filters.items():
            if field not in FILTER_FIELDS or not str(value).strip():
                continue
            conditions.append({f"filter_{field}": self._normalize_filter_value(value)})
        if not conditions:
            return {}
        return conditions[0] if len(conditions) == 1 else {"$and": conditions}

    @staticmethod
    def _normalize_filter_value(value: Any) -> str:
        return " ".join(str(value or "").strip().casefold().split())

    @staticmethod
    def _clamp(value: float) -> float:
        return max(0.0, min(1.0, value))

    @staticmethod
    def _is_verified(item: Dict[str, Any]) -> bool:
        source_type = str(item.get("source_type", "")).casefold()
        if source_type not in {"government", "official", "university_pdf"}:
            return False
        parsed = urlparse(str(item.get("source_url", "")))
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return False
        if not str(item.get("title", "")).strip() or not str(item.get("retrieved_at", "")).strip():
            return False
        if source_type in {"official", "university_pdf"}:
            return bool(str(item.get("university", "")).strip() or str(item.get("programme", "")).strip())
        return True

    @staticmethod
    def _intake_status(requested: str, document_intake: str) -> str:
        requested = requested.strip().casefold()
        document_intake = document_intake.strip().casefold()
        if not requested:
            return "unknown"
        if document_intake in {"general", "rolling", "all", "全年", "滚动"}:
            return "general"
        if not document_intake:
            return "unknown"
        if requested == document_intake:
            return "matched"
        requested_year = re.search(r"(?:19|20)\d{2}", requested)
        document_year = re.search(r"(?:19|20)\d{2}", document_intake)
        if requested_year and document_year:
            return "matched" if requested_year.group() == document_year.group() else "mismatched"
        return "unknown"

    @staticmethod
    def _freshness_status(retrieved_at: str, document_type: str, today: date) -> str:
        try:
            retrieved = date.fromisoformat(retrieved_at.strip()[:10])
        except (TypeError, ValueError):
            return "unknown"
        age_days = max(0, (today - retrieved).days)
        fresh_days, stale_days = FRESHNESS_WINDOWS.get(
            document_type.casefold(), FRESHNESS_WINDOWS["other"]
        )
        if age_days <= fresh_days:
            return "fresh"
        if age_days <= stale_days:
            return "aging"
        return "stale"

    @staticmethod
    def _overall_status(results: List[Dict[str, Any]], requested_intake: str) -> tuple[str, str]:
        if not results:
            return "insufficient", "知识库中没有找到达到可信度门槛的资料，请核对学校官网。"
        verified = [item for item in results if item.get("is_verified")]
        if not verified:
            return "unverified", "结果仅来自未核验资料，不能视为学校或政府官方信息。"
        if requested_intake and all(item.get("intake_status") == "mismatched" for item in verified):
            return "stale", "找到的官方资料与目标入学年份不一致，请查询当前批次官网。"
        if all(item.get("freshness_status") == "stale" for item in verified):
            return "stale", "找到的官方资料可能已经过期，请在官网确认最新要求。"
        if any(item.get("freshness_status") in {"aging", "unknown"} for item in verified):
            return "grounded", "部分资料更新时间较早或未知，重要要求请再次核对官网。"
        return "grounded", "回答可基于下列已核验来源；录取要求仍以学校或政府最新页面为准。"

    def _document_summary(self, document_id: str, meta: Dict[str, Any], content: str, count: int) -> Dict[str, Any]:
        return {
            "document_id": document_id,
            "title": meta.get("title", ""),
            "metadata": self._public_metadata(meta),
            "chunk_count": count,
            "content_preview": content[:300],
            "created_at": meta.get("created_at", ""),
            "updated_at": meta.get("updated_at", ""),
        }

    @staticmethod
    def _public_metadata(meta: Dict[str, Any]) -> Dict[str, str]:
        return {field: str(meta.get(field, "")) for field in DOCUMENT_FIELDS if field != "title"}

    def _require_available(self) -> None:
        if not self.available or self._collection is None:
            raise KnowledgeUnavailableError(self.error_summary or "RAG storage unavailable")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _safe_error(ex: Exception) -> str:
        return f"{type(ex).__name__}: {str(ex)[:240]}"
