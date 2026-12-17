"""Búsqueda híbrida en Qdrant: densa (OpenAI) + dispersa (BM25) fusionadas con RRF y luego reranker.

Flujo de `BuscadorHibrido.buscar`:
1. Embedding denso de la pregunta (OpenAI) y vector disperso BM25 (fastembed, idioma español).
2. Qdrant Query API: dos `prefetch` (denso y BM25) con los filtros del usuario, fusión RRF.
3. Reranker cross-encoder multilingüe (fastembed) sobre los candidatos; se devuelven los `k` mejores.

El Worker de ingesta reutiliza los mismos nombres de vectores y modelos (ver `crear_coleccion`).

Si la colección solo tiene un vector denso (p. ej. sin nombre, creada con langchain-qdrant),
se detecta automáticamente y se usa búsqueda densa + reranker.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field

from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient, models

from farmacia.config import Settings, settings as default_settings


@dataclass
class Fragmento:
    texto: str
    seccion: str
    subseccion: str
    tipo: str
    tabla_titulo: str
    fuente: str
    score_hibrido: float
    score_rerank: float | None = None
    metadata: dict = field(default_factory=dict)

    def como_cita(self) -> dict:
        return {
            "fuente": self.fuente,
            "seccion": self.seccion,
            "subseccion": self.subseccion,
            "tipo": self.tipo,
            "tabla_titulo": self.tabla_titulo,
            "score_hibrido": round(self.score_hibrido, 4),
            "score_rerank": None if self.score_rerank is None else round(self.score_rerank, 4),
            "texto": self.texto,
        }


def crear_cliente_qdrant(cfg: Settings = default_settings) -> QdrantClient:
    return QdrantClient(url=cfg.qdrant_url, api_key=cfg.qdrant_api_key, timeout=30)


def crear_embeddings_densos(cfg: Settings = default_settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=cfg.embedding_model,
        api_key=cfg.openai_api_key,
        max_retries=cfg.llm_max_retries,
        request_timeout=cfg.llm_timeout,
    )


def crear_modelo_disperso(cfg: Settings = default_settings):
    from fastembed import SparseTextEmbedding

    kwargs = {"model_name": cfg.sparse_model, "cache_dir": cfg.models_cache_dir}
    if cfg.sparse_model == "Qdrant/bm25":
        kwargs["language"] = cfg.sparse_language
    return SparseTextEmbedding(**kwargs)


def crear_coleccion(client: QdrantClient, cfg: Settings = default_settings, recrear: bool = False) -> None:
    """Crea la colección híbrida (vector denso + disperso BM25 con IDF) e índices de payload."""
    if client.collection_exists(cfg.qdrant_collection):
        if not recrear:
            return
        client.delete_collection(cfg.qdrant_collection)

    client.create_collection(
        collection_name=cfg.qdrant_collection,
        vectors_config={
            cfg.dense_vector_name: models.VectorParams(size=cfg.embedding_dim, distance=models.Distance.COSINE),
        },
        sparse_vectors_config={
            cfg.sparse_vector_name: models.SparseVectorParams(modifier=models.Modifier.IDF),
        },
    )
    for campo in ("metadata.seccion", "metadata.tipo"):
        client.create_payload_index(
            collection_name=cfg.qdrant_collection,
            field_name=campo,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


class BuscadorHibrido:
    def __init__(self, cfg: Settings = default_settings) -> None:
        self.cfg = cfg
        self.client = crear_cliente_qdrant(cfg)
        self.densos = crear_embeddings_densos(cfg)
        self._disperso = None
        self._reranker = None
        self._esquema: tuple[str | None, bool] | None = None
        self._lock = threading.Lock()

    # Los modelos locales se cargan una sola vez (descarga inicial en MODELS_CACHE_DIR).
    @property
    def disperso(self):
        if self._disperso is None:
            with self._lock:
                if self._disperso is None:
                    self._disperso = crear_modelo_disperso(self.cfg)
        return self._disperso

    @property
    def reranker(self):
        if not self.cfg.reranker_enabled:
            return None
        if self._reranker is None:
            with self._lock:
                if self._reranker is None:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder

                    self._reranker = TextCrossEncoder(
                        model_name=self.cfg.reranker_model, cache_dir=self.cfg.models_cache_dir
                    )
        return self._reranker

    def calentar(self) -> None:
        """Precarga los modelos locales para que la primera consulta no pague la descarga."""
        if not self.coleccion_disponible() or self.esquema()[1]:
            _ = self.disperso
        _ = self.reranker

    def esquema(self) -> tuple[str | None, bool]:
        """(nombre del vector denso o None si no tiene nombre, ¿tiene vector BM25?) de la colección."""
        if self._esquema is None:
            params = self.client.get_collection(self.cfg.qdrant_collection).config.params
            vectores = params.vectors
            if isinstance(vectores, dict):
                denso = self.cfg.dense_vector_name if self.cfg.dense_vector_name in vectores else next(iter(vectores))
            else:
                denso = None  # vector único sin nombre
            hibrido = self.cfg.sparse_vector_name in (params.sparse_vectors or {})
            self._esquema = (denso, hibrido)
        return self._esquema

    def coleccion_disponible(self) -> bool:
        return self.client.collection_exists(self.cfg.qdrant_collection)

    @staticmethod
    def _filtro(tipos: list[str] | None, secciones: list[str] | None) -> models.Filter | None:
        condiciones = []
        if tipos:
            condiciones.append(models.FieldCondition(key="metadata.tipo", match=models.MatchAny(any=tipos)))
        if secciones:
            condiciones.append(models.FieldCondition(key="metadata.seccion", match=models.MatchAny(any=secciones)))
        return models.Filter(must=condiciones) if condiciones else None

    def buscar(
        self,
        consulta: str,
        k: int = 4,
        tipos: list[str] | None = None,
        secciones: list[str] | None = None,
    ) -> list[Fragmento]:
        cfg = self.cfg
        filtro = self._filtro(tipos, secciones)
        n_candidatos = max(cfg.hybrid_prefetch_k, k)

        vector_denso = self.densos.embed_query(consulta)
        nombre_denso, hibrido = self.esquema()

        if hibrido:
            disperso = next(iter(self.disperso.query_embed(consulta)))
            vector_disperso = models.SparseVector(
                indices=disperso.indices.tolist(), values=disperso.values.tolist()
            )
            respuesta = self.client.query_points(
                collection_name=cfg.qdrant_collection,
                prefetch=[
                    models.Prefetch(query=vector_denso, using=nombre_denso, limit=n_candidatos, filter=filtro),
                    models.Prefetch(query=vector_disperso, using=cfg.sparse_vector_name, limit=n_candidatos, filter=filtro),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=n_candidatos,
                with_payload=True,
            )
        else:
            # Colección solo densa: búsqueda vectorial y luego reranker.
            respuesta = self.client.query_points(
                collection_name=cfg.qdrant_collection,
                query=vector_denso,
                using=nombre_denso,
                query_filter=filtro,
                limit=n_candidatos,
                with_payload=True,
            )

        fragmentos = []
        for punto in respuesta.points:
            payload = punto.payload or {}
            meta = payload.get("metadata", {}) or {}
            fragmentos.append(
                Fragmento(
                    texto=payload.get("page_content", ""),
                    seccion=meta.get("seccion", "Sin sección"),
                    subseccion=meta.get("subseccion", ""),
                    tipo=meta.get("tipo", "texto"),
                    tabla_titulo=meta.get("tabla_titulo", ""),
                    fuente=meta.get("source", cfg.qdrant_collection),
                    score_hibrido=float(punto.score),
                    metadata=meta,
                )
            )

        reranker = self.reranker
        if reranker is not None and fragmentos:
            scores = list(reranker.rerank(consulta, [f.texto for f in fragmentos]))
            for frag, score in zip(fragmentos, scores):
                frag.score_rerank = float(score)
            fragmentos.sort(key=lambda f: f.score_rerank, reverse=True)

        return fragmentos[:k]

    def secciones(self) -> list[str]:
        """Valores distintos de `metadata.seccion` (para los filtros de la UI)."""
        if not self.coleccion_disponible():
            return []
        resultado = self.client.facet(
            collection_name=self.cfg.qdrant_collection, key="metadata.seccion", limit=200
        )
        def orden_natural(texto: str):
            return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", texto)]

        return sorted((str(hit.value) for hit in resultado.hits), key=orden_natural)
