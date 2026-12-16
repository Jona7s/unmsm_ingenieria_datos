"""Worker de ingesta: .docx -> chunks -> vectores densos (OpenAI) + dispersos (BM25) -> Qdrant.

Uso (dentro del contenedor o desde backend/):
    python -m farmacia.worker.ingest --docx /data/Trabajo_final_Machine_learning.docx --recrear

Las llamadas quedan trazadas en LangSmith (proyecto LANGSMITH_PROJECT) si la traza está activa.
"""

from __future__ import annotations

import argparse
import os
import re
import uuid
from typing import Iterator

from docx import Document as DocxDocument
from docx.document import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable
from qdrant_client import models

from farmacia.config import configurar_langsmith, settings
from farmacia.retrieval import (
    crear_cliente_qdrant,
    crear_coleccion,
    crear_embeddings_densos,
    crear_modelo_disperso,
)

LOTE = 64


# ------------------------------------------------------------------ parsing
def iter_block_items(parent) -> Iterator[Paragraph | Table]:
    """Itera sobre párrafos y tablas del .docx respetando el orden de aparición."""
    parent_elm = parent.element.body if isinstance(parent, Document) else parent._tc
    for child in parent_elm.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield Table(child, parent)


def table_to_markdown(table: Table) -> str:
    rows = []
    for row in table.rows:
        cells = [re.sub(r"\s+", " ", cell.text).strip() for cell in row.cells]
        rows.append("| " + " | ".join(cells) + " |")
    if len(rows) > 1:
        rows.insert(1, "| " + " | ".join(["---"] * len(table.rows[0].cells)) + " |")
    return "\n".join(rows)


@traceable(name="ingesta.parsear_docx", run_type="parser")
def parse_docx_with_structure(file_path: str) -> list[LCDocument]:
    """Agrupa el contenido por secciones y mantiene las tablas íntegras con su título."""
    doc = DocxDocument(file_path)
    section_pattern = re.compile(r"^(\d+)(\.\d+)?\.?\s+[A-ZÁÉÍÓÚÑ]")
    table_title_pattern = re.compile(r"^Tabla\s+\d+", re.IGNORECASE)
    fuente = os.path.basename(file_path)

    current_section = "Título y Resumen"
    current_subsection = ""
    blocks: list[LCDocument] = []
    buffer_text: list[str] = []
    pending_table_header = ""

    def flush_buffer() -> None:
        content = "\n\n".join(buffer_text).strip()
        if content:
            blocks.append(
                LCDocument(
                    page_content=content,
                    metadata={
                        "source": fuente,
                        "seccion": current_section,
                        "subseccion": current_subsection,
                        "tipo": "texto",
                    },
                )
            )
        buffer_text.clear()

    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue
            # Encabezados: estilos de Word (Heading 1/2, Título 1/2) o numeración "5." / "5.2".
            estilo = (block.style.name if block.style is not None else "").lower()
            nivel = None
            if estilo.startswith(("heading 1", "título 1", "titulo 1")):
                nivel = 1
            elif estilo.startswith(("heading 2", "título 2", "titulo 2", "heading 3", "título 3")):
                nivel = 2
            elif len(text) < 120 and (match := section_pattern.match(text)):
                nivel = 2 if match.group(2) else 1
            if nivel is not None:
                flush_buffer()
                if nivel == 1:
                    current_section = text
                    current_subsection = ""
                else:
                    current_subsection = text
                continue
            if table_title_pattern.match(text):
                flush_buffer()
                pending_table_header = text
                continue
            if pending_table_header and "\n" not in pending_table_header:
                pending_table_header += f": {text}"
                continue
            buffer_text.append(text)
        else:
            flush_buffer()
            md_table = table_to_markdown(block)
            blocks.append(
                LCDocument(
                    page_content=f"{pending_table_header}\n\n{md_table}" if pending_table_header else md_table,
                    metadata={
                        "source": fuente,
                        "seccion": current_section,
                        "subseccion": current_subsection,
                        "tipo": "tabla",
                        "tabla_titulo": pending_table_header,
                    },
                )
            )
            pending_table_header = ""

    flush_buffer()
    return blocks


@traceable(name="ingesta.chunking", run_type="chain")
def chunk_documents(raw_docs: list[LCDocument]) -> list[LCDocument]:
    """Divide textos largos con solapamiento; las tablas se mantienen completas."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, separators=["\n\n", "\n", ". ", " ", ""]
    )
    final_chunks: list[LCDocument] = []
    for doc in raw_docs:
        prefix = f"[{doc.metadata['seccion']}"
        if doc.metadata.get("subseccion"):
            prefix += f" > {doc.metadata['subseccion']}"
        prefix += "]\n"
        if doc.metadata.get("tipo") == "tabla":
            doc.page_content = prefix + doc.page_content
            final_chunks.append(doc)
        else:
            for s in splitter.split_documents([doc]):
                s.page_content = prefix + s.page_content
                final_chunks.append(s)
    return final_chunks


# ------------------------------------------------------------------ indexing
@traceable(name="ingesta.indexar_qdrant", run_type="chain")
def ingest_to_qdrant(chunks: list[LCDocument], recrear: bool) -> int:
    client = crear_cliente_qdrant()
    crear_coleccion(client, recrear=recrear)
    densos = crear_embeddings_densos()
    disperso = crear_modelo_disperso()

    total = 0
    for i in range(0, len(chunks), LOTE):
        lote = chunks[i : i + LOTE]
        textos = [c.page_content for c in lote]
        vectores_densos = densos.embed_documents(textos)
        vectores_dispersos = list(disperso.embed(textos))

        puntos = [
            models.PointStruct(
                # ID determinista: re-ejecutar la ingesta actualiza en vez de duplicar.
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.metadata.get('source')}::{c.page_content}")),
                vector={
                    settings.dense_vector_name: vd,
                    settings.sparse_vector_name: models.SparseVector(
                        indices=vs.indices.tolist(), values=vs.values.tolist()
                    ),
                },
                payload={"page_content": c.page_content, "metadata": c.metadata},
            )
            for c, vd, vs in zip(lote, vectores_densos, vectores_dispersos)
        ]
        client.upsert(collection_name=settings.qdrant_collection, points=puntos, wait=True)
        total += len(puntos)
        print(f"  {total}/{len(chunks)} chunks indexados")
    return total


@traceable(name="worker_ingesta_documentos", run_type="chain")
def ejecutar(docx_path: str, recrear: bool) -> int:
    raw = parse_docx_with_structure(docx_path)
    chunks = chunk_documents(raw)
    print(f"Bloques extraídos: {len(raw)} | Chunks finales: {len(chunks)}")
    return ingest_to_qdrant(chunks, recrear=recrear)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta híbrida (densa + BM25) en Qdrant")
    parser.add_argument("--docx", default=os.environ.get("INGEST_DOCX", "/data/Trabajo_final_Machine_learning.docx"))
    parser.add_argument("--recrear", action="store_true", help="Elimina y vuelve a crear la colección")
    args = parser.parse_args()

    trazas = configurar_langsmith()
    print(f"Qdrant: {settings.qdrant_url} | colección: {settings.qdrant_collection} | LangSmith: {trazas}")
    total = ejecutar(args.docx, args.recrear)
    print(f"Ingesta completada: {total} chunks en '{settings.qdrant_collection}'.")


if __name__ == "__main__":
    main()
