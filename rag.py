"""Mini RAG local: embeddings y chat mediante Ollama, búsqueda vectorial con NumPy."""

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
STORAGE_DIR = PROJECT_DIR / "storage"


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Divide texto en fragmentos con solapamiento, intentando cortar en espacios."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("chunk_size debe ser > 0 y overlap entre 0 (incluido) y chunk_size (excluido).")
    clean = "\n".join(line.strip() for line in text.replace("\r\n", "\n").splitlines()).strip()
    clean = "\n".join(line for line in clean.splitlines() if line)
    if not clean:
        return []

    chunks: list[str] = []
    start, n = 0, len(clean)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            min_break = start + chunk_size // 2
            cut = max(clean.rfind("\n", min_break, end), clean.rfind(" ", min_break, end))
            if cut > start:
                end = cut
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def cosine_top_k(query: np.ndarray, matrix: np.ndarray, k: int = 4) -> list[tuple[int, float]]:
    """Devuelve (índice, similitud coseno) de los k vectores más parecidos."""
    if k <= 0 or len(matrix) == 0:
        return []
    q_norm = np.linalg.norm(query)
    m_norms = np.linalg.norm(matrix, axis=1)
    if q_norm == 0 or np.any(m_norms == 0):
        raise ValueError("No se puede calcular similitud coseno con vectores de norma cero.")
    scores = (matrix @ query) / (m_norms * q_norm)
    best = np.argsort(-scores)[:min(k, len(scores))]
    return [(int(index), float(scores[index])) for index in best]


def load_documents(docs_dir: Path) -> list[dict]:
    """Lee archivos .md y .txt y produce fragmentos con metadatos de origen."""
    files = sorted(
        p for p in docs_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    ) if docs_dir.exists() else []
    if not files:
        raise ValueError(f"No se encontraron archivos .md o .txt en: {docs_dir}")

    records: list[dict] = []
    for file in files:
        relative = file.relative_to(docs_dir).as_posix()
        for number, piece in enumerate(chunk_text(file.read_text(encoding="utf-8")), start=1):
            records.append({"source": relative, "chunk": number, "text": piece})
    return records


class OllamaClient:
    """Cliente mínimo para la API HTTP local de Ollama, sin paquetes adicionales."""

    def __init__(self, base_url: str = "http://localhost:11434", timeout: int = 180) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, endpoint: str, payload: dict) -> dict:
        request = urllib.request.Request(
            self.base_url + endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Ollama respondió HTTP {exc.code} en {endpoint}: {detail}. "
                "Comprueba que el modelo esté descargado con 'ollama list'."
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"No se pudo conectar con Ollama en {self.base_url}. "
                "Verifica que Ollama esté abierto o ejecuta 'ollama serve'."
            ) from exc

    def embed(self, texts: list[str], model: str) -> np.ndarray:
        response = self._post("/api/embed", {"model": model, "input": texts})
        vectors = response.get("embeddings")
        if not vectors or len(vectors) != len(texts):
            raise RuntimeError(f"Respuesta de embeddings inesperada del modelo '{model}'.")
        return np.asarray(vectors, dtype=np.float32)

    def chat(self, messages: list[dict], model: str, temperature: float = 0.2) -> str:
        response = self._post("/api/chat", {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        })
        content = response.get("message", {}).get("content", "").strip()
        if not content:
            raise RuntimeError(f"El modelo '{model}' devolvió una respuesta vacía.")
        return content


def save_index(records: list[dict], matrix: np.ndarray, embed_model: str, storage: Path = STORAGE_DIR) -> None:
    storage.mkdir(parents=True, exist_ok=True)
    np.save(storage / "embeddings.npy", matrix)
    (storage / "chunks.json").write_text(json.dumps({
        "embed_model": embed_model,
        "records": records,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def load_index(storage: Path = STORAGE_DIR) -> tuple[list[dict], np.ndarray, str]:
    chunks_path, vectors_path = storage / "chunks.json", storage / "embeddings.npy"
    if not chunks_path.exists() or not vectors_path.exists():
        raise ValueError("No existe el índice. Ejecuta primero: python rag.py index")
    data = json.loads(chunks_path.read_text(encoding="utf-8"))
    return data["records"], np.load(vectors_path), data["embed_model"]


def retrieve(question: str, client: OllamaClient, embed_model: str, top_k: int) -> list[tuple[dict, float]]:
    records, matrix, indexed_model = load_index()
    if embed_model != indexed_model:
        raise ValueError(
            f"El índice se creó con '{indexed_model}', no con '{embed_model}'. "
            "Usa el mismo --embed-model o vuelve a ejecutar 'python rag.py index'."
        )
    query_vector = client.embed([question], embed_model)[0]
    return [(records[i], score) for i, score in cosine_top_k(query_vector, matrix, top_k)]


def build_messages(question: str, hits: list[tuple[dict, float]]) -> list[dict]:
    context_blocks = [
        f"[Fuente {i}] Archivo: {hit['source']} (fragmento {hit['chunk']})\n{hit['text']}"
        for i, (hit, _) in enumerate(hits, start=1)
    ]
    context = "\n\n".join(context_blocks)
    system = (
        "Eres un asistente educativo que responde en español. Usa EXCLUSIVAMENTE el contexto proporcionado. "
        "OBLIGATORIO: incluye citas con el formato exacto [Fuente 1], [Fuente 2], etc. al final de las frases que uses. "
        "Ninguna afirmación sobre el contexto puede quedar sin su cita correspondiente. "
        "Si la respuesta no aparece en el contexto, dilo claramente en lugar de inventarla. "
        "No menciones etiquetas de fuentes que no estén en el contexto."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Pregunta: {question}\n\nContexto:\n{context}"},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG local con Ollama y NumPy sobre tus notas .md/.txt")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--embed-model", default="nomic-embed-text", help="Modelo de embeddings en Ollama.")
    common.add_argument("--ollama-url", default="http://localhost:11434")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", parents=[common], help="Indexar los documentos de docs/.")
    p_index.add_argument("--docs", type=Path, default=PROJECT_DIR / "docs")
    p_index.add_argument("--batch-size", type=int, default=16)

    p_search = sub.add_parser("search", parents=[common], help="Recuperar fragmentos SIN usar el LLM de chat.")
    p_search.add_argument("question")
    p_search.add_argument("--top-k", type=int, default=4)

    p_ask = sub.add_parser("ask", parents=[common], help="Recuperar fragmentos y responder con el LLM.")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int, default=4)
    p_ask.add_argument("--model", default="qwen2.5:3b", help="Modelo de chat instalado en Ollama.")

    args = parser.parse_args()
    client = OllamaClient(args.ollama_url)
    try:
        if args.command == "index":
            records = load_documents(args.docs)
            batches = []
            for start in range(0, len(records), args.batch_size):
                batch = records[start:start + args.batch_size]
                print(f"Generando embeddings: {min(start + args.batch_size, len(records))}/{len(records)}")
                batches.append(client.embed([r["text"] for r in batch], args.embed_model))
            matrix = np.vstack(batches)
            save_index(records, matrix, args.embed_model)
            print(f"Índice guardado en {STORAGE_DIR} ({len(records)} fragmentos, dimensión {matrix.shape[1]}).")
            return

        hits = retrieve(args.question, client, args.embed_model, args.top_k)
        print("\nFragmentos recuperados (modo búsqueda):")
        for rank, (hit, score) in enumerate(hits, start=1):
            preview = hit["text"][:180].replace("\n", " ")
            print(f"  [Fuente {rank}] {hit['source']} · fragmento {hit['chunk']} · similitud {score:.3f}\n     {preview}...")

        if args.command == "ask":
            print("\nRespuesta:\n")
            answer = client.chat(build_messages(args.question, hits), args.model)
            print(answer)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from exc


if __name__ == "__main__":
    main()
