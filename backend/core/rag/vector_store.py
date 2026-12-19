import os
import json
import re
import math
from typing import List, Dict, Any, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "knowledge")
PROTOCOLS_FILE = os.path.join(KNOWLEDGE_DIR, "ssv_protocols.json")


# Names of diseases as doctors type them, in any case ending. Word scores alone are not safe here: they
# gave the pleural effusion protocol for "Pnevmoniyada qanday antibiotik?".
DISEASE_NAMES = [re.compile(p) for p in (
    r"pnevmoni|пневмони|pneumoni|zotiljam",
    r"pnevmotoraks|пневмоторакс|pneumothora",
    r"o.?pka shish|от[её]к\w* л[её]гк|edema",
    r"atelekta|ателекта|atelecta",
    r"efuzi|plevral suyuq|выпот|effusion",
    r"\bsoo.?k|xobl|хобл|copd|obstrukti|обструктивн|obstructive",
    # No protocol in the knowledge base for these: better no answer than another disease's drugs
    r"kardiomegal|кардиомегал|cardiomegal",
    r"fibroz|фиброз|fibrosis",
    r"\bsil\b|\bsilni|tuberkul|туберкул|tubercul",
    r"saraton|\bрак(а|ом|е|у)?\b|опухол|cancer|tumou?r",
    r"qovurg.?a sin|перелом|fracture",
    r"yurak yetishmov|сердечн\w* недостаточ|heart failure",
    r"astma|астм|asthma",
    r"bronxit|бронхит|bronchit",
)]


def named_diseases(text: str) -> List[re.Pattern]:
    """The diseases that a text mentions by name."""
    return [p for p in DISEASE_NAMES if p.search((text or "").lower())]


def tokenize(text: str) -> List[str]:
    """Tokenize and normalize text into lowercase terms."""
    if not text:
        return []
    words = re.findall(r'\w+', text.lower())
    return [w for w in words if len(w) > 2]


class LocalVectorStore:
    """
    Offline Vector Store using TF-IDF & Cosine Similarity search over protocol documents.
    """

    def __init__(self, json_path: str = PROTOCOLS_FILE):
        self.json_path = json_path
        self.documents: List[Dict[str, Any]] = []
        self.vocab: Dict[str, int] = {}
        self.doc_vectors: List[Dict[str, float]] = []
        self.idf: Dict[str, float] = {}
        self.load_and_index()

    def load_and_index(self):
        """Load all JSON files in knowledge folder and build local inverted TF-IDF index."""
        self.documents = []
        if os.path.exists(KNOWLEDGE_DIR):
            for file_name in os.listdir(KNOWLEDGE_DIR):
                if file_name.endswith(".json"):
                    full_p = os.path.join(KNOWLEDGE_DIR, file_name)
                    try:
                        with open(full_p, "r", encoding="utf-8") as f:
                            docs = json.load(f)
                            if isinstance(docs, list):
                                self.documents.extend(docs)
                    except Exception:
                        pass
        elif os.path.exists(self.json_path):
            with open(self.json_path, "r", encoding="utf-8") as f:
                self.documents = json.load(f)

        num_docs = len(self.documents)
        if num_docs == 0:
            return

        # Calculate Term Frequency (TF) per doc and Document Frequency (DF)
        df: Dict[str, int] = {}
        tf_docs: List[Dict[str, float]] = []

        for doc in self.documents:
            full_text = f"{doc.get('disease', '')} {doc.get('title_uz', '')} {doc.get('title_ru', '')} {doc.get('title_en', '')} {doc.get('content_uz', '')} {doc.get('content_ru', '')} {doc.get('content_en', '')} {' '.join(doc.get('tags', []))}"
            tokens = tokenize(full_text)
            term_counts: Dict[str, int] = {}
            for t in tokens:
                term_counts[t] = term_counts.get(t, 0) + 1

            doc_tf: Dict[str, float] = {}
            total_terms = len(tokens) or 1
            for term, count in term_counts.items():
                doc_tf[term] = count / total_terms
                df[term] = df.get(term, 0) + 1

            tf_docs.append(doc_tf)

        # Calculate Inverse Document Frequency (IDF)
        for term, doc_freq in df.items():
            self.idf[term] = math.log((1 + num_docs) / (1 + doc_freq)) + 1.0

        # Build TF-IDF vectors
        self.doc_vectors = []
        for doc_tf in tf_docs:
            vector: Dict[str, float] = {}
            for term, tf_val in doc_tf.items():
                vector[term] = tf_val * self.idf.get(term, 1.0)
            self.doc_vectors.append(vector)

    def _vector_norm(self, vec: Dict[str, float]) -> float:
        return math.sqrt(sum(v * v for v in vec.values())) or 1.0

    def search(self, query: str, top_k: int = 2, lang: str = "uz") -> List[Tuple[Dict[str, Any], float]]:
        """
        Perform Cosine Similarity Vector Search for a query.
        Returns top-K matching protocols with similarity scores. If the query names a disease,
        only protocols of that disease can match.
        """
        query_tokens = tokenize(query)
        if not query_tokens or not self.documents:
            return []

        # Build query vector
        query_tf: Dict[str, float] = {}
        total = len(query_tokens)
        for t in query_tokens:
            query_tf[t] = query_tf.get(t, 0) + 1

        query_vec: Dict[str, float] = {}
        for term, count in query_tf.items():
            tf_val = count / total
            query_vec[term] = tf_val * self.idf.get(term, 1.0)

        q_norm = self._vector_norm(query_vec)

        # Cosine distance ranking
        named = named_diseases(query)
        results: List[Tuple[Dict[str, Any], float]] = []
        for idx, doc_vec in enumerate(self.doc_vectors):
            disease = self.documents[idx].get('disease', '')
            if named and not any(p.search(disease.lower()) for p in named):
                continue
            dot_product = sum(query_vec[t] * doc_vec[t] for t in query_vec if t in doc_vec)
            d_norm = self._vector_norm(doc_vec)
            sim_score = dot_product / (q_norm * d_norm)

            if named or sim_score > 0.01 or any(t in tokenize(disease) for t in query_tokens):
                results.append((self.documents[idx], sim_score))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]


# Singleton Local Vector Store Instance
_vector_store_instance = None


def get_vector_store() -> LocalVectorStore:
    global _vector_store_instance
    if _vector_store_instance is None:
        _vector_store_instance = LocalVectorStore()
    return _vector_store_instance
