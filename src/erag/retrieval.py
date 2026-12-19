"""Hybrid retrieval: BM25 (bm25s) + dense bge-small with FAISS, fused by reciprocal rank fusion.
Queries are built from the question text only; answer options are never used."""
import os

# bm25s imports jax when it is installed (as on Colab), and jax then reserves about 75% of the GPU.
# Keeping jax on the CPU leaves the GPU to the embedding model and the LLM.
os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np  # noqa: E402


class HybridRetriever:
    def __init__(self, corpus_df, cfg, index_dir, device=None):
        import bm25s
        import faiss
        import Stemmer
        from sentence_transformers import SentenceTransformer

        self.df = corpus_df
        self.cfg = cfg
        os.makedirs(index_dir, exist_ok=True)
        self.stemmer = Stemmer.Stemmer("english")
        self._bm25s = bm25s

        tag = f"n{len(corpus_df)}"
        bm25_dir = os.path.join(index_dir, f"bm25_{tag}")
        if os.path.exists(os.path.join(bm25_dir, "params.index.json")):
            self.bm25 = bm25s.BM25.load(bm25_dir)
        else:
            tokens = bm25s.tokenize(corpus_df["contents"].tolist(), stopwords="en",
                                    stemmer=self.stemmer, show_progress=False)
            self.bm25 = bm25s.BM25()
            self.bm25.index(tokens, show_progress=False)
            self.bm25.save(bm25_dir)

        self.encoder = SentenceTransformer(cfg.embed_name, device=device)
        if device == "cuda":
            self.encoder.half()          # fp16 on the T4: half the memory, same ranking quality
        emb_path = os.path.join(index_dir, f"bge_{tag}.npy")
        if os.path.exists(emb_path):
            emb = np.load(emb_path)
        else:
            emb = self._encode_corpus_resumable(corpus_df["contents"].tolist(), index_dir, tag)
            np.save(emb_path + ".tmp.npy", emb)
            os.replace(emb_path + ".tmp.npy", emb_path)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        if device == "cuda":
            import torch
            torch.cuda.empty_cache()     # leave the GPU free for the LLM

    def _encode_corpus_resumable(self, texts, index_dir, tag, chunk=10000, batch_size=32):
        """Encodes the corpus in chunks saved to disk, so a disconnect does not lose the work.
        batch_size=32 keeps GPU memory use low."""
        part_dir = os.path.join(index_dir, f"bge_{tag}_parts")
        os.makedirs(part_dir, exist_ok=True)
        parts = []
        for start in range(0, len(texts), chunk):
            p = os.path.join(part_dir, f"{start:07d}.npy")
            if not os.path.exists(p):
                e = self.encoder.encode(texts[start:start + chunk], batch_size=batch_size,
                                        normalize_embeddings=True, show_progress_bar=False,
                                        convert_to_numpy=True).astype("float32")
                np.save(p + ".tmp.npy", e)
                os.replace(p + ".tmp.npy", p)
                print(f"embedded {min(start + chunk, len(texts))}/{len(texts)} passages", flush=True)
            parts.append(np.load(p))
        return np.concatenate(parts, axis=0)

    def _bm25_rank(self, query, n):
        q = self._bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer,
                                 show_progress=False)
        docs, _ = self.bm25.retrieve(q, k=n, show_progress=False)
        return [int(d) for d in docs[0]]

    def _dense_rank(self, query, n):
        v = self.encoder.encode([self.cfg.bge_query_prefix + query],
                                normalize_embeddings=True, convert_to_numpy=True)
        _, idx = self.index.search(v.astype("float32"), n)
        return [int(i) for i in idx[0] if i >= 0]

    def ranked_lists(self, query):
        n = self.cfg.candidates_per_retriever
        return [self._bm25_rank(query, n), self._dense_rank(query, n)]

    def fuse(self, lists, k):
        scores = {}
        for lst in lists:
            for rank, doc in enumerate(lst):
                scores[doc] = scores.get(doc, 0.0) + 1.0 / (self.cfg.rrf_k + rank + 1)
        top = sorted(scores, key=lambda d: (-scores[d], d))[:k]
        return top

    def passages(self, doc_idx):
        rows = self.df.iloc[doc_idx]
        return [{"row": int(i), "id": r["id"], "title": r["title"], "content": r["content"]}
                for i, (_, r) in zip(doc_idx, rows.iterrows())]
