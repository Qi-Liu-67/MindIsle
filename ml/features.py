"""特征与解释：jieba 分词 + TF-IDF，词级 n-gram 可直接映射回原文位置。

方案 6.2 算法与解释要求：线性模型用“特征值 × 权重”解释贡献，
因此这里刻意不使用纯字符特征，保证解释单元是词或短语。
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_JIEBA_READY = False


def _ensure_jieba() -> None:
    global _JIEBA_READY
    if _JIEBA_READY:
        return
    import jieba

    jieba.setLogLevel(60)  # 关闭词典加载日志，日志只写任务编号与错误码（6.3）
    jieba.initialize()
    _JIEBA_READY = True


def tokenize_spans(text: str) -> list[tuple[str, int, int]]:
    """分词并返回 (词, 起, 止)，止为开区间，可回标原文。"""
    _ensure_jieba()
    import jieba

    out = []
    for word, start, end in jieba.tokenize(text):
        if word.strip():
            out.append((word, start, end))
    return out


def tokenize(text: str) -> list[str]:
    """向量化用的 tokenizer，与 tokenize_spans 共用同一套切分结果。"""
    return [w for w, _, _ in tokenize_spans(text)]


def build_vectorizer(
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.9,
    max_features: int | None = None,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    return TfidfVectorizer(
        tokenizer=tokenize,
        token_pattern=None,
        lowercase=False,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        norm="l2",
        dtype=np.float32,
    )


class TextFeatures:
    """词级 + 字符级 TF-IDF 拼接。

    词级块负责可读的解释（词可回标原文位置），字符级块补足未登录词与口语变形，
    短文本上比单一词级特征更稳。解释只取词级块，避免出现半截字符片段。
    """

    def __init__(
        self,
        min_df: int = 2,
        max_df: float = 0.9,
        max_features: int = 300_000,
        word_ngram: tuple[int, int] = (1, 2),
        char_ngram: tuple[int, int] = (2, 3),
        use_char: bool = True,
    ) -> None:
        self.use_char = use_char
        self.word = build_vectorizer(
            ngram_range=word_ngram, min_df=min_df, max_df=max_df, max_features=max_features
        )
        self.char = (
            TfidfVectorizer(
                analyzer="char",
                ngram_range=char_ngram,
                min_df=3,
                max_df=0.95,
                sublinear_tf=True,
                max_features=max_features,
                norm="l2",
                dtype=np.float32,
            )
            if use_char
            else None
        )
        self.word_dim = 0
        self.char_dim = 0

    def fit_transform(self, texts: list[str]):
        from scipy.sparse import hstack

        word_matrix = self.word.fit_transform(texts)
        self.word_dim = word_matrix.shape[1]
        if self.char is None:
            return word_matrix.tocsr()
        char_matrix = self.char.fit_transform(texts)
        self.char_dim = char_matrix.shape[1]
        return hstack([word_matrix, char_matrix]).tocsr()

    def transform(self, texts: list[str]):
        from scipy.sparse import hstack

        word_matrix = self.word.transform(texts)
        if self.char is None:
            return word_matrix.tocsr()
        return hstack([word_matrix, self.char.transform(texts)]).tocsr()

    def word_matrix(self, texts: list[str]):
        return self.word.transform(texts)

    @property
    def dim(self) -> int:
        return self.word_dim + self.char_dim



def ngram_span_map(text: str, ngram_range: tuple[int, int]) -> dict[str, tuple[int, int]]:
    """把向量化器产出的 n-gram 特征名映射回原文偏移，同名多次出现取首处。"""
    tokens = tokenize_spans(text)
    lo, hi = ngram_range
    spans: dict[str, tuple[int, int]] = {}
    for i in range(len(tokens)):
        for n in range(lo, hi + 1):
            if i + n > len(tokens):
                break
            key = " ".join(t for t, _, _ in tokens[i : i + n])
            if key not in spans:
                spans[key] = (tokens[i][1], tokens[i + n - 1][2])
    return spans


def top_contributions(
    vectorizer: TfidfVectorizer,
    coef: np.ndarray,
    text: str,
    top_k: int = 8,
) -> list[dict]:
    """线性模型贡献词：贡献 = TF-IDF 值 × 权重，正值支持预测类别。"""
    matrix = vectorizer.transform([text])
    names = vectorizer.get_feature_names_out()
    weights = np.asarray(coef).ravel()
    spans = ngram_span_map(text, vectorizer.ngram_range)
    items = []
    for idx in matrix.indices:
        term = names[idx]
        start, end = spans.get(term, (-1, -1))
        items.append(
            {
                "term": term,
                "start": int(start),
                "end": int(end),
                "contribution": round(float(matrix[0, idx] * weights[idx]), 6),
            }
        )
    items.sort(key=lambda d: -d["contribution"])
    positive = [d for d in items if d["contribution"] > 0][:top_k]
    negative = [d for d in items if d["contribution"] < 0][:top_k]
    return positive + negative


def feature_probe(vectorizer: TfidfVectorizer, coef: np.ndarray, top_k: int = 15) -> dict:
    """训练后自检：权重绝对值最大的特征，用于判断模型是否学到合理线索。"""
    names = vectorizer.get_feature_names_out()
    weights = np.asarray(coef).ravel()
    order = np.argsort(weights)
    return {
        "strongest_positive": [names[i] for i in order[::-1][:top_k]],
        "strongest_negative": [names[i] for i in order[:top_k]],
    }
