import numpy as np
from typing import List, Tuple
from dataclasses import dataclass
from FlagEmbedding import BGEM3FlagModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

def step(msg: str):
    print(f"[进度] {msg}", flush=True)


def build_dataset() -> Tuple[List[str], List[int]]:
    pos = [
        "这家店服务态度很好，下次还会再来",
        "手机续航很给力，用了一天还有电",
        "课程内容深入浅出，讲解非常清晰",
        "客服响应很及时，问题解决得很快",
        "电影节奏紧凑，剧情很吸引人",
        "新功能确实提升了效率，值得推荐",
        "物流很快，包装也很仔细",
        "界面美观易用，上手体验不错",
        "产品质量稳定，使用体验很舒服",
        "这次升级明显更顺畅了，几乎没有卡顿",
        "设计很人性化，细节考虑到位",
        "价格合理，性价比很高",
        "同类产品里表现最稳定的一款",
        "团队配合顺畅，交付很准时",
        "客服非常耐心，体验非常好",
    ]

    neg = [
        "这家店态度很差，再也不会来了",
        "手机一天就没电，续航太一般",
        "课程讲得很混乱，完全听不明白",
        "客服回复很慢，问题一直拖着不解决",
        "电影拖沓冗长，看得很疲惫",
        "新功能反而打扰流程，效率更低了",
        "物流慢，包装也不结实",
        "界面复杂难用，操作很费劲",
        "产品质量不稳定，经常出问题",
        "升级之后更卡了，还频繁闪退",
        "设计不合理，很多步骤太繁琐",
        "价格虚高，完全不值这个钱",
        "对比下来表现很一般，问题不少",
        "合作很混乱，交付一再延期",
        "客服敷衍了事，体验很糟糕",
    ]

    texts = pos + neg
    labels = [1] * len(pos) + [0] * len(neg)
    return texts, labels


@dataclass
class SentimentModel:
    embed_model_name: str = "BAAI/bge-m3"
    use_fp16: bool = True
    max_length: int = 512

    def __post_init__(self):
        self.embedder = BGEM3FlagModel(self.embed_model_name, use_fp16=self.use_fp16)
        self.clf = LogisticRegression(max_iter=1000)

    def encode(self, texts: List[str]) -> np.ndarray:
        out = self.embedder.encode(texts, batch_size=16, max_length=self.max_length, return_dense=True)
        return np.array(out["dense_vecs"])  # shape: (n, d)

    def fit(self, texts: List[str], labels: List[int]):
        X = self.encode(texts)
        y = np.array(labels)
        self.clf.fit(X, y)

    def predict(self, texts: List[str]) -> List[int]:
        X = self.encode(texts)
        return self.clf.predict(X).tolist()

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        X = self.encode(texts)
        return self.clf.predict_proba(X)


def main():
    step("准备数据集")
    texts, labels = build_dataset()
    print(f"样本总数: {len(texts)} 积极: {sum(labels)} 消极: {len(labels) - sum(labels)}")

    step("初始化模型 BGE-M3 与逻辑回归")
    model = SentimentModel(use_fp16=False)

    step("开始训练（向量提取与拟合）")
    model.fit(texts, labels)
    step("训练完成")

    step("评估训练集表现")
    print(classification_report(labels, model.predict(texts), digits=4))

    step("预测新句子")
    test_sentences = [
        "总体体验不错，细节处理到位",
        "售后很差，问题推来推去",
        "页面加载很快，交互反馈及时",
        "功能太复杂，上手成本高",
    ]
    preds = model.predict(test_sentences)
    prob = model.predict_proba(test_sentences)
    for t, p, pr in zip(test_sentences, preds, prob):
        label = "积极" if p == 1 else "消极"
        print(f"句子: {t}\n预测: {label} 概率: 消极={pr[0]:.3f} 积极={pr[1]:.3f}\n")


if __name__ == "__main__":
    main()
