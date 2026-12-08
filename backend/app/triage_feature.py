"""TF-IDF 情感分类器：正面/负面/中性 + 低置信度转人工复核 + 反馈重训练。

复核按办理编号（feedback.id）定位，不按文本定位：同一段文本可以产生多条
预测，每条处理各算各的。复核提交是幂等的——第一次采用当时的标签字典版本，
后续重复提交（包括回执丢失后的恢复）返回同一份回执，不会改写字典或重复入样。
训练采纳与近期列表是两条独立链路：读列表只补列表，只有显式的采纳动作才会
写入训练样本。
"""

from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
from math import log, sqrt
import os
from pathlib import Path
import re
import sqlite3
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/triage", tags=["情感分类"])

# 情感分类样本库：涵盖不同行业的真实舆情表述
SAMPLES = {
    "正面": [
        "新产品发布后市场反响热烈，用户好评如潮",
        "公司财报显示同比增长，利润大幅提升",
        "客服响应速度获得消费者一致认可",
        "品牌形象持续提升，美誉度达到历史新高",
        "公益捐赠活动获得社会各界广泛赞誉",
        "技术创新成果荣获行业大奖，引领发展",
        "员工满意度调查结果优异，团队士气高涨",
        "合作伙伴点赞产品质量和服务水平",
        "产品质量通过国际权威认证，出口额增长",
        "粉丝社群活跃度持续攀升，口碑传播效应明显",
    ],
    "负面": [
        "用户投诉产品质量问题，退货率大幅增加",
        "数据泄露事件引发公众担忧和信任危机",
        "客服投诉激增处理缓慢用户强烈不满",
        "产品缺陷导致安全事故公司紧急召回",
        "高管不当言论引发网络声讨和抵制",
        "虚假宣传被监管部门调查处罚",
        "薪资拖欠引发员工集体维权行动",
        "环保违规被曝光企业形象严重受损",
        "供应链断裂导致交付延迟客户大规模流失",
        "涉及不正当竞争被同行起诉索赔",
    ],
    "中性": [
        "公司发布新产品技术白皮书供行业参考",
        "行业研究报告分析市场格局和发展趋势",
        "企业参加行业展会展示最新解决方案",
        "政策解读分析相关法规对企业的影响",
        "季度市场调研报告发布行业景气指数",
        "技术标准更新企业需调整合规策略",
        "行业论坛讨论数字化转型的实践案例",
        "宏观经济数据公布市场观望情绪浓厚",
        "企业发布可持续发展报告和ESG评级",
        "行业协会换届选举产生新一届理事会",
    ],
}

# 第一版标签字典：同名标签对应的接手组。字典切换只影响切换之后产生的预测，
# 已经开始确认的旧预测继续使用它创建时采用的版本。
DEFAULT_MAPPING = {
    "正面": "正面复核组",
    "负面": "负面复核组",
    "中性": "中性复核组",
}
FALLBACK_GROUP = "综合复核组"


class SentimentInput(BaseModel):
    text: str = Field(min_length=2, max_length=1500, pattern=r"\S")


class SentimentReview(BaseModel):
    label: str
    confidence_correction: float | None = None


class DictionarySwitch(BaseModel):
    mapping: dict[str, str]
    version: int | None = None
    note: str | None = None


class TrainingAdopt(BaseModel):
    label: str | None = None
    dictionary_version: int | None = None


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def path() -> Path:
    target = Path(os.environ.get("TRIAGE_DB", "runtime/triage.sqlite3"))
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def connect():
    # 显式事务由各写入路径用 BEGIN IMMEDIATE 管理；自动提交模式下不会因为
    # 建表语句残留一个隐式事务，避免「transaction within transaction」。
    db = sqlite3.connect(path(), timeout=10, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute(
        "CREATE TABLE IF NOT EXISTS feedback ("
        "id INTEGER PRIMARY KEY, "
        "text TEXT NOT NULL, "
        "suggested TEXT, "
        "score REAL, "
        "example TEXT, "
        "reviewed TEXT, "
        "confidence_correction REAL, "
        "dictionary_version INTEGER, "
        "handling_group TEXT, "
        "review_seq INTEGER, "
        "reviewed_at TEXT, "
        "trained INTEGER NOT NULL DEFAULT 0, "
        "trained_at TEXT)"
    )
    columns = {row["name"] for row in db.execute("PRAGMA table_info(feedback)")}
    for name, definition in [
        ("dictionary_version", "INTEGER"),
        ("handling_group", "TEXT"),
        ("review_seq", "INTEGER"),
        ("reviewed_at", "TEXT"),
        ("trained", "INTEGER NOT NULL DEFAULT 0"),
        ("trained_at", "TEXT"),
    ]:
        if name not in columns:
            db.execute(f"ALTER TABLE feedback ADD COLUMN {name} {definition}")
    db.execute(
        "CREATE TABLE IF NOT EXISTS dictionary_versions ("
        "version INTEGER PRIMARY KEY, "
        "mapping TEXT NOT NULL, "
        "activated_at TEXT NOT NULL, "
        "note TEXT)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS training_samples ("
        "feedback_id INTEGER PRIMARY KEY, "
        "text TEXT NOT NULL, "
        "label TEXT NOT NULL, "
        "handling_group TEXT, "
        "dictionary_version INTEGER, "
        "adopted_at TEXT NOT NULL)"
    )
    db.execute(
        "INSERT OR IGNORE INTO dictionary_versions(version,mapping,activated_at,note) "
        "VALUES(1,?,?,?)",
        (json.dumps(DEFAULT_MAPPING, ensure_ascii=False), now_iso(), "初始字典"),
    )
    return db


def tokens(text):
    chunks = re.findall(r"[㐀-鿿]+|[a-z0-9]+", text.lower())
    return Counter(
        token
        for chunk in chunks
        for token in (
            [chunk]
            if chunk.isascii() or len(chunk) == 1
            else [chunk[i : i + 2] for i in range(len(chunk) - 1)]
        )
    )


def classify(text, examples):
    documents = [tokens(sample) for _, sample in examples]
    frequency = Counter(term for doc in documents for term in doc)

    def vector(counts):
        return {
            t: (1 + log(n)) * (1 + log((1 + len(documents)) / (1 + frequency[t])))
            for t, n in counts.items()
        }

    query = vector(tokens(text))
    query_norm = sqrt(sum(v * v for v in query.values()))
    scores = {}
    for (label, sample), doc in zip(examples, documents):
        vec = vector(doc)
        denom = query_norm * sqrt(sum(v * v for v in vec.values()))
        sim = sum(v * vec.get(t, 0) for t, v in query.items()) / denom if denom else 0
        if label not in scores or sim > scores[label][0]:
            scores[label] = (sim, sample)
    ranked = sorted(scores, key=lambda label: scores[label][0], reverse=True)
    best = ranked[0]
    score, sample = scores[best]
    runner_up = scores[ranked[1]][0] if len(ranked) > 1 else 0.0
    # 情感分类阈值：正面/负面区分度要求更高
    certain = score >= 0.15 and score - runner_up >= 0.04
    return (best if certain else None, round(score, 4), sample if score else None)


def detect_keywords(text, keyword_list):
    """关键词命中检测和加权评分"""
    hits = []
    total_weight = 0.0
    for kw in keyword_list:
        if kw.get("关键词", "") and kw["关键词"] in text:
            try:
                weight = float(kw.get("权重", 1))
            except (ValueError, TypeError):
                weight = 1.0
            hits.append({"keyword": kw["关键词"], "weight": weight, "category": kw.get("所属类别", "")})
            total_weight += weight
    return {"hits": hits, "total_weight": total_weight, "hit_count": len(hits)}


def check_alert_rules(sentiment, score, keyword_hits):
    """预警规则引擎：根据情感和关键词命中判定预警等级"""
    level = "无"
    reasons = []
    # 负面情感+高置信度 → 高级别预警
    if sentiment == "负面" and score >= 0.3:
        level = "高"
        reasons.append("负面情感高置信度")
    # 关键词命中权重高
    if keyword_hits.get("total_weight", 0) >= 2.0:
        if level == "无":
            level = "中"
        elif level == "中":
            level = "高"
        reasons.append(f"关键词命中权重{keyword_hits['total_weight']:.1f}")
    # 低置信度
    if score < 0.15:
        if level == "无":
            level = "低"
        reasons.append("低置信度需人工研判")
    return {"level": level, "reasons": reasons, "need_review": score < 0.15}


def current_dictionary(db) -> tuple[int, dict[str, str], str]:
    row = db.execute(
        "SELECT version,mapping,activated_at FROM dictionary_versions "
        "ORDER BY version DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return 1, dict(DEFAULT_MAPPING), ""
    return row["version"], json.loads(row["mapping"]), row["activated_at"]


def dictionary_mapping(db, version: int | None) -> dict[str, str]:
    if version is None:
        return current_dictionary(db)[1]
    row = db.execute(
        "SELECT mapping FROM dictionary_versions WHERE version=?", (version,)
    ).fetchone()
    if row is None:
        return current_dictionary(db)[1]
    return json.loads(row["mapping"])


def label_options(mapping: dict[str, str], *extra: str | None) -> list[str]:
    options = list(SAMPLES)
    for label in [*mapping, *extra]:
        if label and label not in options:
            options.append(label)
    return options


def known_labels(db) -> set[str]:
    labels = set(SAMPLES)
    for row in db.execute("SELECT mapping FROM dictionary_versions"):
        labels.update(json.loads(row["mapping"]))
    for row in db.execute("SELECT reviewed FROM feedback WHERE reviewed IS NOT NULL"):
        if row["reviewed"]:
            labels.add(row["reviewed"])
    return labels


def row_dictionary_version(row) -> int:
    try:
        return int(row["dictionary_version"] or 1)
    except (KeyError, TypeError, ValueError):
        return 1


def case_no(item_id: int) -> str:
    return str(item_id)


def feedback_payload(db, row) -> dict:
    version = row_dictionary_version(row)
    mapping = dictionary_mapping(db, version)
    reviewed = row["reviewed"]
    group = row["handling_group"] if "handling_group" in row.keys() else None
    if reviewed and not group:
        group = mapping.get(reviewed, FALLBACK_GROUP)
    return dict(
        id=row["id"],
        case_no=case_no(row["id"]),
        text=row["text"],
        suggested=row["suggested"],
        score=row["score"],
        example=row["example"],
        reviewed=reviewed,
        confidence_correction=row["confidence_correction"],
        dictionary_version=version,
        dictionary=mapping,
        handling_group=group,
        review_seq=row["review_seq"] if "review_seq" in row.keys() else None,
        reviewed_at=row["reviewed_at"] if "reviewed_at" in row.keys() else None,
        trained=bool(row["trained"]) if "trained" in row.keys() else False,
        trained_at=row["trained_at"] if "trained_at" in row.keys() else None,
        label_options=label_options(mapping, reviewed),
    )


@router.post("/predict")
def predict(item: SentimentInput):
    text = item.text.strip()
    if len(text) < 2:
        raise HTTPException(422, "请至少输入两个字符")
    with closing(connect()) as db, db:
        version, mapping, _ = current_dictionary(db)
        base = [(k, s) for k, samples in SAMPLES.items() for s in samples]
        corpus = {sample: label for label, sample in base}
        for row in db.execute(
            "SELECT text,reviewed FROM feedback WHERE reviewed IS NOT NULL ORDER BY id"
        ):
            corpus[row["text"]] = row["reviewed"]
        sentiment, score, source = classify(text, [(k, s) for s, k in corpus.items()])
        cursor = db.execute(
            "INSERT INTO feedback(text,suggested,score,example,dictionary_version,handling_group,trained) "
            "VALUES(?,?,?,?,?,?,0)",
            (text, sentiment, score, source, version, mapping.get(sentiment) if sentiment else None),
        )
        item_id = cursor.lastrowid
        row = db.execute("SELECT * FROM feedback WHERE id=?", (item_id,)).fetchone()
        payload = feedback_payload(db, row)
        payload["confidence_correction"] = None
        return payload


@router.post("/predict/batch")
def predict_batch(texts: list[str]):
    """批量情感分析"""
    results = []
    for text in texts:
        results.append(predict(SentimentInput(text=text)))
    return {"total": len(results), "results": results}


def recent_delay_seconds() -> float:
    """仅供演示/压测时间线：TRIAGE_RECENT_DELAY_MS 可让历史列表响应变慢。"""
    try:
        return max(0.0, float(os.environ.get("TRIAGE_RECENT_DELAY_MS", "0")) / 1000)
    except ValueError:
        return 0.0


@router.get("/recent")
def recent():
    delay = recent_delay_seconds()
    if delay:
        # 模拟历史服务抖动；预测链路完全不受这条延迟影响。
        time.sleep(delay)
    with closing(connect()) as db:
        items = [
            feedback_payload(db, r)
            for r in db.execute("SELECT * FROM feedback ORDER BY id DESC LIMIT 50")
        ]
        version, mapping, activated_at = current_dictionary(db)
        # 兼容已有的人工标签：旧字典下确认过的标签仍出现在候选里。
        existing_reviews = [item["reviewed"] for item in items if item["reviewed"]]
        # 统计分布
        stats = {"正面": 0, "负面": 0, "中性": 0, "未确定": 0}
        for item in items:
            label = item.get("reviewed") or item.get("suggested") or "未确定"
            if label in stats:
                stats[label] += 1
            else:
                stats["未确定"] += 1
        return {
            # 保留原有 labels 契约（基础情感类别），人工标签放在 label_options。
            "labels": list(SAMPLES),
            "label_options": label_options(mapping, *existing_reviews),
            "dictionary_version": version,
            "dictionary": mapping,
            "dictionary_activated_at": activated_at,
            "items": items,
            "stats": stats,
            "model_version": "sentiment-v1.0",
        }


@router.get("/dictionary")
def get_dictionary():
    with closing(connect()) as db:
        version, mapping, activated_at = current_dictionary(db)
        versions = [
            dict(row) | {"mapping": json.loads(row["mapping"])}
            for row in db.execute(
                "SELECT version,mapping,activated_at,note FROM dictionary_versions "
                "ORDER BY version"
            )
        ]
        return {
            "dictionary_version": version,
            "dictionary": mapping,
            "activated_at": activated_at,
            "label_options": label_options(mapping),
            "versions": versions,
        }


def switch_dictionary(payload: DictionarySwitch):
    if not payload.mapping:
        raise HTTPException(422, "标签字典不能为空")
    mapping = {
        str(label).strip(): str(group).strip()
        for label, group in payload.mapping.items()
    }
    if any(not label or not group for label, group in mapping.items()):
        raise HTTPException(422, "标签名称和接手组都不能为空")
    with closing(connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        current_version = db.execute(
            "SELECT MAX(version) AS version FROM dictionary_versions"
        ).fetchone()["version"] or 0
        version = payload.version or current_version + 1
        existing = db.execute(
            "SELECT mapping,activated_at,note FROM dictionary_versions WHERE version=?",
            (version,),
        ).fetchone()
        if existing:
            # 同一版本的重发通知只是回执，不再改动已有映射。
            return {
                "dictionary_version": version,
                "dictionary": json.loads(existing["mapping"]),
                "activated_at": existing["activated_at"],
                "duplicate": True,
                "label_options": label_options(json.loads(existing["mapping"])),
            }
        activated_at = now_iso()
        db.execute(
            "INSERT INTO dictionary_versions(version,mapping,activated_at,note) VALUES(?,?,?,?)",
            (version, json.dumps(mapping, ensure_ascii=False), activated_at, payload.note),
        )
        return {
            "dictionary_version": version,
            "dictionary": mapping,
            "activated_at": activated_at,
            "duplicate": False,
            "label_options": label_options(mapping),
        }


@router.post("/dictionary")
def post_dictionary(payload: DictionarySwitch):
    """发布一版新的标签字典；只对其后创建的评价生效。"""
    return switch_dictionary(payload)


@router.post("/dictionary/switch")
def switch_dictionary_alias(payload: DictionarySwitch):
    """标签字典切换通知（幂等；迟到的同版本通知不会改写已采用映射）。"""
    return switch_dictionary(payload)


@router.post("/{item_id}/review")
def review(item_id: int, item: SentimentReview):
    label = item.label.strip()
    if not label:
        raise HTTPException(422, "未知情感类别")
    with closing(connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM feedback WHERE id=?", (item_id,)).fetchone()
        if not row:
            raise HTTPException(404, "反馈不存在")
        version = row_dictionary_version(row)
        mapping = dictionary_mapping(db, version)
        if label not in known_labels(db):
            raise HTTPException(422, "未知情感类别")
        if row["reviewed"] is None:
            sequence = (
                db.execute("SELECT MAX(review_seq) AS seq FROM feedback").fetchone()["seq"] or 0
            ) + 1
            group = mapping.get(label, FALLBACK_GROUP)
            reviewed_at = now_iso()
            db.execute(
                "UPDATE feedback SET reviewed=?, confidence_correction=?, handling_group=?, "
                "review_seq=?, reviewed_at=? WHERE id=?",
                (label, item.confidence_correction, group, sequence, reviewed_at, item_id),
            )
            result_label = label
            duplicate = False
            ignored = False
        else:
            # 第一次提交原标签即定稿。重复/迟到的提交只返回原回执，不切换字典，
            # 也不改写接手组；原本的签认证据因此仍可继续使用。
            result_label = row["reviewed"]
            sequence = row["review_seq"] if "review_seq" in row.keys() else None
            group = row["handling_group"] if "handling_group" in row.keys() else None
            if not group:
                group = mapping.get(result_label, FALLBACK_GROUP)
            reviewed_at = row["reviewed_at"] if "reviewed_at" in row.keys() else None
            duplicate = True
            ignored = result_label != label
        updated = db.execute("SELECT * FROM feedback WHERE id=?", (item_id,)).fetchone()
        return {
            "ok": True,
            "duplicate": duplicate,
            "ignored": ignored,
            "id": item_id,
            "case_no": case_no(item_id),
            "reviewed": result_label,
            "original_suggested": row["suggested"],
            "original_score": row["score"],
            "corrected": row["suggested"] != result_label,
            "dictionary_version": version,
            "dictionary": mapping,
            "handling_group": group,
            "review_seq": sequence,
            "reviewed_at": reviewed_at,
            "trained": bool(updated["trained"]),
            "label_options": label_options(mapping, result_label),
        }


def adopt_training(db, item_id: int, item: TrainingAdopt | None = None) -> dict:
    db.execute("BEGIN IMMEDIATE")
    row = db.execute("SELECT * FROM feedback WHERE id=?", (item_id,)).fetchone()
    if not row:
        raise HTTPException(404, "反馈不存在")
    if row["reviewed"] is None:
        # 没有复核证据的条目不能入样；这也是训练岗与复核岗恢复时的分界线：
        # 复核岗可以继续签认，训练岗在证据落定前不能抢先入样。
        raise HTTPException(409, "尚未复核，不能作为训练样本")
    version = row_dictionary_version(row)
    mapping = dictionary_mapping(db, version)
    group = row["handling_group"] if "handling_group" in row.keys() else None
    if not group:
        group = mapping.get(row["reviewed"], FALLBACK_GROUP)
    existing = db.execute(
        "SELECT * FROM training_samples WHERE feedback_id=?", (item_id,)
    ).fetchone()
    if existing is not None:
        # 回执丢失后的重复采纳只返回原样本，不重复入样。
        return {
            "ok": True,
            "duplicate": True,
            "id": item_id,
            "case_no": case_no(item_id),
            "label": existing["label"],
            "handling_group": existing["handling_group"],
            "dictionary_version": existing["dictionary_version"],
            "adopted_at": existing["adopted_at"],
            "training_sample_count": db.execute(
                "SELECT COUNT(*) AS cnt FROM training_samples"
            ).fetchone()["cnt"],
        }
    adopted_at = now_iso()
    label = (item.label or row["reviewed"]).strip() if item else row["reviewed"]
    if label not in known_labels(db):
        raise HTTPException(422, "未知情感类别")
    db.execute(
        "INSERT OR IGNORE INTO training_samples"
        "(feedback_id,text,label,handling_group,dictionary_version,adopted_at) "
        "VALUES(?,?,?,?,?,?)",
        (item_id, row["text"], label, group, version, adopted_at),
    )
    db.execute("UPDATE feedback SET trained=1, trained_at=? WHERE id=?", (adopted_at, item_id))
    return {
        "ok": True,
        "duplicate": False,
        "id": item_id,
        "case_no": case_no(item_id),
        "label": label,
        "handling_group": group,
        "dictionary_version": version,
        "adopted_at": adopted_at,
        "training_sample_count": db.execute(
            "SELECT COUNT(*) AS cnt FROM training_samples"
        ).fetchone()["cnt"],
    }


@router.post("/{item_id}/adopt")
def adopt(item_id: int, item: TrainingAdopt | None = None):
    """把已复核的条目显式采纳为训练样本（幂等）。"""
    with closing(connect()) as db, db:
        return adopt_training(db, item_id, item)


@router.post("/{item_id}/train")
def adopt_alias(item_id: int, item: TrainingAdopt | None = None):
    """训练岗使用的采纳入口，和 adopt 共用同一份去重账本。"""
    with closing(connect()) as db, db:
        return adopt_training(db, item_id, item)


@router.post("/{item_id}/training")
def adopt_alias_2(item_id: int, item: TrainingAdopt | None = None):
    with closing(connect()) as db, db:
        return adopt_training(db, item_id, item)


@router.get("/training")
def training_samples():
    with closing(connect()) as db:
        items = [
            dict(row) for row in db.execute(
                "SELECT * FROM training_samples ORDER BY feedback_id"
            )
        ]
        return {"count": len(items), "items": items}


@router.get("/stats")
def triage_stats():
    """获取分类统计概览"""
    with closing(connect()) as db:
        total = db.execute("SELECT COUNT(*) as cnt FROM feedback").fetchone()["cnt"]
        reviewed = db.execute(
            "SELECT COUNT(*) as cnt FROM feedback WHERE reviewed IS NOT NULL"
        ).fetchone()["cnt"]
        low_confidence = db.execute(
            "SELECT COUNT(*) as cnt FROM feedback WHERE score < 0.15 AND suggested IS NOT NULL"
        ).fetchone()["cnt"]
        adoption = db.execute(
            "SELECT COUNT(*) as cnt FROM training_samples"
        ).fetchone()["cnt"]
        return {
            "total_predictions": total,
            "reviewed_count": reviewed,
            "low_confidence_count": low_confidence,
            "training_sample_count": adoption,
            "review_rate": round(reviewed / total * 100, 1) if total else 0,
            "classification_labels": list(SAMPLES.keys()),
        }
