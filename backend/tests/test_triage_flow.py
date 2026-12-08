"""复核、字典切换与训练采纳的回归测试：按办理编号处理，不按文本。"""
import json

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIAGE_DB", str(tmp_path / "triage.sqlite3"))
    return TestClient(app)


def predict(client, text):
    response = client.post("/api/triage/predict", json={"text": text})
    assert response.status_code == 200
    return response.json()


def review(client, item_id, label):
    response = client.post(f"/api/triage/{item_id}/review", json={"label": label})
    return response.status_code, response.json()


def switch(client, mapping, version):
    response = client.post(
        "/api/triage/dictionary/switch", json={"mapping": mapping, "version": version}
    )
    assert response.status_code == 200
    return response.json()


def test_same_text_predictions_are_separate_cases(client):
    text = "同一段反馈文本出现两次需要人工判断"
    first = predict(client, text)
    second = predict(client, text)
    assert first["id"] != second["id"]
    assert first["case_no"] != second["case_no"]

    status, receipt = review(client, first["id"], "负面")
    assert status == 200
    assert receipt["case_no"] == str(first["id"])

    recent = client.get("/api/triage/recent").json()
    by_id = {item["id"]: item for item in recent["items"]}
    assert by_id[first["id"]]["reviewed"] == "负面"
    assert by_id[second["id"]]["reviewed"] is None


def test_old_prediction_uses_dictionary_in_force_at_creation(client):
    old = predict(client, "字典改版前提交的反馈内容")
    assert old["dictionary_version"] == 1
    assert old["suggested"] is None
    assert old["handling_group"] is None

    switch(
        client,
        {"负面": "危机处置组", "正面": "品牌维护组", "中性": "综合研判组"},
        version=2,
    )

    status, receipt = review(client, old["id"], "负面")
    assert status == 200
    # 已经开始确认的旧预测沿用第一版字典，接手组不改成新字典的组。
    assert receipt["dictionary_version"] == 1
    assert receipt["handling_group"] == "负面复核组"
    assert receipt["dictionary"] == {
        "正面": "正面复核组",
        "负面": "负面复核组",
        "中性": "中性复核组",
    }

    new = predict(client, "产品存在严重质量问题，用户投诉不断要求退货")
    assert new["dictionary_version"] == 2
    assert new["dictionary"]["负面"] == "危机处置组"


def test_late_dictionary_notification_does_not_rewrite_used_version(client):
    switch(client, {"负面": "危机处置组"}, version=2)
    late = switch(client, {"负面": "另一个接手组"}, version=2)
    assert late["duplicate"] is True
    assert late["dictionary_version"] == 2
    # 迟到的同版本通知只是回执，不覆盖已经生效的映射。
    assert late["dictionary"]["负面"] == "危机处置组"


def test_review_is_idempotent_and_keeps_first_label(client):
    item = predict(client, "人工复核回执丢失后重试的反馈内容")
    status, first = review(client, item["id"], "负面")
    assert status == 200
    assert first["duplicate"] is False
    assert first["handling_group"] == "负面复核组"

    status, second = review(client, item["id"], "负面")
    assert status == 200
    assert second["duplicate"] is True
    assert second["reviewed"] == "负面"
    assert second["handling_group"] == "负面复核组"
    # 重试返回同一回执，不产生第二条复核序号。
    assert second["review_seq"] == first["review_seq"]


def test_training_adoption_is_explicit_and_idempotent(client):
    item = predict(client, "训练采纳需要显式提交的反馈内容")

    # 仅读取近期列表不会把条目当作训练样本。
    client.get("/api/triage/recent")
    assert client.get("/api/triage/training").json()["count"] == 0

    rejected = client.post(f"/api/triage/{item['id']}/train", json={})
    assert rejected.status_code == 409
    assert "尚未复核" in rejected.json()["detail"]

    review(client, item["id"], "负面")
    first = client.post(f"/api/triage/{item['id']}/train", json={})
    assert first.status_code == 200
    first = first.json()
    assert first["duplicate"] is False
    assert first["dictionary_version"] == item["dictionary_version"]
    assert first["handling_group"] == "负面复核组"
    assert first["training_sample_count"] == 1

    again = client.post(f"/api/triage/{item['id']}/train", json={})
    assert again.status_code == 200
    again = again.json()
    assert again["duplicate"] is True
    assert again["training_sample_count"] == 1

    samples = client.get("/api/triage/training").json()["items"]
    assert [sample["feedback_id"] for sample in samples] == [item["id"]]
    assert samples[0]["label"] == "负面"


def test_existing_human_label_still_valid(client):
    item = predict(client, "需要沿用旧人工标签的反馈内容")
    # 先确认一个只有旧字典才有的标签（模拟历史数据）。
    from app import triage_feature

    with triage_feature.connect() as db:
        db.execute(
            "INSERT INTO dictionary_versions(version,mapping,activated_at) VALUES(?,?,?)",
            (2, json.dumps({"历史标签": "历史复核组"}, ensure_ascii=False), "2026-12-01"),
        )
    status, receipt = review(client, item["id"], "历史标签")
    assert status == 200
    assert receipt["reviewed"] == "历史标签"
    assert receipt["handling_group"] == "综合复核组"

    resumed = client.get("/api/triage/recent").json()
    assert "历史标签" in resumed["label_options"]
