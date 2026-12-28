"""離線測試：真實OpenAI SDK＋假的網路層（MockTransport），不需要金鑰、不送出網路請求、不花錢。
模型的回覆是事先寫好的，所以只能驗證「程式」對不對，不能證明真實模型會選對工具。
執行：在專案根目錄  python tests/test_offline.py
"""
import json
import os
import sys
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import openai
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
os.environ["OPENAI_API_KEY"] = ""          # 有值（空字串）時load_dotenv不會用.env覆蓋
FAKE_KEY = "sk-test-not-a-real-key"
RealOpenAI = openai.OpenAI
sent, script = [], []                      # sent：送出的請求；script：模型依序要給的回覆


def fake_vector(text):
    """假向量：用相鄰兩個字當特徵，字面越像分數越高。"""
    vector = [0.0] * 512
    for i in range(len(text) - 1):
        vector[zlib.crc32(text[i:i + 2].encode()) % 512] += 1.0
    return vector


def handler(request):
    body = json.loads(request.content)
    sent.append((request.url.path, body))
    if request.url.path.endswith("/embeddings"):
        return httpx.Response(200, json={"object": "list", "model": "fake", "usage": {"prompt_tokens": 1, "total_tokens": 1},
                                         "data": [{"object": "embedding", "index": i, "embedding": fake_vector(t)}
                                                  for i, t in enumerate(body["input"])]})
    item = script.pop(0)
    if callable(item):                     # 要看前面查到什麼才能決定的回覆
        item = item(body)
    if item == "timeout":
        raise httpx.ReadTimeout("timeout", request=request)
    if isinstance(item, int):
        return httpx.Response(item, json={"error": {"message": f"bad key {FAKE_KEY}"}})
    if "tool" in item:
        output = [{"type": "function_call", "id": "fc", "call_id": f"c{len(sent)}", "status": "completed",
                   "name": item["tool"], "arguments": json.dumps(item["args"], ensure_ascii=False)}]
    else:
        output = [{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                   "content": [{"type": "output_text", "text": json.dumps(item, ensure_ascii=False), "annotations": []}]}]
    return httpx.Response(200, json={"id": "r", "object": "response", "created_at": 0, "status": "completed", "model": "fake",
                                     "output": output, "parallel_tool_calls": False, "tool_choice": "auto", "tools": []})


openai.OpenAI = lambda **kw: RealOpenAI(**kw, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def ask(question, replies, key=FAKE_KEY, used=0, app=None):
    os.environ["OPENAI_API_KEY"] = key
    sent.clear()
    script[:] = replies
    app = app or AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.session_state["used"] = used
    app.text_area[0].set_value(question)
    app.button[0].click().run()
    assert not app.exception, app.exception
    return app, app.session_state["record"]


def search(query):
    return {"tool": "search_rules", "args": {"query": query}}


def answer(status, ids=(), text="測試回答"):
    return {"status": status, "answer": text, "source_ids": list(ids)}


def found(body, phrase):
    """從交回模型的工具結果裡，找出原文含phrase的段落代號。"""
    for item in body["input"]:
        if item.get("type") == "function_call_output":
            for hit in json.loads(item["output"]).get("results", []):
                if phrase in hit["text"]:
                    return hit["source_id"]
    raise AssertionError(f"沒有查到：{phrase}")


def warranty(item, bought, months, term, exclusion=None):
    return lambda body: {"tool": "check_warranty", "args": {
        "item": item, "purchase_date": bought, "months": months, "term_source_id": found(body, term),
        "exclusion_source_id": found(body, exclusion) if exclusion else None, "problem": "測試故障"}}


def add_years(day, years):
    return day.replace(year=day.year + years, day=min(day.day, 28))


TODAY = datetime.now(timezone(timedelta(hours=8))).date()


def test_exclusion_overrides_warranty():
    """情境2：還沒過保，但進水要自費。"""
    bought = (TODAY - timedelta(days=60)).isoformat()
    app, r = ask("手機進水", [search("手機主機保固期限"), search("人為損壞進水"),
                          warranty("手機主機", bought, 12, "手機主機：", "人為損壞："), lambda b: answer("answered", ["r1"])])
    assert r["stop"] == "answered", r
    assert r["ticket"]["判定"] == "自費" and "已過保" not in r["ticket"]["原因"] and app.warning
    assert r["requests"] == len(sent) == 6 and app.session_state["used"] == 6
    assert "今天是" in sent[0][1]["instructions"]
    before = len(sent)
    app.run()
    assert len(sent) == before, "畫面重跑不可以再送請求"
    assert FAKE_KEY not in json.dumps(r, ensure_ascii=False)


def test_expired_battery():
    """情境3：2026-01-10買，電池6個月，到期日2026-07-10。"""
    _, r = ask("電池", [search("內建電池保固"), warranty("內建電池", "2026-01-10", 6, "內建電池：保固"), answer("answered", ["r1"])])
    assert r["ticket"]["到期日"] == "2026-07-10" and r["ticket"]["判定"] == "自費"


def test_in_warranty_and_last_day():
    app, r = ask("風扇", [search("筆電主機保固"), warranty("筆電主機", TODAY.isoformat(), 24, "筆電主機："), answer("answered", ["r1"])])
    assert r["ticket"]["判定"] == "保固內免費" and app.success
    last = add_years(TODAY, -1)
    if last.day == TODAY.day:              # 到期日剛好是今天，仍在保固內
        _, r = ask("手機", [search("手機主機保固"), warranty("手機主機", last.isoformat(), 12, "手機主機："), answer("answered", ["r1"])])
        assert r["ticket"]["到期日"] == TODAY.isoformat() and r["ticket"]["判定"] == "保固內免費"


def test_month_end():
    for bought, months, expected in (("2025-08-31", 6, "2026-02-28"), ("2023-08-31", 6, "2024-02-29"), ("2025-12-15", 12, "2026-12-15")):
        item = "內建電池" if months == 6 else "手機主機"
        _, r = ask("月底", [search(item + "保固"), warranty(item, bought, months, item + "：保固"), answer("answered", ["r1"])])
        assert r["ticket"]["到期日"] == expected


def test_wrong_term_rejected_then_fixed():
    """拿主機的期限套在電池上，或月數寫錯，都要退回。"""
    for wrong in (warranty("內建電池", "2026-01-10", 24, "筆電主機："), warranty("筆電主機", "2026-01-10", 4, "筆電主機：")):
        _, r = ask("測試", [search("筆電主機保固"), wrong, warranty("筆電主機", "2026-01-10", 24, "筆電主機："), answer("answered", ["r1"])])
        assert "error" in r["steps"][1]["result"] and r["ticket"]["品項"] == "筆電主機"


def test_wrong_exclusion_rejected():
    _, r = ask("測試", [search("筆電主機保固"), warranty("筆電主機", "2026-01-10", 24, "筆電主機：", "筆電主機："), answer("insufficient")])
    assert r["ticket"] is None and "不保固項目.txt" in r["steps"][1]["result"]["error"]


def test_bad_arguments_stop():
    good = {"item": "手機主機", "purchase_date": "2026-01-10", "months": 12, "term_source_id": "r1",
            "exclusion_source_id": None, "problem": "壞了"}
    tomorrow = (TODAY + timedelta(days=1)).isoformat()
    for change in ({"item": "冰箱"}, {"purchase_date": "2026-02-30"}, {"purchase_date": tomorrow}, {"months": True}, {"problem": " "}):
        _, r = ask("測試", [{"tool": "check_warranty", "args": {**good, **change}}])
        assert r["stop"] == "invalid" and r["ticket"] is None and len(sent) == 1
    _, r = ask("測試", [{"tool": "delete_all", "args": {}}])
    assert r["stop"] == "invalid"


def test_limits_and_repeat():
    _, r = ask("測試", [search(f"查詢{i}") for i in range(4)] + [answer("insufficient")])
    assert r["steps"][3]["blocked"] == "tool_limit" and sent[-1][1]["tools"] == []
    _, r = ask("測試", [search("手機保固"), search("手機保固"), answer("insufficient")])
    assert r["steps"][1]["blocked"] == "repeated_action" and sent[-1][1]["tools"] == []


def test_answer_rules():
    app, r = ask("拉麵", [answer("insufficient")])
    assert r["stop"] == "insufficient" and r["requests"] == 1 and not r["steps"]
    app, r = ask("價格", [search("手機螢幕價格"), answer("insufficient", ["r1"])])
    assert not any(s.value == "引用的條款" for s in app.subheader)
    _, r = ask("測試", [search("手機保固"), answer("answered", ["r9"])])
    assert r["stop"] == "invalid"
    _, r = ask("測試", [search("手機保固"), answer("answered")])
    assert r["stop"] == "invalid"


def test_no_request_cases():
    app, r = ask("測試", [], key="")
    assert not sent and r is None and "OPENAI_API_KEY" in app.error[0].value
    app, r = ask("測試", [], used=37)
    assert not sent and "不再送出" in app.warning[0].value
    app, r = ask("  ", [])
    assert not sent and r is None


def test_api_errors_not_retried():
    app, _ = ask("第一題", [answer("insufficient", text="舊答案")])
    for failure in (401, 429, "timeout"):
        app, r = ask("測試", [failure], app=app)
        assert r["stop"] == "api_error" and len(sent) == 1 and r["requests"] == 1
        assert FAKE_KEY not in r["error"] and not any("舊答案" in m.value for m in app.markdown)


if __name__ == "__main__":
    failed = 0
    for name, func in list(globals().items()):
        if name.startswith("test_"):
            try:
                func()
                print("通過", name)
            except Exception as exc:
                failed += 1
                print("失敗", name, type(exc).__name__, str(exc)[:600])
    sys.exit(1 if failed else 0)
