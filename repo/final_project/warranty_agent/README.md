# 3C保固維修助理（期末專題：Agent＋RAG）

說出什麼產品壞了、什麼時候買的，App會查虛構「雲雀3C」的保固條款，判定免費或自費，準備送修單草稿，並附上條款原文讓人核對。

- 雲端網址：<https://1151genai-app-development-cahwnvdzug7rglwduefefi.streamlit.app/>
- 規格：[SPEC.md](SPEC.md)｜驗收：[期末驗收表.md](期末驗收表.md)｜AI使用說明：[AI使用紀錄.md](AI使用紀錄.md)
- 起點：老師範例「宿舍規定助理」的檢索函式與Agent迴圈

## 1 功能與架構

### 1-1 功能

| 功能 | 例子 | App會怎麼做 |
|---|---|---|
| 查條款 | 送修要等多久？ | 查條款，回答並附上引用段落 |
| 保固判定（多步驟） | 9月買的手機掉進水裡，可以免費修嗎？ | 查手機保固期限與進水規定，判定自費，產生草稿 |
| 選對期限 | 1月買的筆電，電池充不進電 | 用電池的6個月，不是筆電的24個月 |
| 安全提醒 | 手機電池膨脹怎麼辦？ | 先叫使用者停止使用與充電，不可宅配 |
| 缺日期 | 耳機沒聲音，還在保固嗎？ | 說明期限，請使用者補購買日期，不亂猜 |
| 資料沒有、無關問題 | 螢幕價格、推薦拉麵 | 說明資訊不足，不編答案 |

### 1-2 哪一部分是RAG，哪一部分是Agent

| | RAG（有依據的回答） | Agent（決定下一步） |
|---|---|---|
| 負責什麼 | 找出和查詢最相近的條款段落 | 決定查哪些條款、查幾次、要不要做保固判定 |
| 程式在哪 | `app.py`第1節與`search_rules` | `check_warranty`、第3節的`LIMITS`、`stop_reason`、`run_agent` |
| 做法 | 3份條款切成20段 → Embedding → cosine → 前3段（門檻0.2） | 模型提出工具 → 程式檢查與擋下 → 執行 → 結果交回，最多6輪 |

### 1-3 架構

```text
問題＋今天日期 ─► ① Responses（附兩個工具的說明書）
          │  模型提出工具？
          ├─ 是 ─► ② check_call（參數）＋ stop_reason（次數上限、重複）
          │          ├─ 擋下 ─► 交回「已擋下」，之後只能回答
          │          └─ 放行 ─► ③ search_rules：查條款，登記r1、r2…
          │                       或 check_warranty：核對條款 → 算到期日 → 判定 → 草稿
          │        ④ 工具結果（同一個call_id）交回 ─► 回到①
          └─ 否 ─► check_answer（格式、只引用查到的代號）─► 畫面
```

**防止模型用錯期限**：模型說「內建電池6個月，出自r1」，程式會確認r1是「內建電池：」那一段，而且寫著「保固6個月」（`term_in_text`）；不符就退回，不產生草稿。

## 2 使用方式

### 2-1 本機執行（Windows PowerShell）

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
.\.venv\Scripts\python.exe -m streamlit run app.py
```

在`.env`填入自己的`OPENAI_API_KEY`。`.env`已在`.gitignore`，不會上傳到GitHub。

### 2-2 部署到Streamlit Community Cloud

1. 把整個資料夾推到GitHub，確認Repo裡沒有`.env`。
2. 到 share.streamlit.io 建立App，選Repo與分支，Main file path填`app.py`（放在子資料夾就填完整路徑）。
3. 在進階設定的Secrets貼上`.streamlit/secrets.example.toml`的內容，填入金鑰。
4. 用**沒登入帳號的瀏覽器視窗**打開網址，問一題確認可用，再把網址填到本頁最上方。

### 2-3 測試與驗收

```powershell
.\.venv\Scripts\python.exe tests/test_offline.py
```

離線測試不需要金鑰、不花錢，檢查到期日計算、判定、上限、擋下與錯誤處理。它用假的模型回覆，**不能證明真實模型會選對工具**；所以還要在雲端依序問`questions.json`的8題，每題跑兩次，結果填進[期末驗收表.md](期末驗收表.md)。每個session上限45次請求，問完幾題後可能要重新整理。

### 2-4 新增品項

在`data/保固期限.txt`加一段「品項：保固N個月…」，並把同樣的品項名稱加進`app.py`的`ITEMS`。

## 3 成本估算

| 情況 | 請求次數 |
|---|---:|
| 範圍外（不用工具） | 1次Responses |
| 查1次就回答 | 1次Embedding＋2次Responses |
| 查2次＋判定＋回答 | 2次Embedding＋4次Responses |
| 最多 | 3次Embedding＋6次Responses |

每題費用＝輸入token×輸入單價＋輸出token×輸出單價（Embedding另計）。輪數越多，每次送回模型的內容越長，輸入token越多。

- 單價與查詢日期：（到OpenAI官方價格頁查詢後填入）
- 情境2實際token數與費用：（從OpenAI後台的用量頁查詢後填入）

## 4 限制

- 程式能核對期限，但「這個狀況算不算人為損壞」由模型依使用者的描述判斷，可能判斷錯；實際結果以門市檢測為準。
- 每題獨立，不記得上一題；補購買日期時要把整個問題重新說一次。
- 送修單只是草稿，不會送出。
- 請求上限以session計算，重新整理就重算；真正的費用保護要靠OpenAI後台的用量上限。
- 條款是虛構的，不代表任何真實品牌的保固，也不是法律意見。
