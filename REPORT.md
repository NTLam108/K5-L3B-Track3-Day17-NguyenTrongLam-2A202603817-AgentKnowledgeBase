# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Trọng Lâm · **MSSV:** 2A202603817 · **Provider / model:** `LLM_PROVIDER=claude-cli`, `MODEL_STRONG=claude-sonnet-5-5`, `MODEL_FAST=claude-haiku-5-5` · `WORKERS=6`

> Số token của `claude-cli` là ước lượng (`len/4`, xem `kb/llm.py`), giá là giá niêm yết trong `.env` (2/10 và 0,10/0,50 USD/1M token). Chi phí ở đây là **ước tính để so sánh**, không phải hoá đơn thật. Một lần chạy, judge cùng model với generator.

## 0. Đọc repo (mục 0.1)

1. **Công bằng:** mọi hệ thống gọi cùng `llm.chat()` → cùng model, cùng `max_tokens`, cùng `generate()` + `ANSWER_SYSTEM`; chỉ _context_ khác nhau. Cache theo hash nội dung, cache hit phát lại latency gốc nên chạy lại vẫn so được. **Token song song:** `llm.imap` reset counter trong mỗi worker rồi `_merge` (có lock) vào `Usage` của thread gọi; benchmark chạy mỗi câu trong một thread và `reset_usage()` trước/sau, nên token của judge không bị tính cho hệ thống.
2. **Metadata:** `url, title, section, prev, next, links, symbols` (+ `slug`, `markdown` khi đọc). `next` → cạnh `NEXT` (Part 5) và trang "next page" trong tool `follow_links` (Part 3); `links` → `LINKS_TO` và `follow_links`; `symbols` → `MENTIONS`/`MEMBER_OF`, từ đó suy ra `RELATED` (Part 5c) và seed cho GraphRAG (Part 6).
3. **Loại câu:** single_hop 13, multi_hop 4, cross_component 3, aggregation 2, conflict 1, unanswerable 2. _Dự đoán trước khi chạy:_ flat thua ở `conflict` (chọn một phía) và `multi_hop`/`cross_component` (cần ≥ 2 trang).

## 1. Khám phá corpus

| Section        | Số trang |     | Section            | Số trang |
| -------------- | -------- | --- | ------------------ | -------- |
| timeline-js    | 24       |     | basics             | 8        |
| timeline-react | 21       |     | best-practices     | 7        |
| examples       | 13       |     | integrations       | 6        |
| features       | 12       |     | about              | 5        |
| installing     | 10       |     | graph-nexus / site | 3 / 1    |

110 trang, 443 612 ký tự. **Dài nhất:** `graph-nexus-timeline-js-api` (41 246), `…-timeline-react-api` (34 757), `graph-nexus-api` (19 027). **Ngắn nhất:** `examples-teammessages` (105), `examples-projecttimeline` (119). **Gần trùng** (Jaccard shingle-5 ≥ 0,5, khác section): **16 cặp**, tất cả `timeline-react-*` ↔ `timeline-js-*` (J từ 0,52 đến 0,98; `handling-time` 0,98, `time-zones` 0,97). **Symbol:** 266 symbol khác nhau nhưng chỉ 34/110 trang có symbol; phổ biến nhất `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.options`/`merge`/`expand`/`setProperties`, `Graph.neighbours` (6).

**Nhận xét:** (i) 45/110 trang là Timeline, trong đó 16 cặp gần như sao chép, nên top-k bị lấp bởi hai bản của cùng một đoạn; (ii) một sự thật thường nằm rải trên nhiều trang (q09 cần `map-mode` + `combos`, q18 cần `deprecation-process` + `upgrading`); (iii) corpus có **mâu thuẫn thật**: `features-pdf-export` ghi "Dependencies: None", còn `about-security` và `integrations-third-party-libraries` ghi PDF export cần PDFKit. Một chunk đơn lẻ không thể chứa cả hai phía.

## 2. Chunking, BM25, flat RAG

Index: `fixed` 499 chunk (1200 ký tự), `heading` 808 chunk (median 386 ký tự). Đo top-6 trên **23 câu có gold** (bảng trích 6 câu tiêu biểu):

| Câu hỏi         | Gold page                                         | `fixed` top-6 có gold?                                            | `heading` top-6 có gold?                                             |
| --------------- | ------------------------------------------------- | ----------------------------------------------------------------- | -------------------------------------------------------------------- |
| q01             | integrations-webgl                                | có (1/1)                                                          | có (1/1)                                                             |
| q09             | basics-map-mode, basics-combos                    | 1/2                                                               | 1/2                                                                  |
| q10             | features-3d-view, basics-map-mode                 | 1/2                                                               | 1/2                                                                  |
| q11             | pdf-export, about-security, third-party-libraries | 2/3 (thiếu pdf-export)                                            | **3/3**                                                              |
| q18             | deprecation-process, installing-upgrading         | 1/2                                                               | 1/2                                                                  |
| q23             | about-performance, basics-combos, layout-basics   | 3/3                                                               | 3/3                                                                  |
| **Tổng 23 câu** |                                                   | recall 0,920 · top-1 đúng 17/23 · MRR 0,862 · 6 654 ký tự context | recall **0,935** · top-1 **21/23** · MRR **0,946** · **3 673** ký tự |

`heading` đưa trang gold lên hạng 1 nhiều hơn (21 so với 17), mà dùng context ngắn hơn khoảng 45%. **Breadcrumb** (`PDF Export > Dependencies`) đưa tiêu đề trang và heading vào _mọi_ chunk, nên chunk "None. The PDF writer is built in…" vẫn khớp từ `pdf export`, `dependencies` (ở q11 nó đưa `features-pdf-export` vào top-6, còn `fixed` thì không). **Tokenizer** tách `GraphNexus.webGLSupport` thành `graphnexus.webglsupport graphnexus webglsupport web gl support`: câu hỏi viết "WebGL support" vẫn khớp tên API, và tên đầy đủ có IDF rất cao nên trỏ đúng trang API. Không bật embedding (BM25 đã đạt recall 0,93).

## 3. Agentic loop

| Câu                                                                                                                | Số bước | Chuỗi hành động                                                                                                                                                 | Dừng vì                                                                                               |
| ------------------------------------------------------------------------------------------------------------------ | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| q01 (WebGL)                                                                                                        | 1       | `answer`                                                                                                                                                        | judge: đủ ngay sau search ban đầu                                                                     |
| _"What should I read after the Loading Data page… which option controls node size?"_ (câu tự đặt, ngoài benchmark) | 4       | `follow_links(basics-loading-data)` → `open_page(layout-basics)` → `search(node size option)` → `open_page(node-and-combo-styling)`                             | hết `max_steps`                                                                                       |
| q25 (Svelte)                                                                                                       | 4       | `search(Nexus Svelte install)` → `search(Graph Nexus Svelte integration)` → `open_page(timeline-js-getting-started)` → `follow_links(timeline-js-architecture)` | hết `max_steps`, `sufficient=False` → generator trả "The documentation does not cover this." (điểm 1) |
| q16 (bonus: kẹt)                                                                                                   | 2       | `open_page(aggregate-links)` → lặp lại `open_page(aggregate-links)`                                                                                             | **kẹt** (không thêm bằng chứng mới)                                                                   |

Trên 25 câu: 17 câu dừng ở bước 1, 5 câu dùng 2 bước (q10, q13, q20, q23 đủ sau 1 hành động; q16 kẹt), 3 câu dùng 4 bước (q24, q25 hết bước; q17 kẹt ở bước 4). Không có câu nào trong benchmark tự dùng `follow_links` khi trả lời được, nên tôi dùng một câu tự đặt cho hàng thứ hai. **Chi phí so với flat:** trung bình 2,56 lời gọi so với 1,0 (+1,56 lời gọi fast), 3 056 so với 1 117 token vào (×2,7), latency 9,3 s so với 4,1 s (×2,3). Tiền chỉ tăng 7% (0,00355 so với 0,00333 USD/câu) vì judge chạy trên tier fast. Accuracy không tăng: 90% so với 94%, CI của hiệu chứa 0 (mục 7). q10 bị 0,5 vì câu mở đầu "Only partly". Kết quả này khớp nhận định của Pi-Serini: BM25 tốt cộng đủ độ sâu là đã mạnh.

## 4. Compiled wiki

- 22 trang chủ đề, 16 trang trùng bị gộp, `_lint.md` có **40 dòng `CONFLICT:`**. Dòng về PDF (chủ đề `export`), trích nguyên văn: _"CONFLICT: PDF export has no dependencies [graph-nexus-features-pdf-export] vs PDF chart export requires importing PDFKit, and optionally SVG-to-PDFKit, as third-party plugins [graph-nexus-about-security]"_. **Kiểm tra trên trang gốc:** `features-pdf-export.md` dòng 18–20: _"## Dependencies — None. The PDF writer is built into Nexus…"_; `about-security.md` dòng 27: _"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit"_; `integrations-third-party-libraries.md` dòng 25: _"PDF export uses PDFKit and can also use SVG-to-PDFKit."_ Mâu thuẫn là có thật. Một số CONFLICT khác cũng có thật (Timeline `showEventFolds` mặc định true hay false; lens là mặc định cho mọi combo hay chỉ combo tròn), số còn lại là nhiễu do diễn đạt khác nhau (Node "LTS" so với "latest").
- **Chi phí index wiki:** 127 lời gọi (105 fast + 22 strong), 217 090 token vào / 75 703 token ra, 1 061 s LLM, **≈ 0,61 USD**.

## 5. Knowledge graph

| Loại node / quan hệ                                                                                                                     | Số lượng | Lớp           |
| --------------------------------------------------------------------------------------------------------------------------------------- | -------- | ------------- |
| Page 110 · Section 11 · Symbol 266 · Object 11                                                                                          | 398      | deterministic |
| Feature 168 · Option 131 · Value 92 · Method 63 · Component 56 · Library 44 · Event 28 · Mode 25                                        | 607      | llm           |
| MENTIONS 434 · LINKS_TO 347 · MEMBER_OF 256 · IN_SECTION 110 · NEXT 95                                                                  | 1 242    | deterministic |
| CONFIGURED_BY 236 · REQUIRES 225 · PART_OF 159 · DEFAULT_IS 92 · ALTERNATIVE_TO 51 · IGNORES 36 · INCOMPATIBLE_WITH 33 · REPLACED_BY 23 | 855      | llm           |
| MENTIONED_IN 1 107 · RELATED 666                                                                                                        | 1 773    | derived       |

Tổng 1 005 node, 3 870 cạnh (bản `--no-llm`: 398 node / 1 398 cạnh). Chi phí: 105 lời gọi strong, 127K/45K token, **≈ 0,70 USD**.

- **Tỉ lệ triple bị loại** (860 triple thô / 110 trang): sai ontology **0%**, sai evidence **0%**, sai định dạng (head = tail) 0,6% (5 triple); không có type nào phải sửa thành Feature. Sonnet tuân thủ ontology và trích nguyên văn rất tốt, nên bộ lọc gần như không phải làm việc trên corpus này. Test offline xác nhận bộ lọc vẫn loại đúng `LOVES` và quote bịa.
- **3 triple hữu ích:** `map mode -[INCOMPATIBLE_WITH]-> view3d` [3d-view] "Map mode is always 2D: `view3d` is ignored…" (trả lời thẳng q10); `chart.combo.open -[INCOMPATIBLE_WITH]-> map mode` [basics-map-mode] (q09); `PDF export -[REQUIRES]-> PDFKit` [about-security] (một phía của q11).
- **Triple sai lọt lưới:** `3D view -[ALTERNATIVE_TO]-> 2D` [examples-centrality], evidence `"## View 2D 3D"`. Đây là nhãn hai nút bấm trong UI của trang demo, không phải một khẳng định. Nó lọt vì bộ lọc chỉ kiểm quote _có xuất hiện_ trong trang (khớp chuỗi con), không kiểm quote có _nói_ điều triple khẳng định hay không. Tương tự, `PDF export -[IGNORES]-> fonts` là đọc sai câu "no `fonts` option is needed".

## 6. GraphRAG

- **q11:** seed = `ent:pdf export`, `ent:nexus` + 3 trang BM25 (`third-party-libraries`, `about-security`, `basics-architecture`). Subgraph 2-hop có 198 node / 411 cạnh, chạm 44 trang. 6 trang được gắn đoạn văn: `graph-nexus`, `features-pdf-export`, `features-chart-export`, `site`, `installing-…-plain-javascript`, `about-security`. Top-6 của flat là `third-party-libraries`, `about-security`, `basics-architecture`, `graph-nexus`, `features-chart-export`, `features-pdf-export`. Cả hai đều có `pdf-export`, nhưng graph lấy chunk _Introduction_ (BM25 tốt nhất cho câu hỏi) chứ không lấy chunk _Dependencies: None_, và **không có triple nào cho vế "không cần thư viện"**: ontology chỉ có quan hệ khẳng định (`REQUIRES`…) nên không biểu diễn được câu phủ định. Kết quả là graph chỉ thấy phía PDFKit, chọn một phía và được 0,5. Wiki thì giữ fact dạng văn bản ("PDF export has no dependencies") nên phát hiện được mâu thuẫn và được 1,0.
- **Bỏ hub cut-off** (`HUB_DEGREE=∞`): subgraph tăng lên 357 node / 985 cạnh (chạm 94/110 trang) do đi xuyên các hub như `page:graph-nexus-api-signatures` (bậc 206), `page:graph-nexus` (120), `page:site` (88). Ở q11, top-40 fact và 6 trang được chọn vẫn y hệt (fact `llm` có điểm cao nhất nên vẫn đứng đầu), câu trả lời trùng từng chữ, điểm vẫn 0,5. Cut-off ở đây chủ yếu tiết kiệm tính toán và giảm nhiễu tiềm ẩn, không đổi chất lượng cho câu này.

## 7. Benchmark

| system      | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
| ----------- | -------- | ---------------- | ----------- | --------- | --------------- | -------------- | ------ |
| closed_book | 10%      | 0%               | 5.42        | 1.0       | 47 / 178        | 0.0019         | 0      |
| flat        | 94%      | 93%              | 4.06        | 1.0       | 1117 / 110      | 0.0033         | 0      |
| agentic     | 90%      | 92%              | 9.34        | 2.6       | 3056 / 199      | 0.0035         | 0      |
| wiki        | 76%      | 93%              | 4.06        | 1.0       | 1556 / 100      | 0.0041         | 0      |
| graph       | 86%      | 93%              | 4.72        | 1.0       | 2625 / 109      | 0.0063         | 0      |
| hybrid      | 92%      | 98%              | 4.34        | 1.0       | 2773 / 109      | 0.0066         | 0      |

| type                  | closed_book | flat     | agentic  | wiki     | graph | hybrid   |
| --------------------- | ----------- | -------- | -------- | -------- | ----- | -------- |
| aggregation (n=2)     | 0%          | 75%      | 75%      | **100%** | 75%   | 75%      |
| conflict (n=1)        | 0%          | 50%      | 50%      | **100%** | 50%   | 50%      |
| cross_component (n=3) | 0%          | **100%** | 67%      | 50%      | 67%   | **100%** |
| multi_hop (n=4)       | 0%          | 88%      | 88%      | 88%      | 75%   | **100%** |
| single_hop (n=13)     | 12%         | **100%** | **100%** | 69%      | 96%   | 92%      |
| unanswerable (n=2)    | 50%         | 100%     | 100%     | 100%     | 100%  | 100%     |

1. **Thắng theo loại câu.** _single_hop:_ flat và agentic (100%), vì một chunk là đủ. _conflict:_ chỉ wiki được điểm (q11, mục 6), nhờ bước biên dịch đặt các fact từ nhiều trang cạnh nhau và bắt mô hình viết `CONFLICT:`; flat, agentic, graph và hybrid đều chọn phía PDFKit (0,5). _aggregation:_ wiki 100%, vì q07 đúng nhờ trang `graph-analysis` đã tổng hợp cả betweenness, PageRank và eigencentrality, còn flat thì nói "context does not say how Betweenness treats direction" (0,5). _multi_hop:_ hybrid 100%, nhờ q18 (graph và chunk cùng đưa `deprecation-process` + timeline alpha/beta). _cross_component:_ flat và hybrid 100%; graph thua ở q14 (0): subgraph đi qua các trang Timeline API/getting-started nên không chọn đúng chunk "every change applies identically" của `timeline-react-migration`. Wiki thua nhiều single_hop (q01, q20 = 0). Với q01, lỗi nằm ở **truy hồi trên wiki** chứ không phải do thiếu fact: `rendering-performance.md` có `webGLSupport()` nhưng BM25 trên 220 chunk wiki không đưa chunk đó vào top-6 (đã kiểm tra). Với q09, fact "reopened when returning to network mode" không có trong trang wiki nào; nhiều khả năng nó bị rơi ở bước ghi chú (≤ 10 fact/trang).
2. **Recall và accuracy:** recall giải thích được closed_book (0% → 10%), nhưng giữa các hệ có retrieval thì recall gần như bằng nhau (92–98%) mà accuracy chênh 76–94%. _Recall cao mà vẫn sai:_ wiki có 8 câu recall = 1 nhưng điểm < 1 (q01, q09 = 0). Lý do là recall của wiki đếm slug được _trích dẫn_ trong trang wiki, không phải nội dung gốc. Flat có q11 (recall 1, điểm 0,5: đủ trang nhưng không nêu mâu thuẫn) và q07 (recall 1, điểm 0,5). Ngược lại, flat q09/q10 recall 0,5 vẫn được 1, vì một trang là đủ nội dung.
3. **Hoà vốn:** N\* = chi phí index / (chi phí/câu của baseline − chi phí/câu của hệ). So với flat (0,00333 USD/câu), wiki tốn 0,00411 và graph 0,00634 mỗi câu, tức **đắt hơn ở mỗi lần hỏi** (context dài hơn: 1 556 và 2 625 so với 1 117 token vào). Mẫu số âm nên **không bao giờ hoà vốn về tiền**: wiki (0,61 USD) và graph (0,70 USD) chỉ đáng làm nếu trả tiền cho chất lượng. Wiki đổi được câu conflict q11 (+0,5), nhưng đánh đổi −18 điểm accuracy tổng. Hybrid (+0,70 USD index cho graph, đắt hơn flat 0,0033 USD/câu) không hơn flat có ý nghĩa thống kê.
4. **Kiểm tra tay 5 câu: đồng ý 4/5.** Flat q11 = 0,5 (chọn PDFKit, không nêu mâu thuẫn): đồng ý. Wiki q01 = 0 (từ chối trả lời dù docs có): đồng ý. Graph q14 = 0 (nói "không đủ để xác nhận"): đồng ý. Flat q07 = 0,5 (thiếu betweenness): đồng ý. Hybrid q18 = 1: **không đồng ý**, câu trả lời thiếu fact "major version khoảng 1 năm/lần" (1/3 ý), theo thang của chính judge chỉ đáng 0,5. Judge còn tự ghi "omits … roughly yearly cadence". Đây là dấu hiệu judge nương tay với câu trả lời dài, nhiều chú thích, nói chắc. **Thiên lệch có thể có** khi judge cùng model với generator: tự ưu ái văn phong của chính mình (Panickssery et al. 2024), ưu tiên câu dài và chi tiết (Zheng et al. 2023). Ngược lại, judge khá khắt khe với câu rào đón ("Only partly" ở agentic q10 → 0,5).
5. **Ý nghĩa thống kê** (bootstrap 1000 lần trên 25 câu, CI 95% của hiệu accuracy): agentic − flat = −4 điểm [−10, 0]; hybrid − flat = −2 [−8, +4]; graph − flat = −8 [−18, 0]; hybrid − agentic = +2 [−6, +10] đều **chứa 0**, nên chưa đủ bằng chứng hệ nào hơn. Chỉ wiki − flat = −18 [−34, −4] và flat − closed_book = +84 [+74, +94] là khác biệt có ý nghĩa. Với n = 25, mức chênh dưới khoảng 10 điểm không nên kết luận.

**Bonus:** _(a) Graph thắng flat ≥ 15 điểm trên multi_hop + cross_component + conflict:_ **không đạt**. Hybrid 93,8% so với flat 87,5% (+6,3 điểm), graph 68,8% (thấp hơn). _(b) Global summaries_ (`kb/global_summaries.py`): Louvain trên phần ngữ nghĩa của đồ thị (983 node, 2 750 cạnh) cho 14 cộng đồng; tóm tắt 11 cộng đồng có ≥ 2 trang (11 lời gọi strong, ≈ 0,15 USD); trả lời kiểu map-reduce (11 lời gọi fast map + 1 strong reduce = 12 lời gọi/câu). Trên `aggregation`: q07 = 1,0 (cộng đồng "centrality" chứa đủ 3 độ đo), q21 = 0 (bản tóm tắt ≤ 15 bullet làm mất danh sách 17 ngôn ngữ, nên trả lời "does not cover"), tức **50% so với 75% của flat**. Thêm 4 câu multi_hop: 0/4. Global summary hợp với câu hỏi "chủ đề/xu hướng", nhưng làm mất chi tiết liệt kê mà câu aggregation của lab cần.

**Giới hạn:** 25 câu (loại conflict n = 1, aggregation n = 2), một lần chạy, judge cùng model với generator (kiểm tay 4/5), token của `claude-cli` là ước lượng, giá là giá niêm yết chứ không phải hoá đơn. Latency gồm cả 2–3 s khởi động CLI mỗi lời gọi.

## 8. Khuyến nghị

> _"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG với `heading_chunks` + BM25** làm mặc định, cộng một **bước biên dịch wiki chạy offline chỉ để lint mâu thuẫn**, vì…"_

Flat đạt 94% với chi phí và độ trễ thấp nhất trong các hệ có retrieval (0,0033 USD, 4,1 s). Không hệ nào hơn nó có ý nghĩa thống kê (mọi CI đều chứa 0). Wiki và graph không bao giờ hoà vốn về token vì context lúc hỏi dài hơn. Tuy vậy, wiki là hệ duy nhất bắt được mâu thuẫn PDF (q11) và đã liệt kê 40 dòng `CONFLICT:`, rất có giá trị cho đội viết tài liệu. Vì vậy tôi sẽ dùng wiki như một công cụ QA tài liệu (khoảng 0,6 USD mỗi lần build) thay vì làm đường trả lời chính. Hybrid (98% recall) đáng cân nhắc khi câu hỏi multi-hop chiếm tỉ lệ lớn, còn graph thuần thì cần thêm quan hệ phủ định (ví dụ `HAS_NO_DEPENDENCY`) trước khi dùng được cho câu hỏi kiểu "có cần X không".

---

_Ghi chú thực hiện:_ ngoài các TODO, tôi sửa vài lỗi chạy trên Windows: `read_page` lấy slug bằng `Path.stem`; I/O dùng `encoding="utf-8"`; provider `claude-cli` gọi thẳng `claude.exe` thay vì shim `.CMD` và truyền stdin dạng UTF-8. Mọi số liệu ở trên lấy từ lần chạy của chính repo này (`out/bench_results.jsonl`).
