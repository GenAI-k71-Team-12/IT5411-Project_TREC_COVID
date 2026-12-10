# Chương: Sinh snippet, sản phẩm Web và kịch bản demo

> **Dữ liệu kiểm thử: 2026-12-11. Người viết: Người 4.** Các số liệu trong chương được đo trên
> máy NVIDIA RTX 3050 Ti Laptop 4 GB, dùng Doc Store 19/05/2020 gồm **128.162 bài** và các run
> chính thức của Người 1 (BM25), Người 2 (Dense), Người 3 (Fusion + Rerank). Mã nguồn tương ứng
> nằm trong `src/trec_covid/snippet/`, `src/trec_covid/web/` và `scripts/06_serve_web.py`.

## 1. Vị trí của phần Snippet và Web trong pipeline

Pipeline của nhóm gồm bốn giai đoạn:

1. **Tiền xử lý và chỉ mục**: Doc Store (title + abstract), chỉ mục BM25, chỉ mục FAISS.
2. **Truy hồi**: BM25 lấy top-1000, Dense/MedCPT lấy top-1000.
3. **Dung hợp và tái xếp hạng**: Convex Fusion (`α = 0,4`) lấy top-1000, Cross-Encoder chấm lại top-50.
4. **Sinh snippet và hiển thị**: với 10 bài trên trang hiện tại, tách abstract thành câu, chọn một
   câu liên quan nhất, tô sáng từ khóa, rồi trả về Flask.

Phần của Người 4 **không thay đổi** logic truy hồi, dung hợp hay tái xếp hạng của Người 1–3.
Nó nhận danh sách đã xếp hạng, chỉ xử lý phần trình bày và sinh dẫn chứng. Nhờ vậy, thay đổi
snippet không làm thay đổi thứ hạng hay các chỉ số đánh giá của pipeline.

## 2. Sinh snippet

### 2.1. Tách câu y sinh

Hàm `split_sentences()` trong `src/trec_covid/snippet/splitter.py` tách câu bằng luật, không dùng
mô hình học sâu. Cách này có ba lợi ích: chạy được offline, không phát sinh thêm phụ thuộc, và
không làm chậm thêm giai đoạn hiển thị.

Bộ tách câu chỉ cắt khi sau dấu `.`, `?`, `!` là khoảng trắng rồi một ký tự mở đầu câu hợp lệ
(chữ hoa, chữ số, dấu ngoặc mở hoặc trích dẫn). Nó bỏ qua các trường hợp thường gặp trong văn bản
y sinh:

- viết tắt: `et al.`, `e.g.`, `i.e.`, `Fig.`, `No.`, `vs.`, `Dr.`, `approx.`, `ref.`;
- đơn vị: `mg.`, `ml.`, `kg.`, `µg.`, `ng.`, `cm.`, `mm.`;
- tên viết tắt: `J. Smith`, `U.S.`;
- số thập phân: `0.5`, `1.25`;
- dấu ba chấm và dấu ngoặc đóng: `data.) The next`.

Điểm quan trọng là **năm kết thúc câu vẫn phải cắt**. Ví dụ `in 2019. The next study` được tách
thành hai câu, khác với cách xử lý thô “số trước dấu chấm thì không cắt”. Unit test
`test_reassembling_sentences_preserves_all_text` xác nhận phép ghép lại các câu không làm mất nội
dung của văn bản gốc.

### 2.2. Chọn câu dẫn chứng

`SnippetGenerator` trong `src/trec_covid/snippet/scorer.py` thực hiện các bước:

1. Lấy abstract của 10 bài trên trang hiện tại.
2. Tách thành câu, bỏ câu quá ngắn, câu chỉ có số, câu bản quyền, DOI/URL hoặc boilerplate.
3. Giữ tối đa **5 câu** có chứa ít nhất một từ khóa của truy vấn.
4. Chấm điểm từng cặp `(query, câu)` bằng **MedCPT Cross-Encoder** — dùng lại đúng instance đã
   nạp cho bước rerank, không nạp thêm mô hình thứ hai.
5. Chọn câu điểm cao nhất; nếu bằng điểm thì chọn câu xuất hiện sớm hơn.
6. Nếu không có câu nào chứa từ khóa, trả về câu đầu tiên với `score = 0.0` và vẫn đánh dấu
   `has_abstract = True`.

Cross-Encoder trả về **logit**, không phải xác suất, nên hệ thống không dùng ngưỡng xác suất.
Điều kiện “có ít nhất một từ khóa” đóng vai trò ràng buộc độ liên quan; nếu mô hình lỗi, generator
ghi log cảnh báo và chuyển sang điểm từ vựng (số từ khóa khớp / tổng số từ khóa).

Kết quả được cache theo khóa `(sha1(query)[:16], cord_uid)`, giới hạn **500 mục** theo LRU. Nhờ đó,
khi người dùng quay lại trang cũ hoặc tải lại cùng truy vấn, snippet gần như trả về tức thời.

### 2.3. Tô sáng và cắt câu an toàn

Hàm `highlight_terms()` **escape HTML trước**, sau đó mới bọc từng từ khóa bằng
`<mark class="hl">`. Cách làm này tránh lỗi XSS và tránh việc regex chạy trên chuỗi HTML đã bị
escape. Từ khóa được so khớp sau khi chuẩn hóa chữ thường và dùng bộ stemmer hậu tố nhẹ
(`-s`, `-es`, `-ies`, `-ing`, `-ed`, `-ly`), không cần thêm thư viện.

Câu dài hơn **40 từ** được cắt thành cửa sổ quanh từ khóa đầu tiên, thêm dấu `…` ở đầu/cuối nếu
cần. Bất biến là **không được làm mất từ khóa** đang tô sáng. Snippet luôn là **trích nguyên văn**
từ abstract, không tóm tắt bằng mô hình sinh văn bản.

### 2.4. Bài không có abstract

Với 26.734 bài (20,86%) không có abstract, generator trả về:

- `sentence = ""`, `sentence_index = -1`, `score = 0.0`;
- `has_abstract = False`;
- `highlighted_html = '<span class="text-muted">Không có tóm tắt</span>'`.

Card vẫn hiển thị title, authors, journal, ngày, DOI và điểm xếp hạng; dòng “trích nguyên văn từ
abstract” chỉ xuất hiện khi bài thực sự có abstract. Trường hợp chỉ có title không làm vỡ UI.

### 2.5. Cấu hình

`configs/snippet.yaml` giữ các tham số chính:

| Tham số | Giá trị |
|---|---|
| `documents_per_page` | 10 |
| `max_sentences_per_doc` | 5 |
| `sentences_in_output` | 1 |
| `scoring.method` | `cross_encoder` |
| `scoring.model` | `ncbi/MedCPT-Cross-Encoder` |
| `highlight.stem` | `true` |
| `highlight.css_class` | `hl` |
| `truncate_words` | 40 |
| `cache.max_entries` | 500 |

## 3. Sản phẩm Web

### 3.1. Kiến trúc

`SearchService` trong `src/trec_covid/web/service.py` nạp một lần khi khởi động:

- Doc Store 8 trường: `cord_uid`, `title`, `abstract`, `authors`, `journal`, `publish_time`,
  `doi`, `pmcid`;
- retriever BM25 (`bm25s`);
- retriever Dense (FAISS + MedCPT Query Encoder);
- Cross-Encoder dùng chung cho rerank và snippet;
- `SnippetGenerator` và cấu hình fusion/snippet.

Mỗi truy vấn đi qua các bước:

```
BM25 top-1000 ─┐
               ├─> fuse() Convex α=0,4 ─> lọc docid lạ ─> rerank() top-50
Dense top-1000 ┘                                              │
                                                              ├─> cắt trang 10 bài
                                                              └─> snippet 10 bài
```

Docid không có trong Doc Store được **lọc trước khi rerank**. Đây là lỗi tích hợp đã được phát
hiện và sửa: nếu lọc sau rerank, một docid cũ có thể làm `rerank()` ném `KeyError` và biến toàn bộ
truy vấn thành trang lỗi. Regression test dùng `rerank()` thật với một docid giả đã xác nhận.

Rerank và sinh snippet dùng chung một GPU 4 GB, nên hai bước này được đặt trong cùng một khóa
(lock) của `SearchService`; hai request không thể chạy đồng thời rerank/snippet. BM25 và Dense vẫn
chạy ngoài lock. Nhờ vậy, phần dùng GPU được xử lý tuần tự và ổn định hơn trong lúc demo.

### 3.2. Route và trạng thái

Flask app nằm trong `src/trec_covid/web/app.py`:

| Route | Chức năng |
|---|---|
| `GET /` | Trang chủ, nhận `q`, `page`, `debug` |
| `GET /healthz` | Kiểm tra service và số bài đã nạp |

Trang `/` có năm trạng thái: **chưa nhập truy vấn**, **đang tải**, **có kết quả**, **rỗng**
(không có kết quả) và **lỗi** (thân thiện, không lộ traceback). `page` không hợp lệ được đưa về 1;
`page` vượt quá tổng số trang được kẹp về trang cuối.

### 3.3. Card kết quả và phân trang

Mỗi card hiển thị:

- hạng, title (liên kết DOI nếu có);
- authors, journal, `publish_time`, DOI;
- snippet đã tô sáng, kèm nhãn “trích nguyên văn từ abstract”;
- điểm xếp hạng và trạng thái không có abstract.

Phân trang **10 bài/trang**, tối đa 100 trang với `top_k = 1000` của fusion. Link phân trang giữ
nguyên `q` và `debug`, nên chuyển trang không làm mất truy vấn hay chế độ so sánh. Bố cục responsive:
hai cột thông tin trên desktop, một cột trên màn hình nhỏ.

### 3.4. Chế độ so sánh điểm

Khi thêm `debug=1`, giao diện hiển thị thêm:

- thời gian từng tầng: BM25, Dense, Fusion, Rerank, Snippet, tổng;
- bảng điểm của từng bài: hạng BM25, điểm BM25, hạng Dense, điểm Dense, hạng sau Fusion,
  điểm Cross-Encoder và hạng cuối.

Đây là điểm nhấn khi demo vì người xem thấy rõ một bài có thể được BM25 xếp cao nhưng bị Dense
hoặc Cross-Encoder kéo xuống, và ngược lại. Bảng hiện **hạng sau Fusion** chứ không hiện điểm
Fusion; lý do là `BranchScores` chỉ lấy các trường có trong metadata của pipeline hiện tại. Phần
này được ghi rõ trong mục hạn chế.

### 3.5. Tài nguyên cục bộ, không CDN

Toàn bộ CSS, JS và font hệ thống nằm trong `src/trec_covid/web/static/`. Không có
`cdn.`, `unpkg`, `jsdelivr`, `fonts.googleapis` hay `@import`. Khi ngắt mạng và tải lại trang,
giao diện vẫn hiển thị đúng. Đây là yêu cầu bắt buộc của đồ án và cũng là điều kiện để demo trong
phòng không có Internet.

## 4. Kết quả kiểm thử

### 4.1. Kiểm thử tự động

| Nhóm | Kết quả |
|---|---|
| Toàn bộ test suite | **283 passed, 1 skipped** |
| `tests/test_snippet.py` | 27 test |
| `tests/test_web.py` | 24 test |
| Smoke test với index thật (`RUN_SLOW=1`) | Passed |
| Ruff trên `src`, `tests`, `scripts/06_serve_web.py` | Clean |

Test bao phủ: tách câu với viết tắt/đơn vị/năm; chọn câu có từ khóa; fallback; cache; escape XSS;
cắt câu giữ từ khóa; abstract rỗng; phân trang; debug; lỗi 500 thân thiện; 404; asset cục bộ;
title-only; lọc docid lạ trước rerank; tuần tự hóa rerank + snippet.

Lần chạy smoke thật với truy vấn `remdesivir covid treatment` trả về đúng 10 bài, có snippet cho
các bài có abstract và thời gian xử lý dương.

### 4.2. Kiểm tra tích hợp với Người 1–3

Script `scripts/test_search_pipeline.py` chạy trên index thật, không dùng mock:

| Tầng | Kết quả | Top-1 |
|---|---|---|
| BM25 top-20 | 20 bài, đúng `ScoredDocument` | `ljztowrp` (10,8373) |
| Dense top-20 | 20 bài | `4el6qq3n` (0,6234) |
| Convex Fusion | 38 bài sau hợp hai danh sách | `4el6qq3n` (0,6000) |
| Rerank top-50 | 38 bài, rank liên tục | `aosmo568` (8,1562) |
| Residual `judged` | 38 bài | — |
| Ghi/đọc run | 38 dòng, round-trip khớp | — |

Script kiểm tra cả `source`, `rank` liên tục và `score` không tăng. Kết quả: **tất cả pass**.
Ngoài ra, chạy `05_evaluate.py` trên các run có sẵn của Người 3 cho kết quả nhất quán với báo cáo
fusion/rerank:

| Run | nDCG@10 | nDCG@20 | MAP | P@5 | bpref |
|---|---:|---:|---:|---:|---:|
| `rrf.txt` | 0,2050 | 0,2030 | 0,0732 | 0,2400 | 0,3249 |
| `rerank.txt` | **0,2174** | **0,2100** | **0,0751** | 0,2400 | **0,3308** |

Điều này xác nhận phần Web dùng đúng đầu ra của Người 3: rerank không bị thay đổi thứ hạng bởi
lớp snippet hay lớp giao diện.

### 4.3. Độ trễ thực tế

Đo qua `SearchService.from_config()` trên 4 truy vấn đại diện, trang 1, 10 bài:

| Truy vấn | Tổng (ms) | Snippet (ms) | Ghi chú |
|---|---:|---:|---|
| `remdesivir covid treatment` | 5.644 | 212 | Truy vấn đầu, còn cold-start |
| `coronavirus vaccine efficacy` | 696 | 199 | Đã ấm |
| `airborne transmission` | 751 | 178 | Đã ấm |
| `children multisystem inflammatory syndrome` | 627 | 54 | Đã ấm |

Thời gian nạp service khoảng **17 giây** (Doc Store + BM25 + FAISS + MedCPT). Truy vấn đầu sau khi
nạp có thể mất 4–6 giây do GPU còn nguội; các truy vấn sau khoảng **0,6–0,8 giây**. Khi lặp lại
đúng truy vấn và trang, snippet lấy từ cache nên gần **0 ms**. Rerank vẫn là tầng tốn thời gian
nhất (khoảng 500 ms), phù hợp với báo cáo của Người 3.

### 4.4. Kiểm tra giao diện thật

Server chạy tại `127.0.0.1:5000` đã được kiểm tra thủ công:

- `/healthz` trả `{"status":"ok","documents":128162,"page_size":10}`;
- trang chủ, trang kết quả, `debug=1`, trang 2 và các asset đều trả HTTP 200;
- CSS/JS được phục vụ từ `/static/`, không có request ra ngoài;
- snippet có thẻ `<mark class="hl">`, nhãn “trích nguyên văn từ abstract”;
- bài không có abstract hiển thị “Không có tóm tắt”, không lỗi bố cục;
- ngắt mạng và tải lại vẫn render đúng.

## 5. Kịch bản demo

1. **Khởi động** (một lần):
   ```powershell
   python scripts/06_serve_web.py --warmup
   ```
   Cờ `--warmup` chạy truy vấn mặc định `remdesivir covid treatment` để làm nóng model/index.
   Script in số bài, thời gian nạp, thời gian warmup và địa chỉ `http://127.0.0.1:5000`.

2. **Truy vấn chính**: nhập `remdesivir covid treatment`, nhấn tìm. Chỉ ra snippet được tô sáng và
   nhãn trích nguyên văn.

3. **So sánh bốn tầng**: thêm `&debug=1` hoặc bấm liên kết “So sánh điểm”. Giải thích một bài có
   hạng BM25 khác hạng Dense, sau đó được Cross-Encoder đổi thứ tự; chỉ vào bảng thời gian từng tầng.

4. **Phân trang**: sang trang 2, chỉ ra `q` và `debug` vẫn còn trên URL; quay lại trang 1.

5. **Bài không có abstract**: tìm một truy vấn có bài chỉ có title; card vẫn hiển thị và ghi
   “Không có tóm tắt”.

6. **Truy vấn rỗng và lỗi**: xóa ô tìm kiếm để thấy trạng thái hướng dẫn; mô tả trang lỗi thân thiện
   (không lộ traceback).

7. **Offline**: ngắt Wi-Fi, tải lại trang; giao diện và tìm kiếm cục bộ vẫn chạy.

8. **Nhấn mạnh kiến trúc**: snippet chỉ chạy cho 10 bài của trang hiện tại, không chấm lại toàn bộ
   1000 kết quả; nhờ vậy chi phí tăng thêm chỉ khoảng 0,2 giây mỗi trang.

## 6. Hạn chế và hướng phát triển

- **Cold start khoảng 17 giây** do nạp Doc Store, BM25, FAISS và mô hình. Trong demo nên chạy
  `--warmup` trước khi trình bày.
- **Snippet dùng Cross-Encoder** nên tốn thêm khoảng 50–220 ms/trang; nếu cần nhanh hơn có thể
  chuyển `scoring.method` sang `lexical`, đổi lại chất lượng chọn câu giảm.
- **Chưa có qrels cho snippet**, nên chất lượng chọn câu mới được đánh giá thủ công trên các truy vấn
  mẫu, chưa có metric tự động.
- **Fallback khi không có câu chứa từ khóa** trả về câu đầu tiên; với một số abstract, câu này có
  thể là boilerplate. Hướng cải thiện là trả về câu không phải junk đầu tiên.
- **Bảng debug chưa có điểm Fusion**, chỉ có hạng sau Fusion; có thể bổ sung nếu mở rộng metadata
  của tầng fusion.
- **Bài sau top-50** dùng điểm fusion thay vì điểm Cross-Encoder; nhãn “Điểm xếp hạng” được dùng
  để tránh gợi ý rằng mọi bài đều được chấm lại.
- **20,86% bài không có abstract** là giới hạn của dữ liệu, không phải lỗi UI.
- **GPU 4 GB** buộc rerank và snippet chạy tuần tự; nếu chạy song song có thể OOM.

## 7. Câu hỏi phản biện thường gặp

- **“Snippet có phải do mô hình sinh ra không?”** Không. Câu được chọn là câu nguyên văn trong
  abstract; mô hình chỉ dùng để chấm điểm lựa chọn, không sinh chữ.
- **“Vì sao không tóm tắt bằng LLM?”** Yêu cầu của đồ án là dẫn chứng nguyên văn để kiểm chứng;
  tóm tắt sinh có thể tạo thông tin không có trong bài.
- **“Vì sao chỉ chấm 5 câu mỗi bài?”** Giới hạn chi phí. Với 10 bài/trang, tối đa 50 cặp
  `(query, câu)`, phù hợp GPU 4 GB và vẫn bao phủ các câu có từ khóa.
- **“Vì sao dùng lại Cross-Encoder của rerank?”** Cùng một mô hình đã nạp, tránh tốn thêm VRAM và
  thời gian nạp; chất lượng chấm cặp query–câu phù hợp với mục tiêu chọn dẫn chứng.
- **“Nếu abstract có HTML/script thì sao?”** Toàn bộ nội dung được escape trước khi tô sáng; test
  XSS đã kiểm tra.
- **“Vì sao trang chỉ có 100 trang?”** Fusion giới hạn top-1000, mỗi trang 10 bài. Đây là giới hạn
  có chủ đích của pipeline, không phải lỗi phân trang.
- **“Vì sao lần đầu chậm?”** Cold start của mô hình và index; các lần sau nhanh hơn nhiều, snippet
  lặp lại gần như tức thời nhờ cache.

## 8. Tệp mã nguồn và kiểm thử

| Thành phần | Tệp |
|---|---|
| Tách câu | `src/trec_covid/snippet/splitter.py` |
| Chọn câu, tô sáng, cache | `src/trec_covid/snippet/scorer.py` |
| API snippet | `src/trec_covid/snippet/__init__.py` |
| Cấu hình | `configs/snippet.yaml` |
| Search service | `src/trec_covid/web/service.py` |
| Flask app | `src/trec_covid/web/app.py` |
| Template | `src/trec_covid/web/templates/` |
| CSS/JS cục bộ | `src/trec_covid/web/static/` |
| Script chạy | `scripts/06_serve_web.py` |
| Test snippet | `tests/test_snippet.py` |
| Test web | `tests/test_web.py`, `tests/test_web_smoke.py` |
| Test tích hợp pipeline | `scripts/test_search_pipeline.py` |
