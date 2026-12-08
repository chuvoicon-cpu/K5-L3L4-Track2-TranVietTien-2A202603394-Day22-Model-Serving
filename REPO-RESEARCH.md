# Nghiên cứu repo LAB 22 · Model Serving

Repo cung cấp bộ thí nghiệm để chọn **engine, quant và số slot** cho một workload tiếng Việt. Bốn phép đo trả lời bốn câu hỏi khác nhau. KV xác định chi phí bộ nhớ, thứ tự prompt giải thích chi phí prefill, quant ladder kiểm tra tốc độ và chất lượng, sweep tìm tải có thể phục vụ theo SLO. Để dùng knee trong khuyến nghị, cần suy ra từ sweep của chính cấu hình được chọn. [README](README.md) · [Rubric](RUBRIC.md)

## Kiến trúc và luồng dữ liệu

| Thành phần | Trách nhiệm |
| --- | --- |
| [`data/configs/`](data/configs/) | Năm config Qwen3 dense dùng để tính KV từ số lớp, số KV head và kích thước head. |
| [`data/logix/`](data/logix/) | Workload LogiX-VN synthetic. Có system prompt, 18 schema tool, 40 câu hỏi, 30 task chấm được chia đều thành 10 loại và văn bản đầu vào cho KLD. [Script sinh dữ liệu](tools/make_data.py#L248) |
| [`steps/`](steps/) | Bốn CLI gọi thư viện chung và các binary llama.cpp. Các kết quả được ghi kèm thời điểm, engine và thông tin máy. [Metadata và đầu ra](steps/_common.py#L19) |
| [`servekit/`](servekit/) | Khởi động/dừng tiến trình server và đợi `/health`, dựng ChatML, đọc stream HTTP/SSE, tính thống kê tải và vẽ SVG. Lớp đo chạy bằng Python 3.11+ stdlib. [Vòng đời server](servekit/server.py#L45) · [Client](servekit/client.py#L66) · [Thống kê tải](servekit/load.py#L49) |
| [`reference/`](reference/) và [`guide/`](guide/) | Bộ số tham chiếu M4, báo cáo mẫu và guide offline. Script build ghép các mảnh HTML, nhúng JSON tham chiếu và đầu ra verifier chạy trên bản mẫu. [Build guide](guide/_src/build.py) · [Build hình README](tools/make_figures.py#L314) |
| [`results/`](results/) và [`submission/`](submission/) | Số đo JSON/SVG, log server tại `results/logs/`, ngưỡng gate và báo cáo. [Verifier](verify.py#L143) |

Luồng runtime là CLI → tiến trình `llama-server` trên localhost → `POST /completion` với `stream: true` → đo trên đồng hồ client và đọc `timings` của server → tổng hợp JSON/SVG → đối chiếu với báo cáo. Các schema LogiX nằm trong prompt để tạo workload đại diện. Các bước đo gửi prompt và quan sát token sinh ra, nên kết quả chỉ nói về inference và phần chấm câu trả lời. [Server](servekit/server.py#L45) · [Client](servekit/client.py#L66) · [Prompt](servekit/prompts.py#L27)

## 1. KV cache và ngân sách context

Với attention chuẩn và cùng kiểu dữ liệu cho K/V, công thức là `2 × số lớp × số KV head × head_dim × byte/phần tử`. Dùng KV heads thay cho số query heads. Với f16, mỗi phần tử là 2 byte. Với q8_0, trung bình là 34/32 byte cho mỗi phần tử, đã tính scale. Hàm có nhánh từ chối các config nhận diện được là MLA, hybrid hoặc sliding-window. [Công thức](servekit/kv.py#L21)

| Qwen3 | Lớp | KV heads × head_dim | f16 KiB/token | f16 MiB @ 4.096 cell | f16 MiB @ 32.768 cell |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B / 1.7B | 28 | 8 × 128 | 112 | 448 | 3.584 |
| 4B / 8B | 36 | 8 × 128 | 144 | 576 | 4.608 |
| 14B | 40 | 8 × 128 | 160 | 640 | 5.120 |

Bảng được tính từ [config trong repo](data/configs/) và có trong [kết quả cục bộ](results/kv.json). Hai model có số tham số khác nhau vẫn có thể cần cùng KV nếu hình dạng attention trùng nhau. Ví dụ Qwen3-1.7B với tổng context 16.384 cell để có 4.096 cell/slot ở `-np 4` cần khoảng 1.792 MiB KV f16 theo công thức. Bộ nhớ tiến trình còn gồm weights, compute buffer và overhead. Step 1 bật log verbose, đọc allocation cuối, ưu tiên số cell thực và ghi sai lệch phần trăm. Mẫu 0.6B ở 4.096 cell ghi 448 MiB f16, 238 MiB q8_0 và 126 MiB q4_0, khớp công thức. [Step 1](steps/1_kv.py#L51) · [Parser](servekit/kv.py#L72) · [KV tham chiếu](reference/m4air16-qwen3-0.6b/kv.json)

## 2. Thứ tự prompt và TTFT

A đặt khối system + tool cố định trước giờ và câu hỏi. B đặt giờ trong system trước khối chung. Step 2 khởi động server mới cho mỗi biến thể, dùng 1 slot, bỏ lượt warm-up và mặc định đo 20 lượt. TTFT là thời gian từ lúc client ghi request đến event nội dung đầu tiên. `cache_n` và `prompt_n` cho biết lượng công việc prefill được tái sử dụng và phải tính lại. [Dựng prompt](servekit/prompts.py#L41) · [Step 2](steps/2_prompt_order.py#L33) · [Đồng hồ client](servekit/client.py#L85)

| Biến thể trên M4, Qwen3-0.6B Q4_K_M | TTFT trung vị | Token lấy từ cache, trung vị |
| --- | ---: | ---: |
| A, reuse 0 | 70 ms | 2.990 |
| B, reuse 0 | 3.528 ms | 14 |
| B, reuse 256 | 3.808 ms | 14 |

Với B, giờ đổi gần đầu làm prefix chung ngắn đi. Trong số đo mẫu, reuse 256 giúp thí nghiệm cắt ghi chú cũ ở đầu từ 3.261 ms xuống 56 ms. Hai thí nghiệm lần lượt kiểm tra thay nội dung ở đầu và bỏ đoạn ở đầu, nên cho kết quả khác nhau. Probe Qwen3-8B trên cùng loại máy cho TTFT lạnh khoảng 32–44 giây và một mẫu A đã warm là 0,66 giây. [Prompt order tham chiếu](reference/m4air16-qwen3-0.6b/prompt_order.json) · [Probe 8B](reference/m4air16-qwen3-8b-probe.json)

## 3. Quant ladder và gate chất lượng

`llama-bench` đo pp512 (prefill) và tg128 (decode), mặc định 5 lần. `llama-perplexity` tính mean KLD, tỷ lệ trùng token top-1 và tỷ lệ perplexity so với base logits. Baseline KLD đến từ file `.kld` hoặc tính từ GGUF 16-bit bằng `--base-model`. Điểm tiếng Việt đo bằng greedy decoding trên 30 task, chấm bằng cách trích đáp án và so với tập giá trị chấp nhận. Baseline tiếng Việt mặc định là bản GGUF lớn nhất trong danh sách, có thể chỉ định bằng `--reference`. Gate áp ngưỡng KLD + same-top và mức tụt điểm tiếng Việt theo **điểm phần trăm**. Cửa context dài được để trống. [Step 3](steps/3_quant.py#L37) · [Luật chấm](servekit/prompts.py#L77)

| Bản 0.6B trên M4 | GiB | Decode tok/s | Prefill tok/s | Mean KLD | Same-top | Điểm VI | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Q4_K_M | 0,37 | 141,0 ± 11,0 | 1.584 | 0,0573 | 84,98% | 16/30 | Trượt |
| Q8_0 | 0,60 | 102,9 ± 2,0 | 1.897 | 0,0006 | 98,04% | 23/30 | Qua |
| BF16 | 1,12 | 67,6 ± 0,9 | 1.538 | 0 | 99,95% | 22/30 | Qua |

Ngưỡng mẫu là KLD ≤ 0,10, same-top ≥ 85%, tụt điểm VI ≤ 5 điểm %. Q4_K_M nhanh hơn Q8_0 khoảng 37% ở decode nhưng trượt ngưỡng same-top và mất 6/30 câu so với BF16. Một câu đã tương ứng 3,33 điểm %, nên chênh 23/30 và 22/30 có độ phân giải thấp. Các số prefill dao động theo lần đo và điều kiện nhiệt của máy mẫu. [Quant tham chiếu](reference/m4air16-qwen3-0.6b/quant.json) · [Báo cáo mẫu](reference/REPORT-example.md)

## 4. Open-loop sweep, knee và goodput

Bộ tạo tải chuẩn bị trước lịch gửi. Mỗi coroutine gửi theo offset của mình và có thể chạy đồng thời với request trước đó. Khoảng cách giữa các lượt được lấy từ Gamma, mặc định shape 1 cho khoảng cách mũ trước chuẩn hóa. Sau đó script co giãn cả lịch để request cuối đến đúng `n / rate`. Cùng seed giữ nguyên hình dạng lịch giữa các mức tải và số slot. Khi dùng mặc định, script warm-up hai đợt song song, cấp 4.096 context/slot, ép sinh 32 token với `ignore_eos` và suy ra thang rate từ một request chạy riêng. [Lịch gửi và percentile](servekit/load.py#L20) · [Step 4](steps/4_sweep.py#L36)

- **TTFT p95** dùng nearest-rank, với 20 request thành công là giá trị thứ 19 sau sắp xếp. **ITL p50/p95** là percentile của ITL trung bình theo request. Client đo giữa các event nội dung nên các engine gộp nhiều token vào một event có thể cho số ITL khác cách đo từng token.
- **Achieved RPS** tính số request thành công chia cho thời gian toàn lượt, gồm đoạn chờ các request cuối hoàn thành. **Goodput** chỉ đếm request thành công đạt cả TTFT và ITL trên từng request. Cờ `stable` dùng tốc độ hoàn tất của toàn bộ lượt, ngưỡng 90% và hiệu chỉnh gần đúng theo E2E điển hình.
- **Knee trong code** là rate cao nhất thuộc dãy liên tiếp từ rate thấp nhất có TTFT p95 đạt ngưỡng, không lỗi và không bị gắn cờ queue không ổn định. ITL tham gia goodput, còn phép chọn knee chỉ đọc TTFT. Khi báo SLO có cả hai chỉ tiêu, cần nêu rõ thống kê ITL tại điểm chọn.

[Client streaming](servekit/client.py#L91) · [Định nghĩa thống kê](servekit/load.py#L40) · [Knee](servekit/load.py#L82)

| Slot | Knee mẫu (req/s) | Goodput tại knee (req/s, làm tròn) |
| ---: | ---: | ---: |
| 1 | 2,683 | 2,16 |
| 2 | 4,024 | 2,84 |
| 4 | 2,683 | 2,29 |
| 8 | 2,012 | 1,57 |

**Khác biệt quan trọng trong báo cáo mẫu:** `sweep.json` ghi model **Q4_K_M**, còn báo cáo chọn **Q8_0** vì gate. Do đó 4,024 req/s và 2,84 goodput chứng minh kết quả cho Q4_K_M trên M4 với shared prefix. Cần sweep Q8_0 để biết knee của Q8_0. Số trên cũng chỉ áp dụng trong phạm vi workload, phần cứng và điều kiện cache đã đo. [Sweep tham chiếu](reference/m4air16-qwen3-0.6b/sweep.json) · [Khuyến nghị mẫu](reference/REPORT-example.md#khuyến-nghị)

## Trạng thái workspace

- `results/kv.json` có năm phép tính, `server_checks` rỗng. Ba JSON của các bước còn lại chưa có. `submission/gate.json` có ba ngưỡng `null` và `why` rỗng. Báo cáo còn 17 chỗ điền. [KV](results/kv.json) · [Gate](submission/gate.json) · [Báo cáo](submission/REPORT.md)
- `python3 verify.py` trả mã 1 với **7 PASS, 5 FAIL**. Năm lỗi là thiếu ba JSON, thiếu đối chiếu KV với server và báo cáo còn chỗ điền. [Verifier](verify.py#L143)
- Shell có Python 3.14.4 dưới tên `python3`. Trong lượt khảo sát, các binary llama.cpp chuẩn chưa có trên PATH, `LLAMA_BIN_DIR` chưa đặt và `models/` chỉ có hai file tải dở 1.7B. Chưa chạy benchmark GGUF trên máy này. [Quy tắc tìm binary](servekit/server.py#L14) · [Quy tắc tìm model](steps/_common.py#L60)
- Bộ test chạy với pytest từ cache cục bộ và cho kết quả **41 passed** trong 0,82 giây khi chạy ngoài sandbox với quyền mở cổng localhost. Trong sandbox, hai ca HTTP dừng ở lúc fake server bind `127.0.0.1:0`. Bộ test kiểm tra công thức KV, parser log, mô hình tải, percentile, gate và verifier trên dữ liệu tham chiếu. [Test servekit](tests/test_servekit.py) · [Test verifier](tests/test_verify.py)

## Các điểm cần lưu ý khi dùng kết quả

| Điểm | Hệ quả |
| --- | --- |
| README cho phép 10 lượt prompt khi thiếu thời gian, verifier vẫn yêu cầu 20 lượt mỗi biến thể. Sweep cũng có thể tự dừng trước 4 mức ở tải cao, trong khi verifier đòi ít nhất 4 mức mỗi đường. | Báo cáo có thể giải thích phép đo rút gọn theo rubric dù verifier báo FAIL. [README](README.md) · [Sweep](steps/4_sweep.py#L89) · [Verifier](verify.py#L49) |
| Verifier kiểm tra trường `knee_rate`, chuỗi chứa “open”, vài số xuất hiện trong báo cáo và timestamp nhúng trong JSON. | PASS xác nhận một số điều kiện cấu trúc. Cần tự đối chiếu model, `np`, rate, SLO, chất lượng và thời điểm chốt ngưỡng từ nguồn số đo. [Verifier](verify.py#L63) |
| `kld()` kiểm tra đọc được mean KLD, còn gate sử dụng thêm `same_top_pct` theo format log. Các bước 2–4 ghi JSON chính cuối lượt. | Binary có format đầu ra khác có thể chặn phép đo. Khi một lượt dài dừng giữa chừng, log có thể đã có trong khi JSON tổng hợp chưa được ghi. [KLD](steps/3_quant.py#L64) · [Prompt output](steps/2_prompt_order.py#L96) · [Quant output](steps/3_quant.py#L141) · [Sweep output](steps/4_sweep.py#L113) |
| Downloader kiểm SHA-256 khi hoàn tất file tải, nhưng bỏ qua file đã có đúng độ dài. Khi resume, code mở file ở chế độ append theo kích thước đã có. | Độ dài cuối và SHA-256 có ý nghĩa khác nhau. Với file đã có sẵn, có thể đối chiếu digest trong manifest khi cần xác minh nguồn. [Downloader](tools/get_models.py#L25) |

Một trình tự hoàn thành lab phù hợp với trạng thái hiện tại là chuẩn bị binary và cặp quant cùng model, chốt gate/SLO và dự đoán prompt, đối chiếu KV, chạy prompt order và quant, rồi sweep bản qua gate. Với Qwen3-1.7B, `--tier 8gb` tải Q4_K_M và Q8_0. Task 3 vẫn cần base logits tương ứng hoặc GGUF 16-bit để tự sinh logits. Dùng đường dẫn `--model` tường minh nếu thư mục có nhiều model. Ghi engine, quant, slot, knee, TTFT/ITL và goodput cùng cấu hình trong báo cáo. [Downloader](tools/get_models.py#L25) · [Step 3](steps/3_quant.py#L99) · [Khung báo cáo](submission/REPORT.md)
