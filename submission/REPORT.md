# LAB 22 · Chọn cấu hình serving cho Trợ lý Vận hành

Nhóm cá nhân · TranVietTien · MSSV 2A202603394 · Đo ngày 2026-12-08 · Intel(R) Core(TM) i7-8650U CPU @ 1.90GHz · RAM hệ thống khoảng 15 GiB · CPU-only · Linux 7.0.0-44-generic.

Engine `llama.cpp version: 1.1.1-dev (build 12977, commit 1579b0254) built with GNU 11.4.0 for Linux x86_64`. Model Qwen3-0.6B, tier thử nhanh. Các lượt server dùng `LLAMA_ARG_THREADS=4`, `LLAMA_ARG_N_GPU_LAYERS=0`. `llama-bench` dùng mặc định 4 luồng của binary. Model BF16 được xác minh SHA-256 theo manifest downloader, sau đó dùng `llama-quantize` build 12977 để tạo Q4_K_M và Q8_0.

## Khuyến nghị

**Qwen3-0.6B-Q8_0.gguf** qua gate chất lượng. Trong sweep gốc, cả 12 điểm tải đều có goodput 0 req/s và không tìm được knee dưới SLO. Trong các điểm ổn định và không lỗi, cấu hình `-np 4` ở tải 0.175 req/s có TTFT p95 thấp nhất, 10.306 s, với ITL p95 529.9 ms. Đây là cấu hình để đo tiếp. Với workload hiện tại, chưa nên triển khai theo SLO đã chốt. Đo bổ sung khi tắt Flash Attention. Goodput cao nhất sau điều chỉnh là 0.029 req/s với `-np 2` ở tải 0.070 req/s, so với 0 req/s trong sweep gốc. Sweep bổ sung vẫn chưa tìm thấy knee thỏa cả TTFT p95 và ITL p95. Khi chọn ngưỡng vận hành, cần dùng kết quả open-loop để tính cả thời gian chờ và ảnh hưởng của decode đồng thời.

| Chỉ tiêu | Giá trị | Nguồn |
| --- | --- | --- |
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0.gguf | `results/quant.json` |
| Số slot để đo tiếp | 4 | `results/sweep.json` |
| Knee TTFT của cấu hình (req/s) | — | `results/sweep.json` |
| Mức đạt cả hai percentile (req/s) | Chưa tìm thấy | `results/sweep.json` |
| SLO ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | `results/logs/lab-plan.txt` |

## 1 · KV calculator

Công thức GQA là `2 × layers × KV heads × head_dim × bytes/phần tử`. FP16 dùng 2 byte/phần tử. q8_0 dùng trung bình 34/32 byte/phần tử, đã tính scale. Số MiB là bytes/token nhân số cell rồi chia 2²⁰.

| Config | Layers | KV heads | Head dim | FP16 byte/token | FP16 MiB tại 4.096 cell |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-14B | 40 | 8 | 128 | 163840 | 640 |
| Qwen3-4B | 36 | 8 | 128 | 147456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147456 | 576 |

Đối chiếu với Qwen3-0.6B Q4_K_M, một slot, `-c 4096`, log verbose. Lấy số cấp phát cuối và dùng số cell thực server báo để tính.

| KV type | Cell thực | Tính (MiB) | Server (MiB) | Lệch (%) |
| --- | ---: | ---: | ---: | ---: |
| f16 | 4096 | 448.00 | 448.00 | 0.00 |
| q8_0 | 4096 | 238.00 | 238.00 | 0.00 |

## 2 · Thứ tự prompt

Dự đoán ghi lúc 16:49 ICT ngày 08/12/2026: A tái sử dụng nhiều token và có TTFT thấp hơn B. B:256 khó phục hồi prefix khi timestamp đổi gần đầu. Dùng `Qwen3-0.6B-Q4_K_M.gguf`, một slot, cùng thứ tự câu hỏi, loại một lượt warm-up cho mỗi biến thể, tối đa 8 token sinh ra.

| Biến thể | Số lượt | TTFT trung vị (ms) | cache_n trung vị | prompt_n trung vị |
| --- | ---: | ---: | ---: | ---: |
| A·reuse 0 | 20 | 3719 | 2990 | 42.5 |
| B·reuse 0 | 20 | 35269 | 14 | 3018.5 |
| B·reuse 256 | 20 | 31001 | 14 | 3018.5 |

TTFT trung vị của B:0 gấp 9.5 lần A. Khi chuyển giờ lên đầu, cache_n giảm từ 2990 xuống 14, còn prompt_n tăng từ 42.5 lên 3018.5. Với reuse 256, cache_n là 14, tương ứng 3018.5 token vẫn phải prefill. Đây là kết quả trên biến thể **đổi timestamp gần đầu**, nên kết luận áp dụng cho kiểu thay đổi đó.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Gate được chốt lúc 16:49:21 ICT ngày 08/12/2026 trước khi sinh base logits. Với tier thử nhanh 0.6B, ngưỡng là mean KLD ≤ 0.10, same-top ≥ 85% và tụt điểm tiếng Việt ≤ 5 điểm phần trăm so với BF16. Với bộ 30 câu, ngưỡng cuối cho phép mất tối đa một đáp án đúng.

KLD so với logits BF16 dùng 8 chunk × 512 token cùng văn bản LogiX. Gate tiếng Việt so đáp án greedy trên 30 task với BF16. Bench pp512 và tg128, mỗi cấu hình lặp 3 lần.

| Bản | GiB | Decode tok/s ± SD | Prefill tok/s ± SD | Mean KLD | Same-top (%) | PPL ratio | Đúng VI | Tụt (điểm %) | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3-0.6B-Q4_K_M.gguf | 0.37 | 41.2 ± 0.7 | 153.7 ± 4.9 | 0.05995 | 85.78 | 1.0481 | 16/30 | 20.00 | Trượt |
| Qwen3-0.6B-Q8_0.gguf | 0.60 | 24.1 ± 1.6 | 89.7 ± 13.8 | 0.00137 | 97.11 | 1.0002 | 22/30 | 0.00 | Qua |
| Qwen3-0.6B-BF16.gguf | 1.12 | 14.0 ± 1.0 | 91.2 ± 11.2 | 0.00000 | 100.00 | 1.0000 | 22/30 | 0.00 | Qua |

Qwen3-0.6B-Q4_K_M.gguf so với BF16 cho tỷ lệ tốc độ decode **2.94×** và prefill **1.68×** trên CPU này. Cửa phân phối qua, cửa task tiếng Việt trượt.

Qwen3-0.6B-Q8_0.gguf so với BF16 cho tỷ lệ tốc độ decode **1.72×** và prefill **0.98×** trên CPU này. Cửa phân phối qua, cửa task tiếng Việt qua.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Dự đoán ghi trước khi đo: hai slot có thể tăng goodput so với một slot, bốn slot có thể tăng ITL trên CPU. Sweep chạy đúng model `Qwen3-0.6B-Q8_0.gguf` với `open-loop poisson`, seed 22, 12 request/mức, prefix chung. Warm-up hai đợt cho mỗi số slot, và ép độ dài output 32 token bằng `ignore_eos`. Các mức dùng cùng mẫu khoảng đến được co giãn theo rate. Tổng context là 4.096 × số slot. Goodput đếm request đạt cả hai ngưỡng trên từng request và tính cả thời gian drain. Request timeout ở 30 giây tính là lỗi. Percentile chỉ tính trên request thành công, nên đọc cột lỗi cùng p95, nhất là ở các mức tải cao.

| Slot | Knee TTFT (req/s) | ITL p50 tại knee (ms) | ITL p95 tại knee (ms) | Goodput tại knee (req/s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | — | — | — | — |
| 2 | — | — | — | — |
| 4 | — | — | — | — |

| Slot | Offered req/s | TTFT p95 (s) | ITL p50 (ms) | ITL p95 (ms) | Achieved req/s | Goodput req/s | Ổn định | Lỗi |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 0.070 | 18.347 | 132.2 | 177.7 | 0.066 | 0.000 | Có | 0 |
| 1 | 0.105 | 21.202 | 146.3 | 195.7 | 0.071 | 0.000 | Có | 2 |
| 1 | 0.140 | 23.194 | 159.0 | 174.4 | 0.060 | 0.000 | Không | 5 |
| 1 | 0.175 | 23.830 | 169.2 | 173.9 | 0.051 | 0.000 | Không | 7 |
| 2 | 0.070 | 15.032 | 300.8 | 344.0 | 0.067 | 0.000 | Có | 0 |
| 2 | 0.105 | 21.596 | 399.5 | 419.5 | 0.068 | 0.000 | Có | 3 |
| 2 | 0.140 | 16.723 | 385.7 | 439.8 | 0.063 | 0.000 | Có | 5 |
| 2 | 0.175 | 20.208 | 410.7 | 429.2 | 0.072 | 0.000 | Có | 5 |
| 4 | 0.070 | 14.439 | 429.3 | 789.6 | 0.038 | 0.000 | Có | 5 |
| 4 | 0.105 | 9.292 | 484.0 | 708.6 | 0.088 | 0.000 | Có | 1 |
| 4 | 0.140 | 9.029 | 470.3 | 707.8 | 0.113 | 0.000 | Có | 1 |
| 4 | 0.175 | 10.306 | 458.9 | 529.9 | 0.153 | 0.000 | Có | 0 |

Sau warm-up, đo một request chạy riêng trên từng cấu hình (`-np 1`: TTFT 3.27 s, E2E 7.16 s, cache_n 2986, `-np 2`: TTFT 3.29 s, E2E 6.91 s, cache_n 2986, `-np 4`: TTFT 3.61 s, E2E 7.22 s, cache_n 2986). Từ E2E của cấu hình đầu, chọn thang rate 0.07, 0.105, 0.14, 0.175, 0.21, 0.279, 0.349, 0.419 req/s dùng chung cho cả sweep. Ở mức tải thấp nhất, ITL p50 theo slot là `-np 1`: 132.2 ms, `-np 2`: 300.8 ms, `-np 4`: 429.3 ms. Trình dừng sớm dùng ngưỡng TTFT bằng 5 lần SLO hoặc hai mức liên tiếp có dấu hiệu hàng chờ tăng. Starter đã dừng sớm ở một số đường, nên mình đo bổ sung các mức còn thiếu trong bốn rate đầu sau khi warm-up server mới, giữ nguyên model, cờ, SLO, seed và số request. Các điểm bổ sung được đánh dấu `phase: continuation` trong JSON. Hệ điều hành suspend từ 17:46 đến 19:08 ICT giữa lần đo đầu của bốn slot tại 0,070 req/s. Điểm này được đo lại và JSON giữ giá trị đo lại. Các mức đánh dấu mất ổn định, có lỗi hoặc vượt TTFT p95 bị loại khỏi knee cùng các mức cao hơn. Dòng khuyến nghị còn đối chiếu ITL p95 tại điểm đo vì hàm tìm knee của starter dùng TTFT p95 làm ngưỡng latency.

![Knee](../results/sweep.svg)

## 5 · Thử điều chỉnh CPU

Đo bổ sung Q8_0 với một slot và context 4.096. Mỗi cấu hình khởi động server riêng, warm-up hai lượt, rồi chạy tuần tự tám prompt đầu của sweep với cùng prefix, seed theo request và 32 token output. Giữ nguyên cache f16, CPU-only và SLO. Số luồng decode và prefill được đặt cùng nhau. Phép đo tuần tự kiểm tra chi phí inference khi mỗi lúc chỉ có một request, nên các số dưới đây không dùng để tính knee.

| Cấu hình | TTFT p50 (s) | TTFT p95 (s) | ITL p95 (ms) | cache_n trung vị | Request đạt cả hai ngưỡng | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 luồng, Flash Attention auto | 3.65 | 4.28 | 173.5 | 2990.0 | 0/8 | 0 |
| 4 luồng, Flash Attention off | 0.95 | 1.07 | 89.4 | 2990.0 | 8/8 | 0 |
| 8 luồng, Flash Attention auto | 3.76 | 4.71 | 278.0 | 2990.0 | 0/8 | 0 |

Với tám request, p95 là quan sát lớn nhất trong số thành công. Có cấu hình đạt hai ngưỡng khi chạy từng request. Kết quả này chỉ dùng để chọn cấu hình cho sweep tiếp theo. [Số đo gốc](../results/cpu_tuning.json)

### Xác nhận với tải open-loop

Giữ Q8_0, 12 request/mức, seed 22, prefix chung, output 32 token và hai ngưỡng SLO. Tắt Flash Attention bằng `LLAMA_ARG_FLASH_ATTN=off` với 4 luồng CPU. Chạy các rate 0.070, 0.105, 0.140 và 0.175 với `-np 2 4` và `--stop-factor 10` trong bản sao tạm để giữ đầy đủ sweep gốc. Goodput tính trên từng request. TTFT và ITL p95 tính trên request thành công, nên đọc kèm cột lỗi.

| Slot | Offered req/s | TTFT p95 gốc (s) | TTFT p95 khi tắt (s) | ITL p95 khi tắt (ms) | Goodput khi tắt (req/s) | Lỗi khi tắt | Ổn định khi tắt |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 0.070 | 15.032 | 5.701 | 179.6 | 0.029 | 0 | Có |
| 2 | 0.105 | 21.596 | 8.725 | 227.5 | 0.000 | 0 | Có |
| 2 | 0.140 | 16.723 | 6.925 | 184.2 | 0.000 | 0 | Có |
| 2 | 0.175 | 20.208 | 5.686 | 154.7 | 0.000 | 0 | Có |
| 4 | 0.070 | 14.439 | 2.675 | 313.4 | 0.000 | 0 | Có |
| 4 | 0.105 | 9.292 | 2.898 | 346.9 | 0.000 | 0 | Có |
| 4 | 0.140 | 9.029 | 4.675 | 370.5 | 0.000 | 0 | Có |
| 4 | 0.175 | 10.306 | 3.417 | 264.3 | 0.000 | 0 | Có |

Knee theo TTFT của starter (req/s). `-np 2`: —, `-np 4`: —. Goodput cao nhất sau điều chỉnh là 0.029 req/s với `-np 2` ở tải 0.070 req/s, so với 0 req/s trong sweep gốc. Sweep bổ sung vẫn chưa tìm thấy knee thỏa cả TTFT p95 và ITL p95. Khi chọn ngưỡng vận hành, cần dùng kết quả open-loop để tính cả thời gian chờ và ảnh hưởng của decode đồng thời.

Chấm lại bộ 30 câu tiếng Việt khi tắt Flash Attention. Điểm mới 23/30, điểm của Q8_0 ở gate gốc 22/30. KLD của bảng quant thuộc cấu hình gốc. [Chi tiết chấm lại](../results/cpu_tuning.json)

![Sweep Q8_0 tắt Flash Attention](../results/cpu_tuned_sweep.svg)

[Số đo sweep bổ sung](../results/cpu_tuned_sweep.json)

## Giới hạn

- Qwen3-0.6B là tier thử nhanh. Kết quả chỉ đại diện cho build, CPU, prompt và số slot đã đo. Cửa context dài chưa đo.
- Bộ VI có 30 câu synthetic, một câu tương ứng khoảng 3,33 điểm %. Mẫu nhỏ và luật trích đáp án có thể làm biến động điểm. Tập KLD nhỏ và cùng miền LogiX.
- Sweep dùng 12 request/mức để giữ thời lượng trên CPU. Với 12 request thành công, p95 nearest-rank là quan sát lớn nhất nên nhạy với một lượt chậm. Seed cố định, prefix chung đã warm và decode 32 token. Khi đổi chiều dài output, seed, cache lạnh hoặc tải dồn, cần đo lại knee. ITL xuất phát từ khoảng cách event nội dung trên client.
- Các lượt bench dùng máy cá nhân trong một phiên, không kiểm soát nhiệt độ và tải nền. Khi áp dụng kết quả, ưu tiên cấu hình thực sự vừa qua gate vừa đạt SLO trên workload cần phục vụ.
