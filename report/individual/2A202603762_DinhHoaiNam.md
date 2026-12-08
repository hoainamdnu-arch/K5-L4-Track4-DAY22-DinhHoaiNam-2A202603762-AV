# Báo cáo Day 22 · Nhánh AV · Đinh Hoài Nam · 2A202603762

Lớp K5 L4, Track 4; bài lab ngày 08/12/2026, hoàn thiện và kiểm tra ngày 09/12/2026. Bài làm gồm TODO 1–8 và Bonus C (cờ tin cậy).

Môi trường thực nghiệm: Windows 11 x64, CPU 12th Gen Intel(R) Core(TM) i5-1235U; Python 3.13.13, NumPy 2.5.5, SciPy 1.18.1, pytest 9.2.0. Môi trường riêng đặt tại `src/av/.venv/`.

Các lệnh thực hiện trong `src/av/` bằng Python của môi trường này:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m pytest -q
.\.venv\Scripts\python.exe -X utf8 run_all.py all
.\.venv\Scripts\python.exe -X utf8 run_all.py select
.\.venv\Scripts\python.exe -X utf8 run_all.py reliability
.\.venv\Scripts\python.exe -X utf8 verify.py --rerun
```

Nguồn số liệu: [results.json](../../src/av/results.json), [sweep.csv](../../src/av/results/sweep.csv), [extrinsic.csv](../../src/av/results/extrinsic.csv), [fusion.csv](../../src/av/results/fusion.csv) và [reliability.csv](../../src/av/results/reliability.csv). Các tệp được sinh trực tiếp bằng mã đã nộp, không sửa số liệu bằng tay.

Quy ước: P, R, F1 và IoU đều dùng thang 0–1; thời gian dùng ms/khung. Chấm detection bằng Hungarian, khoảng cách tâm BEV tối đa 2 m, vùng chấm 50 m; nhãn cần ít nhất 5 điểm trên đám mây sạch. Mean IoU chỉ tính trên các cặp được ghép, không đại diện cho những vật bị bỏ sót.

Các thí nghiệm chẩn đoán bắt buộc ở Q1–Q5 và Q7–Q8 tổng hợp seed 0–4. Chỉ Q6 dùng kết quả chọn cấu hình trên seed 0–2 và báo số cuối trên seed 3–4; không dùng held-out để quyết định cấu hình. Bonus C cũng tách hai tập seed theo quy tắc này.

## 1. Giai đoạn gây nhiều lỗi nhất

Tổng FN theo giai đoạn và FP theo loại, mỗi mức gồm 5 seed × 6 khung, pipeline mặc định (`results.json["failures"]`):

| Mức | FN ground | FN cluster | FN size_filter | FN box_or_merge | FP near_object | FP clutter |
|---|---:|---:|---:|---:|---:|---:|
| easy | 0 | 2 | 0 | 40 | 105 | 2710 |
| hard | 0 | 4 | 20 | 125 | 215 | 4351 |

`box_or_merge` gây nhiều FN nhất: 40/42 ở easy và 125/149 ở hard. Cụm có thể gộp nhiều vật, bị chia mảnh hoặc khớp hộp lệch tâm quá 2 m, nên có điểm và có hộp vẫn chưa chắc được tính TP. Hard còn có 20 FN do lọc kích thước. Đây là cách quy lỗi heuristic của `diagnose_frame`, không phải phép chứng minh nguyên nhân độc lập cho từng vật.

FP chủ yếu là `clutter`: cột, tường, cây cũng có điểm trên mặt đường và có thể vượt qua bộ lọc hình học, trong khi nhãn chấm chủ yếu là các vật thể giao thông. Pipeline không có bộ phân loại ngữ nghĩa để loại các cụm đó. `near_object` gồm hộp thừa nằm gần nhãn, thường liên quan đến việc chia một vật thành nhiều cụm.

Ví dụ easy trên toàn bộ seed: TP = 210, FP = 2815, FN = 42, nên P = 210/3025 = **0.069421**, R = 210/252 = **0.833333** (`faults`, điều kiện sạch). Recall cao vì tìm được phần lớn nhãn; precision thấp vì có rất nhiều hộp dư. Riêng lượt `pipeline` seed 0 có P = 0.070946, R = 0.875000; đây là phạm vi khác với tổng hợp 5 seed.

Mặt đường được ước lượng bằng RANSAC trên ứng viên trong 30 m, lấy mẫu 3 điểm, loại mặt phẳng quá dốc và khớp lại least squares. Với tỉ lệ inlier w = 0.22 và xác suất p = 0.99, số vòng lý thuyết là `log(1-p)/log(1-w^3) = 430.185`, làm tròn lên 431. Bài giữ mặc định 300 vòng theo đề; kết quả thử hữu hạn không thay thế bảo đảm xác suất cho mọi cảnh.

## 2. Ngưỡng mặt đường và khoảng cách gom cụm

Sweep có **180 dòng**: 2 mức × 5 seed × 3 ngưỡng mặt đường × (3 khoảng cách grid + 3 eps DBSCAN), mỗi dòng chạy 6 khung. Không thay đổi lưới quét của đề.

Các dòng dưới là trung bình cộng của 5 dòng seed 0–4 cho từng cấu hình grid trong `results/sweep.csv`, dùng để phân tích độ nhạy:

| Mức | Ground dist (m) | Grid cell (m) | P | R | mean IoU |
|---|---:|---:|---:|---:|---:|
| easy | 0.08 | 0.3 | 0.069275 | 0.830319 | 0.628443 |
| easy | 0.15 | 0.3 | 0.069116 | 0.830319 | 0.628134 |
| easy | 0.30 | 0.3 | 0.069329 | 0.830319 | 0.626957 |
| easy | 0.15 | 0.2 | 0.046224 | 0.874750 | 0.413000 |
| easy | 0.15 | 0.5 | 0.085031 | 0.760448 | 0.825332 |
| hard | 0.08 | 0.3 | 0.073434 | 0.710209 | 0.483885 |
| hard | 0.15 | 0.3 | 0.073237 | 0.708114 | 0.485337 |
| hard | 0.30 | 0.3 | 0.073989 | 0.714074 | 0.479407 |
| hard | 0.15 | 0.2 | 0.060378 | 0.794314 | 0.331552 |
| hard | 0.15 | 0.5 | 0.078386 | 0.572146 | 0.688707 |

Trong lát cắt này, khoảng cách gom cụm ảnh hưởng mạnh hơn. Ở easy, đổi ground dist 0.08–0.30 khi cell = 0.3 không đổi recall; đổi cell 0.2–0.5 khi ground dist = 0.15 làm recall giảm 0.114302 và mean IoU tăng 0.412332. Ở hard, biên độ recall khi đổi ground dist chỉ 0.005960, còn khi đổi cell là 0.222168.

Khoảng cách nhỏ dễ tách một xe thành nhiều mảnh: hộp nhỏ, tâm sai hoặc bị lọc; một số mảnh vẫn ở gần nhãn nên recall có thể cao dù IoU thấp và nhiều FP. Khoảng cách lớn nối được các mảnh của cùng xe, tăng chất lượng hộp và precision, nhưng cũng dễ gộp hai xe hoặc xe với vật nền, làm giảm recall.

`ground_dist` là ngưỡng đếm inlier và khớp lại mặt phẳng; việc giữ điểm vật thể sau đó còn dùng `h_min = 0.25 m`. Với đường tổng hợp gần phẳng, cả ba ngưỡng thường khớp ra mặt phẳng gần nhau nên ít tác động. Điều này không khẳng định ground dist luôn ít quan trọng trên đường thật có dốc, gờ và nhiễu.

## 3. Grid và DBSCAN

So hai cấu hình mặc định, cùng ground dist = 0.15 m; trung bình cộng trên seed 0–4 từ `sweep.csv`:

| Mức | Thuật toán | Cell / eps (m) | P | R | mean IoU | ms/frame |
|---|---|---:|---:|---:|---:|---:|
| easy | grid | 0.3 | 0.069116 | 0.830319 | 0.628134 | 53.054 |
| easy | dbscan | 0.5 | 0.075121 | 0.822871 | 0.673657 | 194.082 |
| hard | grid | 0.3 | 0.073237 | 0.708114 | 0.485337 | 79.240 |
| hard | dbscan | 0.5 | 0.075408 | 0.698570 | 0.524939 | 202.094 |

Grid nối các ô BEV lân cận bằng union-find. DBSCAN kiểm tra láng giềng trong bán kính eps, phân biệt điểm core/border/noise; điểm tự tính là một láng giềng. Mã duyệt điểm theo chỉ số, mở rộng cụm qua core bằng hàng đợi, rồi loại cụm dưới `min_cluster`. Tìm láng giềng dùng `Grid2D`, được SciPy cKDTree tăng tốc trong môi trường này.

DBSCAN tăng mean IoU khoảng 0.0455 ở easy và 0.0396 ở hard, precision nhỉnh hơn nhưng recall giảm nhẹ. Đổi lại, thời gian sweep khoảng 3.66 lần và 2.55 lần grid. Cell và eps không có cùng ý nghĩa hình học, nên đây là so hai cấu hình gần nhau của pipeline, không phải hai bán kính kết nối bằng nhau.

**Thời gian sweep dùng `ground_result` đã tính sẵn**, do đó không bao gồm chi phí khớp mặt đường cho mỗi cấu hình. Bảng độ trễ toàn pipeline ở Q8 là phép đo riêng; không dùng cột này làm độ trễ đầy đủ của hệ thống.

## 4. L-shape và hộp thẳng trục (AABB)

`results.json["boxes"]`: cùng dữ liệu, mặt đường và cụm mặc định; IoU được gộp theo tổng các TP trên seed 0–4:

| Mức | mean IoU L-shape | mean IoU AABB | TP L-shape | TP AABB |
|---|---:|---:|---:|---:|
| easy | 0.629511 | 0.607528 | 210 | 210 |
| hard | 0.483848 | 0.483875 | 361 | 362 |

L-shape quét hướng với bước 1° trong [0, 90°), chiếu điểm lên hai trục vuông góc và tối đa hóa closeness: tổng nghịch đảo khoảng cách tới cạnh gần nhất, có chặn dưới d0 = 0.01 m. Sau đó lấy tâm và hai kích thước từ miền chiếu, đặt chiều dài là cạnh lớn hơn, gói yaw theo tính đối xứng 180° của hộp.

Ở easy, L-shape hơn AABB 0.021983 IoU vì ô tô quay so với trục có thể được khớp sát hơn, trong khi AABB chứa thêm vùng trống. Ở hard, hai số gần như bằng nhau; L-shape không giúp nếu cụm quá thưa, che khuất chỉ còn một cạnh, bị gộp, hoặc đã thẳng trục. Tìm góc tốt không thể khôi phục ranh giới thật của cụm đã sai. Hai tập TP hard lệch một cặp sau lọc/ghép nên đây là so kết quả hai nhánh trên cùng cụm đầu vào, không phải IoU của một tập TP hoàn toàn giống nhau.

## 5. Lỗi cảm biến

`results.json["faults"]`, easy, seed 0–4, pipeline mặc định. Mọi điều kiện giữ cùng **252 nhãn được nhìn thấy trên đám mây sạch** để vật bị lỗi che mất vẫn tính FN:

| Lỗi | Mức | TP | FN | P | R | Giảm R so với sạch |
|---|---:|---:|---:|---:|---:|---:|
| none | 0 | 210 | 42 | 0.069421 | 0.833333 | 0.000000 |
| noise | 0.05 m | 207 | 45 | 0.066029 | 0.821429 | 0.011904 |
| noise | 0.10 m | 201 | 51 | 0.065133 | 0.797619 | 0.035714 |
| noise | 0.20 m | 157 | 95 | 0.054666 | 0.623016 | 0.210317 |
| dropout | 25% | 209 | 43 | 0.064546 | 0.829365 | 0.003968 |
| dropout | 50% | 186 | 66 | 0.057496 | 0.738095 | 0.095238 |
| dropout | 75% | 107 | 145 | 0.061743 | 0.424603 | 0.408730 |
| sector | 90° | 153 | 99 | 0.068641 | 0.607143 | 0.226190 |

Mất ngẫu nhiên 75% điểm gây giảm recall mạnh nhất: 0.408730, tương đương 40.873 điểm phần trăm; mean IoU cũng giảm từ 0.629511 xuống 0.295125. Mật độ thấp phá tính liên thông, làm cụm không đủ điểm, hộp thiếu biên hoặc lọt bộ lọc kích thước. Mất cung 90° gây vùng mù tập trung; nhiễu 20 cm làm ranh giới xe và mặt đường kém rõ, khiến gom cụm và khớp hộp sai.

Lỗi ngoại tham số camera được đo riêng ở Q7: nó không đổi điểm LiDAR, nhưng làm bước xác nhận bằng camera loại nhầm detection. Không chạy dữ liệu thật hoặc dùng dữ liệu VinFast trong bài này.

### Q5b. Cờ tin cậy (Bonus C)

Nguồn: `results.json["reliability"]` và `results/reliability.csv`. Chỉ dùng seed 0–2 để xác định số điểm danh định và chọn ngưỡng; số điểm danh định là median khung easy sạch trên dev, **19480 điểm**. `point_retention` là số điểm hiện tại chia số danh định, không dùng số điểm sạch của chính khung held-out làm tham chiếu.

Với mỗi tín hiệu, ngưỡng DEGRADED = 0.9 × phân vị 2% của dữ liệu dev sạch. Ngưỡng UNRELIABLE = min(k × median sạch, ngưỡng DEGRADED). Quét k trong {0.4, 0.5, 0.6, 0.7, 0.8} và tối đa hóa tỉ lệ UNRELIABLE trung bình trên lỗi nặng trừ hai lần tỉ lệ này trên điều kiện nhẹ/sạch. Lỗi nặng gồm noise 0.2 m, dropout 75%, sector 90° và ngoại tham số 0.2 m/5°; điều kiện nhẹ/sạch gồm none, noise 0.05 m và dropout 25%. Kết quả chọn **k = 0.6**, điểm mục tiêu dev = **0.587963**.

| Tín hiệu | Ngưỡng DEGRADED | Ngưỡng UNRELIABLE |
|---|---:|---:|
| point_retention | 0.751466 | 0.600000 |
| ground_inlier_ratio | 0.282477 | 0.231091 |
| fusion_match_rate | 0.558000 | 0.558000 |

So sánh dùng dấu `<`: tín hiệu thấp hơn ngưỡng mới kích hoạt mức tương ứng. Lấy mức xấu nhất trong ba tín hiệu; bỏ qua tín hiệu thiếu/None. Hai ngưỡng fusion bằng nhau do phép chặn min, nên tín hiệu này có thể chuyển thẳng sang UNRELIABLE.

Tỉ lệ khung có cờ DEGRADED hoặc UNRELIABLE và tỉ lệ riêng UNRELIABLE trên seed 3–4; mỗi điều kiện có 12 khung:

| Điều kiện | Mức | Có cờ held-out | UNRELIABLE held-out |
|---|---|---:|---:|
| sạch easy | 0 | 0.166667 | 0.166667 |
| noise | 0.05 m | 0.166667 | 0.166667 |
| noise | 0.10 m | 0.416667 | 0.166667 |
| noise | 0.20 m | 1.000000 | 1.000000 |
| dropout | 25% | 0.500000 | 0.166667 |
| dropout | 50% | 1.000000 | 1.000000 |
| dropout | 75% | 1.000000 | 1.000000 |
| sector | 90° | 0.583333 | 0.333333 |
| extrinsic | 0.1 m / 2° | 0.583333 | 0.583333 |
| extrinsic | 0.2 m / 5° | 0.916667 | 0.916667 |

Tỉ lệ báo động giả trên easy sạch held-out là **0.166667 = 2/12**; trên hard sạch held-out là **0.250000 = 3/12**. Dev easy sạch có tỉ lệ cờ 0.000000, nên kết quả held-out cho thấy ngưỡng không khái quát hoàn hảo. Giữ nguyên ngưỡng sau khi xem các số này.

Cờ nhạy với dropout mạnh qua lượng điểm, nhiễu mạnh qua inlier mặt đường và khớp camera; lỗi ngoại tham số giữ nguyên LiDAR nên chỉ tín hiệu khớp camera có thể phản ứng. Sector 90° chỉ được gắn cờ 7/12 khung và ngoại tham số 0.1 m/2° cũng chỉ 7/12: mất vùng cục bộ hoặc lệch nhẹ có thể chưa làm các tín hiệu tổng hợp giảm đủ. Báo động giả trên dữ liệu sạch cho thấy mật độ cảnh, che khuất và bỏ sót camera cũng có thể bị hiểu như lỗi cảm biến. Với chỉ 12 khung mỗi điều kiện, một khung làm tỉ lệ đổi khoảng 0.083333. Đây là giám sát heuristic, không phải xác nhận an toàn hoặc bộ chẩn đoán phân biệt chính xác từng lỗi.

## 6. Đề xuất cấu hình và rủi ro còn lại

Tiêu chí chọn: `run_all.py select` nhóm từng cấu hình, tính trung bình P và R **chỉ trên seed 0–2**, rồi tính `F1 = 2PR/(P+R)`. Chọn F1 lớn nhất, nếu hòa ưu tiên recall cao hơn theo mã có sẵn. Seed 3–4 chỉ dùng báo kết quả của cấu hình đã chọn. Nguồn là `results.json["sweep"]["dev_select"]` và các dòng tương ứng trong CSV.

| Mức | Cụm | Cell / eps (m) | Ground dist (m) | P dev | R dev | F1 dev |
|---|---|---:|---:|---:|---:|---:|
| easy | dbscan | 0.8 | 0.15 | 0.082967 | 0.774494 | 0.149878 |
| hard | grid | 0.5 | 0.30 | 0.083293 | 0.620244 | 0.146863 |

Kết quả cuối trên seed 3–4, lấy trung bình hai dòng seed của đúng cấu hình; F1 tính từ P/R trung bình:

| Mức | P held-out | R held-out | F1 held-out | mean IoU held-out |
|---|---:|---:|---:|---:|
| easy | 0.094060 | 0.815422 | 0.168664 | 0.821965 |
| hard | 0.071250 | 0.500000 | 0.124726 | 0.681258 |

Giữ các tham số khác của đề: RANSAC 300 vòng, seed RANSAC = 1, crop 50 m, `h_min = 0.25`, `h_max = 3.5`, L-shape closeness và các bộ lọc kích thước mặc định. DBSCAN dùng `min_pts = 4`, `min_cluster = 8`; grid dùng reach = 1, `min_pts = 8`.

F1 ưu tiên cân bằng hai chỉ số trong không gian tham số của bài; khoảng cách lớn hơn giúp giảm hộp dư và tăng IoU nhưng có thể bỏ sót do gộp vật. Hard held-out chỉ đạt recall 0.500000, cho thấy cấu hình này vẫn có giới hạn rõ rệt. Không đổi cấu hình sau khi xem các số held-out.

Một rủi ro khi lên xe thật là đường dốc hoặc cong: một mặt phẳng toàn cục có thể coi một phần vật cản thấp là mặt đường hoặc giữ nền đường thành vật thể. Kết quả trên đường tổng hợp gần phẳng chưa đánh giá được tình huống đó; cần thử trên chuỗi thực tế đa dạng, có ground truth tách biệt trước khi quyết định vận hành.

## 7. Lệch ngoại tham số camera

- Kết quả tính tay (m): 1.047623 = 30 × tan(2π/180) ≈ 1.05 m tại khoảng cách 30 m.
- Số đo thực nghiệm: easy (0.1 m, 2°): lệch pixel trung vị 39.865080 px, mean IoU 2D 0.439167, recall sau hợp nhất 0.528455, precision sau hợp nhất 0.783133; easy (0.2 m, 5°): 97.084782 px, IoU 2D 0.165041, recall 0.268293, precision 0.417722, lấy từ `results/extrinsic.csv`.

Bảng đối chiếu các hàng easy, tổng hợp seed 0–4, trong tầm nhìn camera khi chấm hợp nhất:

| dt (m) | Yaw (°) | Lệch pixel trung vị | mean IoU 2D | R sau hợp nhất | P sau hợp nhất |
|---|---:|---:|---:|---:|---:|
| 0.0 | 0 | 0.000000 | 1.000000 | 0.780488 | 0.923077 |
| 0.1 | 0 | 4.837068 | 0.909521 | 0.780488 | 0.923077 |
| 0.2 | 0 | 9.679234 | 0.829230 | 0.772358 | 0.913462 |
| 0.0 | 2 | 34.985280 | 0.478794 | 0.577236 | 0.825581 |
| 0.0 | 5 | 87.467206 | 0.193785 | 0.292683 | 0.467532 |
| 0.1 | 2 | 39.865080 | 0.439167 | 0.528455 | 0.783133 |
| 0.2 | 5 | 97.084782 | 0.165041 | 0.268293 | 0.417722 |

Gần trục quang, lệch pixel do quay xấp xỉ `fx × tan(yaw)`: fx = 1000 cho khoảng 34.92 px ở 2° và 87.49 px ở 5°, phù hợp với hàng chỉ có yaw. Trên mặt đất, sai lệch do cùng góc quay tăng theo khoảng cách: 1.047623 m ở 30 m, lớn hơn nhiều so với tịnh tiến 0.1–0.2 m.

Với tịnh tiến ngang, sai lệch pixel gần đúng là `fx × dt / Z`, giảm khi vật xa. Với yaw, sai lệch pixel gần trục quang xấp xỉ không đổi theo Z trong khi hộp của vật xa ngày càng nhỏ, nên IoU 2D dễ xuống dưới ngưỡng 0.3. Hàng yaw 2° không tịnh tiến có median 34.983622 px ở dưới 20 m và 34.987630 px ở từ 20 m trở lên, hỗ trợ nhận xét này. Méo ảnh, góc nhìn và clipping khiến số đo không bằng công thức pinhole lý tưởng tuyệt đối.

Do đó LiDAR có thể giữ nguyên detection 3D nhưng camera chiếu sai vị trí vẫn bác bỏ hộp đúng, gây giảm recall và tạo các cặp xác nhận nhầm. Không diễn giải 1.05 m tính tay thành độ lệch điểm LiDAR trong thí nghiệm này: lỗi chỉ được thêm vào ma trận ngoại tham số camera.

## 8. Hợp nhất camera và LiDAR

Các hàng `scope = fov` trong `results/fusion.csv`, seed 0–4, pipeline mặc định và hiệu chuẩn đúng:

| Mức | P trước | P sau | R trước | R sau | TP trước → sau | FP trước → sau |
|---|---:|---:|---:|---:|---|---|
| easy | 0.087175 | 0.923077 | 0.845528 | 0.780488 | 104 → 96 | 1089 → 8 |
| hard | 0.096311 | 0.916667 | 0.743083 | 0.608696 | 188 → 154 | 1764 → 14 |

Trong FOV, easy tăng precision **83.5902 điểm phần trăm** và giảm recall **6.5040 điểm phần trăm**; hard tăng precision **82.0356 điểm phần trăm** và giảm recall **13.4387 điểm phần trăm**. Hợp nhất chiếu hộp LiDAR lên ảnh, ghép tham lam một-một theo IoU 2D giảm dần, giữ hộp trong FOV nếu IoU ≥ 0.3 với một hộp camera. Hộp ngoài FOV được giữ nguyên vì camera không quan sát được.

Camera mô phỏng lấy hộp từ nhãn thật, thêm nhiễu Gaussian sigma = 4 px vào các cạnh và bỏ sót ngẫu nhiên 10%, **không sinh hộp camera dương tính giả**. Vì thế precision sau hợp nhất rất lạc quan so với camera thật. Camera bỏ sót hoặc hộp LiDAR không khớp hình học làm giảm recall. Đây là bộ lọc các hộp LiDAR sẵn có, không phục hồi vật LiDAR đã bỏ sót.

Không áp số FOV cho toàn cảnh: hàng `scope = all` có precision easy 0.069421 → 0.104339 và hard 0.073270 → 0.104041, do nhiều FP ngoài FOV vẫn tồn tại.

Độ trễ toàn pipeline từ `results.json["latency"]`, mỗi hàng 30 khung trên máy nêu đầu báo cáo:

| Mức | Thuật toán | Mean ms | p50 ms | p95 ms |
|---|---|---:|---:|---:|
| easy | grid | 103.20 | 81.99 | 210.34 |
| easy | dbscan | 178.47 | 163.40 | 317.07 |
| hard | grid | 88.44 | 88.36 | 118.81 |
| hard | dbscan | 193.02 | 192.03 | 253.99 |

Đây là pipeline mặc định (grid cell 0.3 hoặc DBSCAN eps 0.5), có cả RANSAC, clustering, khớp hộp và lọc; không phải hai cấu hình đã chọn ở Q6. Grid nhanh hơn DBSCAN trong phép đo này. Thời gian phụ thuộc tải máy và trạng thái CPU, nên không suy ra benchmark trên xe thật hoặc so trực tiếp với máy khác.

Chi phí riêng của mô phỏng camera và fusion là mean 16.214 ms, p95 28.182 ms (`results.json["fusion"]`), chưa cộng vào bảng pipeline trên. Không cộng hai p95 để suy ra p95 toàn hệ vì hai phân phối không được đo như một chuỗi end-to-end.

## Bonus (nếu làm)

Chọn **Bonus C**: cài `reliability_flag` trong `lidarlab/reliability.py`. Hàm xét từng tín hiệu có dữ liệu, trả UNRELIABLE nếu bất kỳ tín hiệu nào thấp hơn ngưỡng unreliable; nếu không, trả DEGRADED khi có tín hiệu dưới ngưỡng degraded, còn lại NORMAL. Tín hiệu thiếu hoặc None được bỏ qua; mức xấu nhất quyết định kết quả. Số đo và đánh giá chi tiết trình bày tại Q5b.

## Ghi nhận hỗ trợ

Có sử dụng OpenAI Codex để đọc yêu cầu, triển khai TODO 1–8 và Bonus C, chạy môi trường/test/thí nghiệm, phân tích tệp kết quả và soạn báo cáo. Không sửa test, checker, seed, lưới sweep, cấu hình mặc định hoặc số liệu kết quả bằng tay. Việc ghi nhận này mô tả phạm vi hỗ trợ đã dùng; không thay thế thông báo của Key Coach về phạm vi dùng AI. Học viên cần đối chiếu quy định lớp và tự giải thích được mã, phép đo, cách tách dev/held-out trong bài nộp.
