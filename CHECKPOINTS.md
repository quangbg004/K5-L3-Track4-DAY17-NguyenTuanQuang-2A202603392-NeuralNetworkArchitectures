# Checkpoint Day 17 · K5 L3 · Track 4

Chạy các lệnh từ thư mục gốc của repo trong môi trường của lab. Xem [README](README.md) để biết lệnh setup và ví dụ chi tiết. Dùng cùng số ảnh train cho mọi lượt phân loại.

## Bước 0 · Cài đặt (10 phút)

- Tạo môi trường `.venv`, cài dependency theo lệnh dành cho terminal của bạn trong README.
- Chạy `python tests/test_todos.py`. Starter có một test qua và sáu test báo `NotImplementedError` tại các TODO. Kết quả này xác nhận bộ test chạy được với Python bạn vừa chọn. Lần chạy `train.py` đầu tiên sẽ tải MNIST vào `data/`.

## Bước 1 · Mạng nơ-ron thô (25 phút)

- [x] Hoàn thành `forward`, `cross_entropy` và `sgd_step` trong `tinyarch/raw.py`.
- [x] Chạy `python tests/test_todos.py`. Ba test `test_1*` đều PASS; test không dùng hàm thư viện thay thế cũng PASS. Tại thời điểm hoàn thành Bước 1, ba test thuộc Bước 2–3 còn FAIL tại TODO chưa thực hiện.
- [x] Chạy `python train.py --model raw_mlp --seed 0`, rồi lặp lại với seed 1 và 2. `results.csv` có đúng ba dòng `raw_mlp` cấu hình `default` với `permute=0`, mỗi lượt dùng 55.000 ảnh train và 2 epoch.

Kết quả thực chạy trên CPU (50.890 tham số; dùng `.venv/Scripts/python.exe` thay cho `python` trên Windows):

| Seed | Val accuracy | Test accuracy | Val dịch phải 4 px | Thời gian train (s) |
|---|---:|---:|---:|---:|
| 0 | 94,82% | 95,52% | 28,80% | 4,4 |
| 1 | 95,64% | 96,19% | 28,24% | 2,7 |
| 2 | 95,24% | 95,79% | 26,84% | 3,0 |

Luồng tính toán: `forward` duỗi mỗi ảnh thành 784 số, tính lớp ẩn `ReLU(x @ W1 + b1)`, rồi trả về 10 logits `hidden @ W2 + b2`. Logits là điểm số chưa chuẩn hóa. `cross_entropy` lấy trung bình `logsumexp(logits) - logit_nhãn_đúng`, tương đương âm log xác suất nhãn đúng và ổn định khi logits lớn. `loss.backward()` dùng autograd tính gradient vào `.grad` của bốn tensor tham số. `sgd_step` cập nhật tại chỗ `w -= lr * w.grad` trong `torch.no_grad()`, rồi đặt `.grad = None` để batch sau không cộng dồn gradient từ batch trước.

## Bước 2 · CNN và xáo pixel (30 phút)

- [x] Hoàn thành `conv2d` trong `tinyarch/conv.py`. Tại thời điểm hoàn thành Bước 2, chạy `python tests/test_todos.py`: cả hai test `test_2*` PASS, tổng cộng 6/7 test PASS; chỉ `test_3_random_shift` còn FAIL tại TODO của Bước 3. Kiểm tra thêm gradient của đầu vào, kernel và bias: khớp PyTorch với kernel 3/padding 1 và kernel 5/padding 0.
- [x] Chạy CNN gốc bằng `python train.py --model cnn --seed 0`, rồi lặp lại với seed 1 và 2. CSV có đủ ba dòng `cnn` cấu hình `w8-flatten` với `permute=0`, mỗi lượt dùng 55.000 ảnh train và 2 epoch.
- [x] Tạo thêm hai dòng xáo pixel với `python train.py --model raw_mlp --seed 0 --permute` và `python train.py --model cnn --seed 0 --permute`. Chạy `python summary.py`: có bảng riêng cho các lượt xáo pixel. CSV có tổng cộng 8 dòng thí nghiệm Bước 1–2, không trùng tổ hợp `(model, config, seed, permute)`.

Cách convolution hoạt động: `F.unfold` lấy mỗi vùng ảnh kích thước `k × k` (trên tất cả kênh đầu vào), duỗi thành một cột của tensor `(B, C_in*k*k, L)`. Kernel được duỗi thành ma trận `(C_out, C_in*k*k)` rồi nhân với mọi cột; `b[:, None]` cộng bias theo từng kênh đầu ra. Kết quả được reshape về `(B, C_out, H_out, W_out)`, với `H_out = H + 2*padding - k + 1` và tương tự cho chiều rộng. Cùng trọng số kernel được dùng ở mọi vị trí nên số tham số không tăng theo số vị trí trượt; CNN gốc có 9.098 tham số, ít hơn MLP (50.890) khoảng 5,6 lần.

Kết quả CNN gốc trên CPU:

| Seed | Val accuracy | Test accuracy | Val dịch phải 4 px | Thời gian train (s) |
|---|---:|---:|---:|---:|
| 0 | 98,18% | 98,48% | 61,40% | 31,3 |
| 1 | 97,96% | 98,36% | 58,74% | 30,9 |
| 2 | 98,14% | 98,57% | 60,84% | 29,9 |

Qua ba seed, CNN có val accuracy trung bình ± độ lệch chuẩn mẫu là **98,09% ± 0,12 điểm phần trăm**, so với **95,23% ± 0,41 điểm phần trăm** của MLP. Test accuracy trung bình tương ứng là 98,47% và 95,83%. CNN dùng ít tham số hơn nhưng train lâu hơn trên CPU này (trung bình 30,7 s so với 3,4 s); trung vị p95 giữa ba seed là 0,816 ms so với 0,109 ms của MLP. Ít tham số không đồng nghĩa ít phép tính vì kernel được áp dụng tại nhiều vị trí.

So sánh xáo pixel với ảnh thường ở cùng seed 0 (đơn vị chênh lệch là điểm phần trăm):

| Model | Val ảnh thường | Val xáo pixel | Chênh lệch val | Test ảnh thường | Test xáo pixel |
|---|---:|---:|---:|---:|---:|
| raw_mlp / default | 94,82% | 95,28% | +0,46 | 95,52% | 95,86% |
| cnn / w8-flatten | 98,18% | 94,56% | −3,62 | 98,48% | 94,92% |

Cùng một hoán vị cố định được áp dụng cho train, val và test nên không mất thông tin pixel và không có sự thay đổi cách biểu diễn giữa các tập. MLP kết nối đầy đủ có thể học lại các vị trí đầu vào sau hoán vị; mức tăng nhỏ ở một seed chưa chứng minh xáo pixel giúp MLP tốt hơn. CNN dựa vào các mẫu cục bộ như nét và cạnh; xáo pixel phá quan hệ lân cận ban đầu nên làm giảm lợi thế này. CNN vẫn học được với ảnh xáo, nhưng val giảm 3,62 điểm phần trăm, lớn hơn thay đổi của MLP.

Ở seed 0, dịch ảnh thường sang phải 4 pixel làm val của CNN giảm từ 98,18% xuống 61,40% (giảm 36,78 điểm phần trăm). Dùng chung kernel giúp nhận ra đặc trưng ở nhiều vị trí, nhưng pooling, biên ảnh và head flatten vẫn khiến CNN chưa bất biến với phép dịch. Đây là mốc để cải tiến ở Bước 3. Các cột đo dịch được để trống cho lượt `--permute` theo script của lab.

## Bước 3 · Cải tiến và chọn cấu hình (45 phút)

- [x] Hoàn thành `random_shift` trong `tinyarch/data.py`. Chạy `python tests/test_todos.py`: cả 7/7 test PASS.
- [x] Chạy ba thay đổi riêng lẻ ở seed 0: CNN `--augment 2`, CNN `--bn` và kiến trúc `lstm` mặc định. Mỗi lượt có một dòng trong `results.csv`, dùng cùng 55.000 ảnh train và 2 epoch.
- [x] So với CNN gốc seed 0 có `val_acc=0.9818`: ngưỡng là `0.9818 - 0.005 = 0.9768`. Chọn CNN `w8-flatten-aug2` có `val_acc=0.9796` (giảm 0,22 điểm phần trăm) và `val_shift4=0.9064`, cao nhất trong các cấu hình thử đạt ngưỡng. CNN BatchNorm đạt ngưỡng nhưng `val_shift4=0.6416`; LSTM có `val_acc=0.9698` nên bị loại. Chỉ dùng hai cột validation để chọn, test dành cho báo cáo cuối.
- [x] Chạy cấu hình chọn thêm seed 1 và 2 bằng `python train.py --model cnn --augment 2 --seed 1` và tương tự `--seed 2`. Chạy `python summary.py`, ghi model `cnn`, config `w8-flatten-aug2`, số đo qua ba seed, lý do chọn và rủi ro vào `report.md`. CSV hiện có 13 dòng thí nghiệm Bước 1–3.

`random_shift` pad mỗi phía `max_px` pixel rồi cắt lại ảnh tại một vị trí ngẫu nhiên cho từng ảnh. Hai tọa độ cắt được lấy độc lập trong `[0, 2*max_px]`, tương đương hai độ dịch trong `[-max_px, max_px]`. Mỗi ảnh có độ dịch riêng để batch chứa nhiều vị trí khác nhau, giúp model học với chữ số lệch khung. Phần trống dùng `(0 - MEAN) / STD ≈ -0,4242`, là giá trị pixel đen sau chuẩn hóa; dùng 0 sẽ tạo vùng có độ sáng khác nền. Augmentation chỉ áp dụng lúc train; ảnh val/test gốc giữ nguyên, phép dịch phải 4 pixel dùng riêng khi đánh giá. Với `max_px <= 0`, hàm trả lại ảnh đầu vào.

Các thay đổi ở seed 0 (accuracy dùng %, p95 là độ trễ dự đoán một ảnh trên CPU):

| Model / config | Val acc | Val shift4 | Tham số | p95 (ms) | Train (s) | Đạt ngưỡng |
|---|---:|---:|---:|---:|---:|---|
| cnn / w8-flatten (gốc) | 98,18 | 61,40 | 9.098 | 0,816 | 31,3 | Mốc so sánh |
| cnn / w8-flatten-aug2 | 97,96 | 90,64 | 9.098 | 0,798 | 35,0 | Có, chọn |
| cnn / w8-flatten-bn | 98,16 | 64,16 | 9.146 | 0,909 | 44,5 | Có |
| lstm / default | 96,98 | 49,82 | 24.714 | 0,683 | 11,2 | Không |

LSTM đọc ảnh theo 28 hàng, có nhiều tham số hơn CNN nhưng train nhanh hơn trong phép đo CPU này; đổi lại độ chính xác ảnh gốc và ảnh dịch đều thấp hơn. BatchNorm tăng nhẹ số tham số và thời gian train nhưng cải thiện chịu dịch ít hơn augmentation. CNN augmentation giữ nguyên kiến trúc và số tham số; thời gian train tăng do tạo ảnh dịch, trong khi dự đoán không cần augmentation.

Kết quả cấu hình chọn `cnn / w8-flatten-aug2` và thay đổi so với CNN gốc ở cùng seed (accuracy dùng %, thay đổi dùng điểm phần trăm):

| Seed | Val acc | Val shift4 | Test acc | Test shift4 | Δ val acc | Δ val shift4 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 97,96 | 90,64 | 98,49 | 92,39 | −0,22 | +29,24 |
| 1 | 98,06 | 90,44 | 98,48 | 91,47 | +0,10 | +31,70 |
| 2 | 97,92 | 88,16 | 98,56 | 89,65 | −0,22 | +27,32 |

Trung bình ± độ lệch chuẩn mẫu qua ba seed:

| Cấu hình CNN | Val acc (%) | Val shift4 (%) | Test acc (%) | Test shift2 (%) | Test shift4 (%) |
|---|---:|---:|---:|---:|---:|
| w8-flatten (gốc) | 98,09 ± 0,12 | 60,33 ± 1,40 | 98,47 ± 0,11 | 95,29 ± 0,66 | 62,82 ± 1,45 |
| w8-flatten-aug2 (chọn) | 97,98 ± 0,07 | 89,75 ± 1,38 | 98,51 ± 0,04 | 97,77 ± 0,13 | 91,17 ± 1,39 |

Val shift4 tăng ở cả ba seed, trong khi val ảnh gốc chỉ thay đổi nhỏ. Test shift4 tăng trung bình 28,35 điểm phần trăm; test ảnh gốc tăng 0,04 điểm phần trăm, chưa đủ kết luận tốt hơn. Thời gian train trung bình tăng từ 30,7 lên 34,7 s; trung vị p95 giữa ba seed lần lượt là 0,816 và 0,798 ms, chưa đủ kết luận khác biệt tốc độ. Mỗi seed thay đổi cả khởi tạo lẫn chia train/val theo loader của lab; ba seed chỉ là đánh giá độ biến thiên hạn chế. Rủi ro còn lại là chữ số dịch nhiều bị cắt nét, xoay hoặc nền khác MNIST.

## Bước 4 · Diffusion (tùy chọn)

- [x] Hoàn thành TODO-A `attention()` trong `tinyarch/attention.py`, cùng `q_sample` và `diffusion_loss` trong `tinyarch/diffusion.py`.
- [x] Chạy `python tests/test_extra.py`: cả ba test attention và hai test diffusion PASS. Hai test Mamba FAIL tại TODO-M chưa làm; Mamba không nằm trong phạm vi bonus diffusion.
- [x] Chạy `python diffuse.py --epochs 3` với đủ 55.000 ảnh, seed 0, CPU; đặt `OMP_NUM_THREADS=4` và `MKL_NUM_THREADS=4`. Đã có `diffusion.csv`, `samples_200.png`, `samples_20.png`, `samples_5.png` cùng checkpoint và sampler DDIM `eta=1`, `T=200`. Đã mở kiểm tra trực quan cả ba ảnh và bổ sung phần bonus vào `report.md`.

`attention(q, k, v)` tính `softmax(q @ k.transpose(-2, -1) / sqrt(d_head)) @ v`: mỗi token trộn các vector value theo độ liên quan query/key. `q_sample` lấy hệ số `alpha_bar[t]` riêng theo mỗi ảnh và broadcast theo kênh/chiều không gian để tính `sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise`. `diffusion_loss` lấy ngẫu nhiên timestep cho từng ảnh và noise Gaussian, tạo ảnh nhiễu rồi tối thiểu hóa MSE giữa noise U-Net dự đoán với noise đã thêm. Mô hình học dự đoán nhiễu; sampler dùng dự đoán đó để khử nhiễu dần khi sinh ảnh.

U-Net có 349.633 tham số; loss trung bình qua ba epoch là 0,1323 → 0,0422 → 0,0364. Thời gian train là 1.105,9 s (khoảng 18,4 phút). Checkpoint `tiny_unet.pt` được lưu trên máy và đã được `.gitignore` loại khỏi bài nộp.

| Lần gọi mạng | Thời gian cho 64 ảnh (s) | ms/lần gọi cho batch 64 | Quan sát ảnh |
|---|---:|---:|---|
| 200 | 26,80 | 134,0 | Nhiều nét rõ, còn mẫu méo/khó đọc |
| 20 | 2,72 | 135,8 | Nhiều chữ số dễ nhận; nhanh hơn khoảng 9,85 lần |
| 5 | 0,73 | 145,7 | Nhiều nhiễu/nét đôi hơn; nhanh hơn khoảng 36,71 lần |

Các tỷ lệ tốc độ so với 200 bước. `ms_per_call` trong CSV đo một lần gọi U-Net cho cả batch 64 ảnh. Giảm số bước làm thời gian gần giảm theo tỷ lệ, nhưng mỗi lần khử nhiễu phải nhảy xa hơn nên có thể làm chất lượng giảm. Nhận xét chất lượng dựa trên quan sát 64 ảnh mỗi cấu hình; chưa đo chỉ số chất lượng định lượng. Cùng seed cho cùng nhiễu ban đầu, nhưng không bảo đảm các ô sinh cùng chữ số khi thay đổi quỹ đạo lấy mẫu.

## Trước khi nộp

- [x] Viết đủ bốn phần của `report.md` theo [README](README.md), dùng số đo trong `results.csv` và ghi rõ lựa chọn bằng validation.
- [x] Chạy lại `python verify.py --rerun 2` sau khi hoàn thành bonus: 13/13 mục PASS. Hai dòng được chọn chạy lại là CNN `w8-flatten` seed 1 và MLP `default` seed 0 với `--permute`; các accuracy khớp CSV trong ngưỡng 0,003. Đã có mã TODO Bước 1–4, 13 dòng `results.csv`, báo cáo đủ bốn phần và bonus, ba dòng `diffusion.csv` cùng ba ảnh mẫu 200/20/5 bước. Hai test Mamba vẫn chưa làm, ngoài phạm vi diffusion.

Nhánh nộp bài cá nhân: `codex/submission-2a202603392` trên repo `quangbg004/K5-L3-Track4-DAY17-NguyenTuanQuang-2A202603392-NeuralNetworkArchitectures`.
