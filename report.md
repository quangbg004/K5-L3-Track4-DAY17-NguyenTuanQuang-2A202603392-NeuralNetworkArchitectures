# Day 17 · Neural Network Architectures

Nguyễn Tuấn Quang · 2A202603392. Nguồn số liệu: `results.csv` do `train.py` sinh; mỗi lượt 55,000 ảnh train, 5,000 val, 10,000 test, 2 epoch, CPU, PyTorch 2.15.0+cpu. Accuracy trong bảng là %, ± là độ lệch chuẩn mẫu qua seed 0/1/2.

## 1. MLP và CNN

MLP có 50,890 tham số, val trung bình **95.23 ± 0.41%**; CNN gốc có 9,098 tham số, val **98.09 ± 0.12%**. `unfold` duỗi từng vùng ảnh thành cột để cùng kernel nhân với mọi vị trí, nhờ đó CNN học nét cục bộ với ít tham số hơn khoảng 5.6 lần. CNN vẫn train lâu hơn (30.7 s so với 3.4 s): dùng chung trọng số không loại bỏ phép tính tại từng vị trí.

## 2. Xáo pixel ở seed 0

Val MLP: **94.82 → 95.28%** (+0.46 điểm phần trăm); CNN: **98.18 → 94.56%** (−3.62 điểm phần trăm). Một hoán vị cố định dùng chung cho train/val/test giữ thông tin pixel nhưng phá quan hệ lân cận. MLP kết nối đầy đủ có thể học lại vị trí đầu vào; CNN mất lợi thế nhận nét và cạnh cục bộ. Mức tăng nhỏ của MLP ở một seed chưa chứng minh xáo pixel có lợi.

## 3. Ba thay đổi riêng lẻ và lựa chọn bằng val

| Model / config (seed 0) | Val acc | Val shift4 | Params | p95 ms | Train s |
|---|---:|---:|---:|---:|---:|
| cnn / w8-flatten, gốc | 98.18 | 61.40 | 9,098 | 0.816 | 31.3 |
| cnn / w8-flatten-aug2 | 97.96 | **90.64** | 9,098 | 0.798 | 35.0 |
| cnn / w8-flatten-bn | 98.16 | 64.16 | 9,146 | 0.909 | 44.5 |
| lstm / default | 96.98 | 49.82 | 24,714 | 0.683 | 11.2 |

Ngưỡng: `val_acc >= 0.9818 - 0.005 = 0.9768` (97.68%). Chọn **model `cnn`, config `w8-flatten-aug2`**: giảm val ảnh gốc 0.22 điểm phần trăm, có val shift4 cao nhất trong các lượt đạt ngưỡng. BatchNorm đạt ngưỡng nhưng chịu dịch kém hơn; LSTM bị loại. LSTM đọc tuần tự 28 hàng, train nhanh hơn trên CPU này nhưng nhiều tham số và accuracy thấp hơn CNN. Augmentation tăng thời gian train, giữ nguyên số tham số và kiến trúc dự đoán. **Không dùng test để chọn cấu hình.**

## 4. Cấu hình chọn qua ba seed và rủi ro

| Model / seed | Val acc | Val shift4 | Test acc | Test shift2 | Test shift4 |
|---|---:|---:|---:|---:|---:|
| CNN aug2 / 0 | 97.96 | 90.64 | 98.49 | 97.91 | 92.39 |
| CNN aug2 / 1 | 98.06 | 90.44 | 98.48 | 97.65 | 91.47 |
| CNN aug2 / 2 | 97.92 | 88.16 | 98.56 | 97.74 | 89.65 |
| CNN gốc / TB ± SD | 98.09 ± 0.12 | 60.33 ± 1.40 | 98.47 ± 0.11 | 95.29 ± 0.66 | 62.82 ± 1.45 |
| CNN aug2 / TB ± SD | 97.98 ± 0.07 | 89.75 ± 1.38 | 98.51 ± 0.04 | 97.77 ± 0.13 | 91.17 ± 1.39 |

Ở cùng seed 0/1/2, thay đổi val ảnh gốc là −0.22/+0.10/−0.22 điểm phần trăm; val shift4 tăng 29.24/31.70/27.32 điểm phần trăm. Lợi ích chịu dịch xuất hiện ở cả ba seed; chênh lệch test ảnh gốc trung bình +0.04 điểm phần trăm chưa đủ để khẳng định tốt hơn. Train aug2 trung bình 34.7 s so với 30.7 s; trung vị p95 giữa ba seed là 0.798 so với 0.816 ms, chưa đủ kết luận nhanh hơn.

`random_shift` lấy độ dịch riêng cho mỗi ảnh, pad bằng nền đen sau chuẩn hóa `(0 - MEAN)/STD ≈ -0.4242`; chỉ dùng lúc train. Rủi ro: dịch lớn gây mất nét ở biên, ảnh xoay hoặc nền khác MNIST vẫn có thể làm sai dự đoán; augmentation ±2 pixel không bảo đảm chịu mọi biến đổi thực tế.

## Bonus · Diffusion

U-Net có attention tại 7×7, 349,633 tham số; huấn luyện DDPM bằng `python diffuse.py --epochs 3`, 55,000 ảnh, seed 0, CPU với `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`. Loss dự đoán noise qua ba epoch: 0.1323 → 0.0422 → 0.0364; train 1105.9 s. Sinh 64 ảnh mỗi cấu hình bằng cùng checkpoint, sampler DDIM `eta=1`, `T=200` và seed 0; số đo do `diffuse.py` ghi trong `diffusion.csv`.

| Lần gọi U-Net | Thời gian / 64 ảnh (s) | ms / lần gọi, batch 64 | Ảnh mẫu |
|---|---:|---:|---|
| 200 | 26.80 | 134.0 | [samples_200.png](samples_200.png) |
| 20 | 2.72 | 135.8 | [samples_20.png](samples_20.png) |
| 5 | 0.73 | 145.7 | [samples_5.png](samples_5.png) |

Quan sát: 200 và 20 bước tạo nhiều nét chữ số rõ, dù còn hình méo/khó đọc; 5 bước có nhiều nhiễu, nét đôi và cấu trúc rời hơn. 20 bước nhanh khoảng 9.85 lần so với 200 bước, là lựa chọn cân bằng thực dụng trong lượt chạy này; 5 bước nhanh khoảng 36.71 lần nhưng chất lượng nhìn thấy giảm. Thời gian gần tỉ lệ số lần gọi mạng, với chênh lệch do chi phí phụ và dao động CPU. Đây là nhận xét trên 64 mẫu mỗi cấu hình, chưa có thước đo định lượng chất lượng sinh ảnh. Cùng seed tạo cùng nhiễu đầu vào, nhưng quỹ đạo khử nhiễu khác khi đổi số bước.
