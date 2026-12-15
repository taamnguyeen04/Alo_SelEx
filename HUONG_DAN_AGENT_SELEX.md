# Hướng dẫn agent: gắn ProtoTail vào SelEx và chạy trên Kaggle (`selex-prototail-v1`)

*15/12/2026. Repo gốc `SarahRastegar/SelEx`, commit `d8107b5` (09/11/2026, đã có bản sửa issue #11). Code đã viết sẵn và đã test trên CPU; agent **không cần viết code**. Việc của agent: áp patch lên một fork, chạy kiểm tra, đẩy job lên Kaggle, gửi kết quả về.*

## Phần A. Cho người đọc

### A1. SelEx khác SimGCD/BaCon ở đâu, và ProtoTail được gắn vào thế nào

SelEx là phương pháp **không có head phân loại**:
- Học biểu diễn bằng contrastive có làm mượt nhãn và SupCon theo phân cấp.
- Đầu mỗi epoch chạy SS-K-means trên toàn bộ ảnh train để lấy prototype và nhãn cụm.
- Đánh giá bằng K-means: SS-K-means trên D_U, và K-means trên test.

ProtoTail cần một "bằng chứng toàn cục" đánh chỉ số theo lớp để cộng với bằng chứng part. Bản port dùng **chính prototype mức 0 của SelEx** làm bằng chứng đó, nên không thêm head có tham số nào vào SelEx.

| Thành phần ProtoTail | Trên SimGCD | Trên SelEx (bản này) |
|---|---|---|
| Bằng chứng toàn cục `g_global` | logit của projector | cos(CLS, prototype mức 0 của SelEx) |
| Fused CE (aux, trên ảnh có nhãn) | `CE((g_global + 0,5·g_part)/0,1)`, trọng số 0,5 | Giống hệt |
| Slot, prototype part, gate, EMA | như BaCon | Giống hệt (`prototail/part_modules.py`, dùng chung với bản SimGCD) |
| Tail-aware capacity | π̂ từ `dist_est` (K-means trên CLS) | Giống hệt |
| "Head" cho pseudo-label D1/D2 | projector | `PrototypeHead` = cos(CLS, prototype)/0,1 |
| Lịch (EMA từ ep30, novel đến ep60, pseudo từ ep30…) | 200 epoch | **Giữ nguyên tỉ lệ** của 200 epoch. SelEx chạy 50 epoch (CUB/Cars) nên EMA từ ep8, novel đến ep15, pseudo từ ep8 mỗi 2 epoch, cửa Novel từ ep12, π̂ mỗi 2 epoch |

Hai chi tiết riêng của SelEx:
- **Cụm Known có chỉ số đúng bằng nhãn.** SS-K-means khởi tạo cụm Known bằng trung bình ảnh có nhãn, nên cụm c chính là lớp c. Log kiểm tra điều này mỗi epoch.
- **Cụm Novel được căn chỉ số qua các epoch.** Cụm Novel được k-means++ khởi tạo lại mỗi epoch, nên chỉ số bị xáo. Bản port dùng Hungarian trên cosine để căn chỉ số cụm Novel với epoch trước. Nhờ vậy prototype part và nhãn giả của lớp Novel có chỉ số ổn định. Loss của SelEx không đổi khi hoán vị chỉ số cụm.

Code mới nằm trong `prototail/`:
- `selex_plugin.py`: mọi hook.
- `selex_bridge.py`: tách token, căn chỉ số Novel, `PrototypeHead`, lịch.
- `part_modules.py`, `dist_est.py`, `pseudo.py`: dùng chung với bản SimGCD (`simgcd-fix-v1`).

### A2. Lỗi của chính SelEx đã sửa (ảnh hưởng cả hàng baseline)

| # | Lỗi | Chỗ | Sửa |
|---|---|---|---|
| S1 | Checkpoint "best" chọn theo **Old accuracy trên test**. Quy trình report mặc định chạy trên cả best lẫn last | `contrastive_training.py` (khối `old_acc_test > best_test_acc_lab`) | Đổi thành dòng `[ORACLE-BEST … DO NOT REPORT]`, không lưu file (trừ khi bật `--save_oracle_best True`). Số báo cáo là **epoch cuối** (README của SelEx cũng báo last) |
| S2 | `np.argsort(uq_index)[uq_idxs]` chỉ đúng khi id ảnh là đúng 0..N-1. Với split long-tail (tập con có khoảng trống), nhãn cụm trong loss bị lấy **sai hàng hoặc vượt chỉ số** mà không báo | 2 chỗ trong vòng train | `uq_positions()` tra đúng vị trí. Với id dày đặc kết quả giống hệt (có test) |
| S3 | Loader CUB bắt buộc có `attributes/image_attribute_labels.txt` (không dùng để train). Thiếu file thì kiểm tra toàn vẹn fail và nó thử tải lại từ link chết | `data/cub.py` | File attributes thành tùy chọn |
| S4 | Không có split long-tail | `data/cub.py`, `data/stanford_cars.py`, `data/get_datasets.py` | Nạp split BaCon từ `data_uq_idxs_bacon/` (CUB imb 1/10/20/50, Cars imb10; cùng file với Alo_SimGCD). Known/Novel đi theo split. `--imb_ratio` với dataset khác thì báo lỗi |
| S5 | SS-K-means mặc định ép **các cụm có kích thước bằng nhau** (`unbalanced=False` cho CUB/Cars) — sai với dữ liệu đuôi dài | `config.py` | Khi có `--imb_ratio` mà không truyền `--unbalanced` thì tự đặt `unbalanced=True`, giống SelEx làm với Herbarium-19 (vốn đuôi dài). Xem C2 |
| S6 | Báo cáo cuối chạy hai script con chỉ biết split SSB | `--report` | Đánh giá cuối chạy ngay trong tiến trình, đúng giao thức SelEx: SS-K-means `test_kmeans_semi_sup` trên D_U, và K-means trên test. Trung bình 5 seed, ghi `final_metrics.json`. `--report` mặc định tắt và bị chặn khi có imb |
| S7 | `eval_funcs` mặc định `['v1','v2']`, nên hàm trả về số **v1**, trong khi SelEx báo v2 | đánh giá | Đánh giá cuối dùng v2 |
| S8 | Hard-code `cuda` | trainer, SS-K-means, `k_means.py` | Thiết bị đi theo dữ liệu (chạy được test CPU). Trên GPU không đổi |

**Đã kiểm SelEx gốc không bị đổi:** chạy `train()` gốc (`d8107b5`) và bản sửa với cùng seed, dữ liệu có id dày đặc, plug-in tắt. Loss 3 epoch giống hệt (2,827 / 2,710 / 2,594) và tổng trọng số cuối giống hệt.

### A3. Gói gồm

| File | Nội dung |
|---|---|
| `selex-prototail-v1.patch` | 1 commit trên `d8107b5`, có file nhị phân (`.pt` của split), áp bằng `git am` |
| `HUONG_DAN_AGENT_SELEX.md` | File này (cũng nằm trong patch, ở gốc repo) |

Sau khi áp, repo có thêm:
- `prototail/` (5 module);
- `data_uq_idxs_bacon/` (5 split);
- `kaggle_push.py`, `kaggle_run_selex.py`;
- `tools/collect_results.py`;
- `tests/` (`_tiny.py`, `test_selex_prototail.py` 10 test, `test_kaggle_launcher.py` 9 test, `smoke_train_cpu.py` 9 cấu hình).

### A4. Đã kiểm và chưa kiểm

**Đã kiểm trên CPU:**
- Smoke test chạy thật `main()` của SelEx (loss SelEx, phân cấp SS-K-means mỗi epoch, K-means test, báo cáo cuối) trên **chính các lớp ViT của SelEx** bản tí hon (DINO v1 và DINOv2-reg4), với dữ liệu giả đuôi dài có id thưa. 9 cấu hình đều qua:
  - Base;
  - Base unbalanced + DINOv2;
  - Prototype;
  - Prototype_Tailaware;
  - Full_wo_Tail;
  - Full;
  - Full detach + mode 2;
  - Pseudo;
  - XCE.
- Trong smoke:
  - ảnh có nhãn nằm đúng cụm lớp của mình 100% mỗi epoch;
  - độ khớp khi căn chỉ số Novel giữa các epoch ≈ 0,95.
- Unit test:
  - CLS lấy qua token bằng đúng `model(images)` ở cả hai backbone; patch token không gồm register;
  - `uq_positions` khớp code cũ với id dày đặc và đúng với id thưa;
  - căn chỉ số Novel khôi phục được hoán vị;
  - lịch giữ đúng tỉ lệ;
  - cờ detach cắt đúng kênh gradient;
  - CUB không cần attributes;
  - SS-K-means gán cụm Known đúng nhãn.

**Chưa kiểm:**
- Chạy GPU với dữ liệu thật.
- Split đuôi dài trên ảnh CUB/Cars thật trong SelEx. Logic giống bản Alo_SimGCD, cùng giả định về thứ tự ảnh.
- Thời gian mỗi epoch trên Kaggle.

## Phần B. Việc agent làm

Nguyên tắc:
- **Không sửa code.** Chỉ dùng cờ có sẵn.
- Bước nào lệch "kỳ vọng" thì **dừng và báo về**, kèm log.
- Không báo số nào từ dòng `ORACLE-BEST`.
- Lệnh viết cho PowerShell, mỗi lệnh một dòng, chạy từ thư mục gốc repo.

### B1. Tạo fork và áp patch (5 phút)

```powershell
git clone https://github.com/SarahRastegar/SelEx Alo_SelEx
cd Alo_SelEx
git checkout -b selex-prototail-v1 d8107b5
git am ..\selex-prototail-v1.patch
git log --oneline -2
```

Kỳ vọng: dòng trên cùng là `selex-prototail-v1: ...`, dòng dưới là `d8107b5 Merge pull request #12 ...`.

Nếu lỗi:
1. Chạy `git am --abort`.
2. Thử `git -c core.autocrlf=false am ..\selex-prototail-v1.patch`.
3. Vẫn lỗi thì gửi về nguyên văn lỗi.

Muốn giữ trên GitHub của nhóm thì tạo repo trống (ví dụ `taamnguyeen04/Alo_SelEx`), rồi chạy `git remote add team <url>` và `git push team selex-prototail-v1`.

### B2. Kiểm tra trên máy (3–6 phút, CPU)

```powershell
pip install -r requirements.txt
pip install pytest
python -m pytest -q tests/test_selex_prototail.py tests/test_kaggle_launcher.py
python tests/smoke_train_cpu.py
```

- `requirements.txt` cài `kmeans_pytorch` từ GitHub. Nếu chỉ muốn chạy test thì `torch`, `torchvision`, `scikit-learn`, `pandas`, `tensorboard`, `numba` và `kmeans_pytorch` là đủ.
- Kỳ vọng:
  - `19 passed`;
  - smoke in 9 dòng `[SMOKE] … ok` và kết thúc bằng `ALL SMOKE CONFIGS PASSED`. Thanh tiến độ tqdm in ra stderr, bỏ qua.
- Không đạt thì chạy lại với `$env:SMOKE_KEEP=1` và gửi thư mục log về.

### B3. Chuẩn bị Kaggle

1. `kaggle --version` chạy được, `~\.kaggle\kaggle.json` đúng tài khoản. Nhiều tài khoản thì dùng `$env:KAGGLE_CONFIG_DIR`.
2. Dữ liệu mặc định là dataset `nguyntrnminhtm/gcd-data`, giống BaCon. Runner tự tìm CUB và Cars; không tìm được thì in cây thư mục và thoát với mã 2.
3. Backbone mặc định `dinov2_reg4` (DINOv2 ViT-B/14 có 4 register, backbone DINOv2 của SelEx).
   - Runner tìm `dinov2_vitb14_reg4_pretrain.pth` trong `/kaggle/input`.
   - Không thấy thì tự tải từ `dl.fbaipublicfiles.com`, cần bật Internet; kernel mặc định đã bật.
   - Tài khoản không có Internet thì tải file đó lên một Kaggle dataset và thêm `--extra-datasets <user>/<dataset>`.
4. `kmeans_pytorch` (commit SelEx dùng) được runner tự `pip install` nếu thiếu; cũng cần Internet.

### B4. Run thử (canary), khoảng 15–30 phút

```powershell
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Full --seed 1 --epochs 3 --exp-name-suffix canary --dry-run
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Full --seed 1 --epochs 3 --exp-name-suffix canary
```

- Lệnh `--dry-run` phải in lệnh `contrastive_training.py` có `--imb_ratio 10 --epochs 3 --use_parts True --enable_pseudo_labeling True --pseudo_mode 1 --enable_novel_pseudo True`.
- Khi xong, tải output: `kaggle kernels output <user>/selex-cub-full-imb10-s1-canary -p .\kaggle_out\canary`.
- Mở log của kernel (file `.log` do Kaggle lưu) và kiểm:

| Dòng | Kỳ vọng |
|---|---|
| `[weights] SELEX_DINOV2_PATH=` | có |
| `[selex-prototail-v1] commit=` | `device=cuda:0 imb_ratio=10 unbalanced=True use_parts=True pseudo=True` |
| `[selex-prototail-v1] backbone:` | `DINOv2 ViT-B/14 reg4` |
| `[DATA] cub imb_ratio=10` | `labelled=867 unlabelled=1456 test=5794 | known=100 novel=100` |
| `[ProtoTail-SelEx] schedule` | Với `--epochs 3`: các giá trị nhỏ (1–2), đúng như mong đợi |
| `[TAIL-AWARE] after ep-1` | có; `M_target range=[1.00,3.00]` |
| `[ProtoTail-SelEx] ep0: … labelled imgs in their own class cluster:` | **100.0%** mọi epoch. Khác 100 thì **dừng**: giả định "cụm Known = nhãn" đã vỡ |
| `Epoch: 0 Avg Loss … | aux … | gate … | cap …` | có. **Ghi lại thời gian mỗi epoch** (lấy từ thời điểm in dòng trong log) |
| `[FINAL — REPORT] du: ss_km_cls …` và `test: km_cls …` | có; `final_metrics.json` tồn tại |

Với Cars, chạy thêm canary `--dataset-name cars --imb-ratio 10 --config Base --epochs 2`. Kỳ vọng `[DATA] scars imb_ratio=10 | labelled=1715 unlabelled=2916 test=8041 | known=98 novel=98`.

### B5. Ma trận run

Mọi run dùng số epoch của SelEx (50 với CUB/Cars), `--imb-ratio 10`, seed theo SelEx là 1, 2, 3.

**Đợt 1 (bắt buộc).** Chạy seed 1 của 4 hàng trước, đọc B6, rồi mới chạy seed 2, 3.

```powershell
python kaggle_push.py --dataset-name cub  --imb-ratio 10 --config Base --seed 1
python kaggle_push.py --dataset-name cub  --imb-ratio 10 --config Full --seed 1
python kaggle_push.py --dataset-name cars --imb-ratio 10 --config Base --seed 1
python kaggle_push.py --dataset-name cars --imb-ratio 10 --config Full --seed 1
```

**Đợt 2: ablation trên CUB-LT, seed 1.**

```powershell
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config XCE --seed 1
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Prototype --seed 1
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Prototype_Tailaware --seed 1
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Full_wo_Tail --seed 1
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Full --aux-detach-global --seed 1
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Pseudo --seed 1
```

| Cặp so sánh | Câu hỏi |
|---|---|
| Base → XCE | Riêng CE có nhãn trên bằng chứng toàn cục (cùng liều với fused CE) làm gì với SelEx |
| XCE → Prototype | Phần đóng góp thật của part |
| Prototype → Prototype_Tailaware | Tail-aware |
| Full → Full `--aux-detach-global` | Cắt kênh CE vào backbone |
| Full_wo_Tail, Pseudo | Phần của pseudo-label |

**Tuỳ chọn:** đối chiếu với README của SelEx (SSB cân bằng). Chạy `--dataset-name cub --config Base --seed 1` không có `--imb-ratio`; DINOv2 kỳ vọng D_U All quanh 83,5 ± 0,6. Đây là cách kiểm port không làm hỏng SelEx trên GPU thật.

### B6. Đọc log (chỉ kiểm, không sửa)

| Dòng | Ghi lại / báo về nếu |
|---|---|
| `labelled imgs in their own class cluster` | Luôn 100,0%; khác thì dừng |
| `novel-id alignment cos=` | Tăng dần, kỳ vọng > 0,8 sau vài epoch. Nếu thấp (< 0,5) suốt quá trình, chỉ số Novel không ổn định: báo về |
| `[AdaPart] … corr(gate_sum, M_target)` | Ghi ở epoch đầu, giữa, cuối. Gate gần như đứng yên thì báo |
| `[MODE 1] … N classes tied` | Ghi N; nếu `[D1 known door] n=` gần 0 nhiều vòng thì cửa Known gần như không làm gì (hành vi gốc) |
| `[D1 known door] Correct`, `Purity of selected novel dims` | Ghi % theo từng vòng |
| `[NOVEL-PSEUDO] Failed` | Không được có |
| `[FINAL — REPORT]` | Đây là số được phép báo cáo |
| `[ORACLE-BEST]` | Bỏ qua |

### B7. Gom kết quả và gửi về

```powershell
python tools/collect_results.py .\kaggle_out --csv results_selex.csv
python tools/collect_results.py .\kaggle_out --concat --csv results_selex_concat.csv
```

Gửi về:
1. Hai file CSV.
2. Với mỗi run: log kernel, `final_metrics.json`, `effective_config.json`. **Không** gửi checkpoint.
3. Các ghi chú ở B4 (thời gian mỗi epoch) và B6.

## Phần C. Quyết định còn mở (chốt trước khi nhìn số)

1. **Thước đo chính.**
   - Theo đúng SelEx: `du.ss_km_cls` (SS-K-means trên CLS, "Train ACC Unlabelled_v2") và `test.km_cls`.
   - `*_concat` (CLS ghép part) chỉ là chẩn đoán; v7 đã thấy concat thường làm giảm All.
2. **`unbalanced=True` cho split đuôi dài.** Mặc định bật, vì ràng buộc cụm bằng nhau của SelEx sai với dữ liệu đuôi dài, và SelEx tự tắt nó cho Herbarium-19. Muốn giữ đúng cấu hình CUB gốc thì thêm `--extra-args "--unbalanced False"` cho **mọi** hàng.
3. **Backbone.** Mặc định DINOv2-reg4 (của SelEx), khác DINOv2 không register mà bản SimGCD/BaCon dùng. Bảng chéo nhiều host phải ghi rõ điều này.
4. **Bằng chứng toàn cục bằng prototype SS-K-means.** Đây là lựa chọn thiết kế để không thêm head có tham số vào SelEx. Phương án khác là thêm một cosine classifier học được; chưa làm.
5. **Lịch theo tỉ lệ** (EMA từ ep8, novel đến ep15… với 50 epoch). Muốn ép theo số epoch cụ thể thì dùng `--extra-args "--proto_ema_start N --novel_ema_end M"`.
6. **Liều aux CE 0,5** so với thang loss của SelEx (loss SelEx ≈ 2,8; fused CE lúc đầu ≈ 5) là khá mạnh. Run XCE sẽ cho biết riêng liều này làm gì.
