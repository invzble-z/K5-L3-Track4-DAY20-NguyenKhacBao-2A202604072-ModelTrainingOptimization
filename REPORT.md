# Nguyễn Khắc Bào · 2A202604072 · Lab N20

Làm cá nhân. Train trên Kaggle (GPU Tesla T4 x2, mỗi run dùng một T4), điều khiển bằng Kaggle CLI. Mã chạy trên Kaggle ở `kaggle/`.

## 1. Bài toán và dữ liệu

- **Bài toán:** phát hiện vật thể (detection) đồ bảo hộ trên công trường. Dataset `construction-ppe` của Ultralytics,
  1,000 ảnh, 12 lớp (`helmet`, `gloves`, `vest`, `boots`, `goggles`, `Person`, `no_helmet`, `no_goggle`,
  `no_gloves`, `no_boots`, `forklift`, `no_vest`), license **CC BY 4.0**, tải tự động bằng `tools/prepare_data.py`.
- **Chia dữ liệu:** gộp toàn bộ ảnh rồi chia lại ngẫu nhiên theo ảnh, seed 0, tỷ lệ 60/20/20 → **train 600, val 200
  (2,994 box), test 200 (2,997 box)**. Không có ảnh nào nằm ở hai split (script kiểm tên ảnh). Dataset không có
  metadata video/buổi chụp nên không chia theo nhóm được; tên ảnh có hai nguồn (`ultralytics-ppe-…` và `source-<hash>`),
  có thể còn ảnh gần giống nhau giữa các split (ghi ở mục 8).
- **Metric chính:** mAP50-95 trên val. **Metric phụ:** recall (trung bình các lớp, tại ngưỡng của thư viện) để chắc rằng
  cải thiện mAP không đổi lấy việc bỏ sót nhiều hơn.
- **Người dùng:** bộ phận an toàn công trường / kho bãi dùng camera để nhắc người thiếu đồ bảo hộ. Với họ **bỏ sót**
  (không thấy `no_helmet`, `no_vest`…) đắt hơn báo nhầm, vì báo nhầm chỉ tốn một lần kiểm tra. Do đó ngưỡng được chọn
  theo luật "giữ recall ≥ mục tiêu", không theo F1.

## 2. Baseline

- `yolo26n.pt` (pretrained COCO), 30 epoch, `imgsz=640`, `batch=16`, `optimizer=AdamW lr0=0.002` (đặt tay, không dùng
  `auto`), lịch LR linear mặc định, warmup 3 epoch, `cache=ram workers=2`, các augmentation mặc định của Ultralytics 8.4.226.
- **LR thật sự:** log ghi `optimizer: AdamW(lr=0.002, momentum=0.937)`. Đường LR (`lr/pg0`) đạt đỉnh **0.00185** ở
  epoch 3 (lịch linear đã bắt đầu giảm trong lúc warmup), rồi giảm tuyến tính về 0.000086 ở epoch 30.
- Thiết bị: Tesla T4 (Kaggle), **5.8 phút/run** (gồm val mỗi epoch).

| Run | val mAP50-95 | mAP50 | Precision | Recall |
|---|---:|---:|---:|---:|
| base_s0 | 0.520 | 0.738 | 0.827 | 0.696 |
| base_s1 | 0.519 | 0.735 | 0.840 | 0.676 |
| base_s2 | 0.522 | 0.737 | 0.840 | 0.693 |

```bash
python tools/prepare_data.py --source construction-ppe
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 workers=2 cache=ram seed=0 device=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
```

## 3. Chẩn đoán

![Đường cong train/val của base_s0 và base_s1](runs/base_s0/n20_curves.png)

- **Đường cong:** train box loss giảm đều từ 1.70 xuống 1.17, val box loss giảm từ 1.84 xuống **1.12 và thấp nhất ở
  epoch cuối**; val mAP50-95 vẫn tăng ở 5 epoch cuối (0.512 → 0.519). Không có dấu hiệu overfit (val loss không tăng),
  không có dấu hiệu LR quá cao (loss không dao động lớn, hai seed gần trùng nhau), pipeline không hỏng (mAP 0.52 ngay
  từ model n). Kết luận: model **chưa hội tụ / còn underfit** trong ngân sách 30 epoch.
- **Ảnh sai trên val** (`runs/_val/base_s0_val/`):

  ![Ma trận nhầm lẫn chuẩn hoá trên val của base_s0](figures/base_s0_confusion_val.png)

  ![Dự đoán của base_s0 trên một batch val](figures/base_s0_val_batch1_pred.jpg) ![Nhãn thật của cùng batch](figures/base_s0_val_batch1_labels.jpg)

  1. Recall (0.70) thấp hơn hẳn precision (0.83): lỗi chủ yếu là **bỏ sót**, không phải báo nhầm.
  2. Các lớp "thiếu đồ" yếu nhất: `no_goggle` chỉ 0.35 được nhận đúng và **0.57 bị bỏ sót thành nền**; `no_gloves`
     0.64 (0.30 thành nền); `no_boots` 0.58 và **0.25 bị nhầm thành `boots`**. Các lớp vật lớn (`Person` 0.98,
     `forklift` 0.97) gần như không sai.
  3. Ảnh chụp toàn cảnh (kho hàng, bãi máy xúc): người và đồ bảo hộ chỉ vài chục pixel, model bỏ sót hoặc gán điểm thấp
     (0.3) cho `helmet`, `Person`.
- **Giả thuyết kiểm được** (mỗi cái đổi một yếu tố):
  - **H1 (dung lượng):** `yolo26n` quá nhỏ để phân biệt chi tiết nhỏ (`no_goggle` vs mắt có kính, `no_boots` vs `boots`)
    → model lớn hơn `yolo26s` sẽ tăng mAP50-95 và recall ở cùng 30 epoch.
  - **H2 (lịch LR):** lịch linear hạ LR ngay sau warmup nên model chưa hội tụ → WSD (giữ LR đỉnh 80% số epoch, giảm
    "1-sqrt" ở 20% cuối) sẽ tăng mAP trong cùng số epoch.
  - **H3 (độ phân giải):** vật nhỏ và chi tiết `no_*` bị mất ở 640 → `imgsz=800` sẽ tăng recall.

## 4. Thí nghiệm

Metric chính: **val mAP50-95**. Metric phụ: **val recall**. Mỗi kỹ thuật chạy seed 0, cùng mọi tham số khác với baseline.
Luật chọn cấu hình chốt viết sẵn trong `kaggle/phase2.py` **trước khi** có kết quả: kỹ thuật có val mAP50-95 cao nhất ở
seed 0, rồi chạy thêm seed 1 và 2 cho nó.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | Metric chính trên val | Metric phụ trên val | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | 0.520 | 0.696 | 5.8 | baseline |
| base_s1 | — (seed 1) | — | 0.519 | 0.676 | 5.8 | baseline |
| base_s2 | — (seed 2) | — | 0.522 | 0.693 | 5.6 | baseline |
| yolo26s_s0 | `model=yolo26s.pt` | H1 dung lượng | **0.572** | **0.733** | 7.0 | tốt nhất seed 0 (+0.051) → chốt |
| wsd_s0 | `--schedule wsd --decay 0.2` | H2 lịch LR | 0.515 | 0.660 | 5.3 | không giúp (−0.006), recall giảm |
| img800_s0 | `imgsz=800` | H3 độ phân giải | 0.543 | 0.700 | 6.7 | có ích (+0.023), kém yolo26s |
| yolo26s_s1 | `model=yolo26s.pt` (seed 1) | H1 | 0.570 | 0.719 | 6.9 | xác nhận |
| yolo26s_s2 | `model=yolo26s.pt` (seed 2) | H1 | 0.573 | 0.728 | 6.6 | xác nhận |

![val mAP50-95 từng run](runs/val_bars.png)

Phút là thời gian train + val mỗi epoch trên một T4 (từ `run.json`). Tổng 8 run ≈ 50 phút GPU, chạy hai run song song
trên T4 x2.

- **yolo26s (H1, đúng):** val mAP50-95 0.520 → 0.572 và recall 0.696 → 0.733 ở seed 0. Train loss (1.00) và val loss
  (0.98) đều thấp hơn baseline (1.17 / 1.12) ở cùng epoch: model lớn khớp dữ liệu tốt hơn mà chưa overfit, đúng với chẩn
  đoán underfit. Cái giá: train chậm hơn ~20% (7.0 so với 5.8 phút), suy luận ~9 ms/ảnh so với ~4 ms/ảnh trên T4.
  ![base_s0 so với yolo26s_s0](runs/yolo26s_s0/n20_curves.png)
- **WSD (H2, sai):** LR giữ ở 0.002 suốt 24 epoch, mAP thấp hơn baseline gần như cả quá trình (epoch 20: 0.482 so với
  0.504), chỉ bắt kịp một phần trong 6 epoch cooldown (+0.038 ở 7 epoch cuối) và dừng ở 0.515. Precision tăng (0.870)
  nhưng recall giảm (0.660). Với 30 epoch, giữ LR cao lâu hơn không bù được phần thiếu hội tụ; "chưa hội tụ" ở đây là do
  dung lượng / số epoch chứ không phải do lịch linear hạ LR sớm. Cooldown 20% có thể quá ngắn: muốn kiểm tiếp phải thử
  `--decay 0.4` hoặc nhiều epoch hơn.
  ![base_s0 so với wsd_s0](runs/wsd_s0/n20_curves.png)
- **imgsz=800 (H3, đúng một phần):** mAP50-95 +0.023 và val loss thấp hơn (1.03 so với 1.12), nhưng recall chỉ +0.004:
  độ phân giải giúp định vị box chính xác hơn (mAP ở IoU cao), chưa giúp nhiều cho việc *thấy* vật nhỏ. Chi phí +16% thời gian.
  ![base_s0 so với img800_s0](runs/img800_s0/n20_curves.png)

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: yolo26s

Ba seed ghép cặp (cùng seed = cùng thứ tự dữ liệu và khởi tạo head), `tools/compare.py`, chỉ trên val:

```text
metric: map50_95 (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.5203  B 0.5716  B-A +0.0513
  seed 1:  A 0.5189  B 0.5704  B-A +0.0515
  seed 2:  A 0.5215  B 0.5725  B-A +0.0510
mean B-A +0.0513   [min, max] of 3 paired differences [+0.0510, +0.0515] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

metric: recall (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.6957  B 0.7326  B-A +0.0368
  seed 1:  A 0.6759  B 0.7191  B-A +0.0433
  seed 2:  A 0.6932  B 0.7279  B-A +0.0347
mean B-A +0.0383   [min, max] of 3 paired differences [+0.0347, +0.0433] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
```

Thêm: mAP50 +0.050 [+0.047, +0.054], precision +0.046 [+0.040, +0.052] (`runs/compare_*.json`).

Đọc đúng mức: cả ba cặp cùng dấu dương, khoảng [min, max] **không cắt 0** ở cả metric chính lẫn recall, nên `yolo26s` không
đổi mAP lấy recall. Hiệu (+0.051) lớn hơn khoảng 15 lần độ dao động giữa các seed của baseline (0.519–0.522). Nhưng với
3 seed, p nhỏ nhất có thể là 0.25 và đây chưa phải khoảng tin cậy: kết luận là "hướng nhất quán, dao động nhỏ trên val",
chưa phải bằng chứng thống kê. Cũng lưu ý đây là so sánh ở cùng 30 epoch; một phần lợi ích có thể là `yolo26s` hội tụ nhanh hơn.

## 6. Ngưỡng

- **Quy tắc (đặt trước, trong `kaggle/phase2.py`):** ngưỡng cao nhất mà vẫn giữ recall trung bình các lớp ≥ **0.6** trên val
  (`calibrate.py --rule recall --target 0.6`). Lý do: người dùng ở mục 1 cần ít báo nhầm để không bỏ qua cảnh báo, nhưng
  không được để recall rơi dưới mức hiện có của baseline ở ngưỡng tương tự.
- **Kết quả trên val (yolo26s_s0):** ngưỡng **0.68** → precision 0.948, recall 0.605. Ngưỡng mặc định 0.25 → precision
  0.835, recall 0.755. Baseline với cùng quy tắc chỉ đạt ngưỡng 0.56 (P 0.93, R 0.60).

  ![Precision / recall theo ngưỡng trên val của yolo26s_s0](runs/yolo26s_s0/threshold.png)

- **Nên dùng ngưỡng nào:** với bài toán an toàn, bỏ sót đắt hơn, nên nhìn lại thì mục tiêu 0.6 là **quá thấp**: ngưỡng
  0.68 bỏ đi 15 điểm recall để đổi lấy 11 điểm precision. Khi triển khai tôi sẽ dùng ngưỡng mặc định 0.25 (recall 0.755)
  hoặc đặt mục tiêu recall ≥ 0.75, và chọn lại **trên val**. Trong bài này ngưỡng 0.68 vẫn được giữ nguyên cho phép đo test,
  vì quy tắc đã chốt trước; đổi quy tắc sau khi thấy kết quả sẽ không còn trung thực.

## 7. Test (một lần)

Model chốt `yolo26s_s0` (best.pt), ngưỡng 0.6807 chốt trên val:

| Tập | mAP50-95 | mAP50 | Precision @0.68 | Recall @0.68 |
|---|---:|---:|---:|---:|
| val | 0.572 | 0.784 | 0.948 | 0.605 |
| test (200 ảnh, 2,997 box) | **0.579** | **0.787** | **0.948** | **0.621** |

**Số lượt đo test theo `runs/TEST_LOG.txt`: 2 lần**, cùng model, cùng ngưỡng, cùng script, ra cùng số. Lý do: lần đầu
(15:32 UTC) chạy trong phiên Kaggle *draft* tương tác; phiên đó bật "No persistence" nên khi tắt, toàn bộ `runs/` mất
(console vẫn ghi `test: mAP50-95 0.579 mAP50 0.787 P 0.948 R 0.621`). Tôi chạy lại nguyên script qua Kaggle CLI để có
file log và JSON (16:03 UTC). Không có gì được chọn hay đổi sau lần đo đầu: winner, ngưỡng, seed và epoch đều do luật
trên val trong `kaggle/phase2.py` quyết định trước.

Test gần như bằng val (mAP50-95 0.579 so với 0.572), không có dấu hiệu val bị "chọn quá tay". Test hơi cao hơn có thể do
dao động của 200 ảnh; với một split ngẫu nhiên từ cùng nguồn, test và val có cùng phân phối nên khác biệt nhỏ là hợp lý.

## 8. Hạn chế và bước tiếp

- **Ít seed:** 3 seed ghép cặp; với n=3, p sign-flip nhỏ nhất có thể là 0.25 và khoảng chỉ là [min, max] của 3 hiệu,
  không phải khoảng tin cậy. Các kỹ thuật không thắng chỉ có 1 seed, nên kết luận "không giúp" của chúng chỉ là hướng.
- **Ngân sách cố định 30 epoch:** baseline vẫn đang lên ở epoch 30; một phần lợi ích của model lớn có thể chỉ là "hội tụ
  nhanh hơn". Chưa thử baseline 60 epoch để tách hai hiệu ứng.
- **Chi phí:** `yolo26s` chậm hơn khi suy luận (khoảng 9–12 ms/ảnh so với 4–5 ms/ảnh của n trên T4, đo trong log val)
  và nặng hơn khoảng 4 lần; chưa đo trên thiết bị triển khai thật.
- **Dữ liệu:** một nguồn, 600 ảnh train, val 200 ảnh đã dùng để chọn kỹ thuật, ngưỡng và epoch tốt nhất (best.pt) nhiều
  lần nên số val hơi lạc quan. Chia theo ảnh, không theo buổi chụp, nên có thể có ảnh gần giống nhau giữa train và test.
- **Nếu có thêm 20 giờ GPU:** chạy baseline và `yolo26s` 60–100 epoch với ≥ 5 seed để có CI bootstrap; tìm LR cho
  `yolo26s` (4–6 giá trị, 1 seed, rồi xác nhận); thử `yolo26s` + `imgsz=800` (tổ hợp hai yếu tố, sau khi từng yếu tố đã
  được đo riêng). **Nếu có thêm 500 ảnh có nhãn:** ưu tiên các lớp `no_goggle`, `no_gloves`, `no_boots` và ảnh toàn cảnh
  người nhỏ, vì đó là nơi model bỏ sót nhiều nhất.

## 9. Cách chạy lại

Phiên bản: Python 3.13.16 (Kaggle), `ultralytics==8.4.226`, torch có sẵn trên Kaggle, GPU Tesla T4 x2.
Mã Kaggle: `kaggle/common_job.py` (hàm chung), `kaggle/phase1.py` (baseline 2 seed), `kaggle/phase2.py` (kỹ thuật, seed,
so sánh, ngưỡng, test). Mỗi kernel = `common_job.py` + file phase ghép lại (`kaggle/build/phase*/`).

```bash
# Trên máy: cài Kaggle CLI, đăng nhập, đẩy hai kernel (lượt 2 đọc output của lượt 1 qua kernel_sources)
kaggle kernels push -p kaggle/build/phase1 --accelerator NvidiaTeslaT4
kaggle kernels output baonkvzbz/n20-phase1-baseline -p kaggle_out/phase1
kaggle kernels push -p kaggle/build/phase2 --accelerator NvidiaTeslaT4
kaggle kernels output baonkvzbz/n20-phase2-techniques -p kaggle_out/phase2
```

Các lệnh tương đương chạy trực tiếp (một GPU, thay `device=` theo máy):

```bash
pip install -r requirements.txt
python tools/prepare_data.py --source construction-ppe
C="data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 workers=2 cache=ram"
for s in 0 1 2; do python tools/train.py --name base_s$s $C seed=$s; python tools/evaluate.py runs/base_s$s --data data/construction-ppe/data.yaml; done
python tools/train.py --name yolo26s_s0 $C seed=0 model=yolo26s.pt
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 $C seed=0
python tools/train.py --name img800_s0 $C seed=0 imgsz=800
for r in yolo26s_s0 wsd_s0 img800_s0; do python tools/evaluate.py runs/$r --data data/construction-ppe/data.yaml; done
for s in 1 2; do python tools/train.py --name yolo26s_s$s $C seed=$s model=yolo26s.pt; python tools/evaluate.py runs/yolo26s_s$s --data data/construction-ppe/data.yaml; done
python tools/compare.py --a "runs/base_s*" --b "runs/yolo26s_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/yolo26s_s*" --metric recall
python tools/calibrate.py runs/yolo26s_s0 --rule recall --target 0.6
python tools/evaluate.py runs/yolo26s_s0 --data data/construction-ppe/data.yaml --split test --final
python verify.py
```
