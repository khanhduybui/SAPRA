# SAPRA — Source-Aware Physics-Guided Residual Adaptation

> **Submission protocol notice (August 2026).** The hard-coded numerical summaries and legacy DM/ablation claims retained later in this README are archival and must not be cited. Submission results are produced only by `code/run_canonical_experiments.ps1` under the version exported as `PROTOCOL_VERSION` in `code/experiment_protocol.py`; `code/canonical_results.py` rejects incomplete or mixed-protocol artifacts. The current English manuscript is `report/report.tex` and is built with `latexmk -pdf`.

Một **tầng hiệu chỉnh hậu nghiệm nhẹ (~2.900 tham số)** cho bài toán dự báo công suất
điện mặt trời. SAPRA không huấn luyện lại mô hình nền, mà gắn thêm một adapter đứng
sau đầu ra của mô hình chuỗi thời gian đã đóng băng, dùng **dự báo thời tiết số (NWP)**
để sửa ba loại lỗi có cấu trúc: công suất dương ban đêm, đánh giá thấp đỉnh, và không
thấy biến động thời tiết tương lai.

Được đánh giá **cross-site trên hai nhà máy ở hai vùng khí hậu**: Site VN (Ninh Thuận,
Việt Nam) và DKASC (Alice Springs, Australia).

📄 **Paper**: [`report/report.pdf`](report/report.pdf) — bản thảo journal 2 cột (IEEEtran, tiếng Việt).
📘 **Tham chiếu kỹ thuật nhanh**: [`CLAUDE.md`](CLAUDE.md).

---

## 1. Ý tưởng cốt lõi

Mô hình chuỗi thời gian (LSTM, Transformer, DLinear…) chỉ thấy **quá khứ** nên có ba
điểm mù cố hữu với điện mặt trời. Thay vì nhồi NWP vào từng backbone (tốn công, khó so
sánh công bằng), SAPRA tách bạch:

```
x_scada [B,L,Ds] ──► Backbone (đóng băng) ──► y_base [B,H,C]
x_nwp   [B,H,13] ──► NWP Calibrator        ──► y_nwp  [B,H,C]

Cấp NGÀY  (D=H/24):  z_day ─► Encoder ─► gate g_d , trust λ_d , amplitude A_d
Cấp GIỜ:              m_h   ─► MLP_nano ─► residual r_h

E_keep = y_base                                  (đường giữ nguyên — 0 tham số)
E_corr = λ·y_base + (1-λ)·y_nwp + γ·A·tanh(r_h)·s_h   (đường hiệu chỉnh NWP)
y_raw  = y_base + g_d·(E_corr - y_base)           (cổng chọn lọc)
y      = (1 - m_night)·ReLU(y_raw)                (chiếu vật lý: night=0, ≥0)
```

Bốn thành phần thiết kế:
- **Keep path** (identity, 0 tham số) — chặn regression, adapter chỉ sửa khi đáng.
- **Correct path** — trọng số tin cậy nguồn `λ` quyết định tin SCADA hay NWP; residual `δ` bù sai lệch cục bộ.
- **Daily routing** — quyết định ở cấp ngày (ổn định hơn cấp giờ).
- **Physical projection** — ràng buộc cứng: đêm = 0, công suất ≥ 0.

---

## 2. Kết quả

### Site VN (458 kWp, 6 backbone × 5 horizon, test Jan–Feb 2026)

| Horizon | Base MAE | SAPRA MAE | MAE Gain | Peak Gain | R² |
|---|---|---|---|---|---|
| 24h  | 26.6 kW | 23.8 kW | **+10.6%** | +46.4% | 0.889 |
| 48h  | 35.7 kW | 25.2 kW | **+29.1%** | +56.0% | 0.908 |
| 72h  | 36.7 kW | 22.4 kW | **+38.9%** | +70.2% | 0.925 |
| 168h | 40.7 kW | 20.3 kW | **+50.1%** | +71.6% | 0.940 |
| 336h | 41.2 kW | 16.4 kW | **+60.2%** | +74.7% | 0.961 |

Cải thiện trên **cả 30/30 cấu hình**, không có suy giảm. Night MAE 135–179 W.

### DKASC (Alice Springs, ~235 kW, 6 backbone × 5 horizon, test 2024–2025)

| Horizon | Base MAE | SAPRA MAE | MAE Gain | Peak Gain | R² |
|---|---|---|---|---|---|
| 24h  | 7.30 kW | 7.03 kW | +3.4%  | +46.8% | 0.913 |
| 48h  | 8.04 kW | 7.31 kW | +9.0%  | +54.3% | 0.906 |
| 72h  | 8.45 kW | 7.45 kW | +11.6% | +55.7% | 0.900 |
| 168h | 9.13 kW | 7.33 kW | +19.5% | +58.3% | 0.907 |
| 336h | 9.28 kW | 7.33 kW | +20.6% | +54.6% | 0.904 |

**Peak gain dương toàn bộ 30/30** cấu hình (+31.8% → +79.3%). MAE tổng dương **28/30**
(hai ngoại lệ: iTransformer & TSMixer tại H=24, backbone ngắn hạn đã rất mạnh).

**Nhận định chung**: peak gain mạnh & ổn định ở mọi horizon/mọi backbone/cả hai site;
MAE gain tăng đơn điệu theo horizon (backbone dự báo càng dài càng kém → NWP đóng góp
càng nhiều). MAE của SAPRA hội tụ vào dải hẹp bất kể chất lượng backbone nền.

---

## 3. Cấu trúc thư mục

```
new_research/
├── README.md · CLAUDE.md · requirements.txt · .gitignore
│
├── code/                          # source (git-tracked)
│   ├── schema.py                  #   ⭐ path + cột + index + layout NWP tập trung
│   ├── data.py                    #   WindowDataset + chia tập
│   ├── utils.py metrics.py        #   seed/freeze/mask/hour + chỉ số
│   ├── spara_loss.py              #   loss vận hành (peak-weighted pinball + 3 regularizer)
│   ├── adapter/spara.py           #   ⭐ SAPRA adapter (~390 dòng)
│   ├── backbones/                 #   6 backbone (lstm, dlinear, itransformer, timekan, tsmixer, nhits)
│   ├── configs/                   #   5 config JSON (H=24/48/72/168/336)
│   ├── site_vn/                  #   pipeline Site VN
│   │   ├── prepare_data.py        #     raw→merge→validate (gọi legacy/)
│   │   ├── train.py               #     train backbone + SAPRA
│   │   ├── analyze.py             #     ablation/stratified/final
│   │   └── legacy/                #     backend build + analysis scripts
│   ├── dkasc/                     #   pipeline DKASC
│   │   ├── prepare_dkasc.py       #     5-min facility dump → hourly site AC + QC
│   │   ├── download_nwp_dkasc.py  #     GFS forecast (Open-Meteo, 2021+)
│   │   ├── build_merged_dkasc.py  #     merge SCADA(16)+NWP → h24/h168/h336
│   │   └── train_dkasc.py         #     train (backbone 2015–22 / adapter 2021–22)
│   ├── figures/make_paper_figs.py #   sinh hình cho paper → report/images/
│   └── archive/                   #   script one-off đã bị thay thế (giữ tham khảo)
│
├── data/                          # [gitignored] dữ liệu
│   ├── raw/                       #   Alice_Springs_20{15..25}.csv, final_merged (Site VN thô)
│   ├── site_vn/                  #   main_dataset.csv, merged_scada_nwp*.csv, gfs_forecast*.csv
│   └── dkasc/                     #   main_dataset_dkasc.csv, merged_dkasc*.csv, gfs_dkasc*.csv
│
├── checkpoints/                   # [gitignored] trọng số
│   ├── site_vn/                  #   *_Hybrid/ (backbone) + SAPRA/ (adapter, 30 config)
│   └── dkasc/                     #   DKASC_backbone/ (30) + SAPRA_DKASC/ (30 adapter+metrics)
│
├── report/                        # paper + luận văn
│   ├── report.tex / report.pdf    #   ⭐ bản thảo journal 2 cột
│   ├── main.tex + chapters/       #   bản luận văn HUST (modular)
│   ├── images/                    #   hình (kiến trúc + fig_gain/scatter/forecast + diurnal/case/dm)
│   └── fonts/ packages/ …
│
├── docs/                          # SAPRA_ARCHITECTURE.md + archive/ (proposal/plan cũ)
├── figures/                       # [gitignored] plot kết quả rời (01_..10_*.png)
├── presentation/                  # slide beamer
└── logs/                          # [gitignored] log train
```

**Nguyên tắc path**: mọi đường dẫn tập trung ở [`code/schema.py`](code/schema.py)
(`SITE_VN_DATA_DIR`, `DKASC_DATA_DIR`, `SITE_VN_CKPT_DIR`, `DKASC_CKPT_DIR`, `FIGURE_DIR`…).
Script pipeline nằm trong `code/<site>/` tự thêm `code/` vào `sys.path` để import core dùng chung.

---

## 4. Cài đặt & runtime

```bash
pip install -r requirements.txt      # torch(+CUDA), pandas, numpy, matplotlib, requests
```

> ⚠️ Trên máy này dùng launcher **`py`** (không phải `python`/`python3` — chúng vướng
> Windows Store alias). `py` → Python 3.13, torch+CUDA sẵn sàng. **Chạy mọi lệnh từ thư mục gốc.**

---

## 5. Pipeline đầy đủ

### Site VN

Pipeline Site VN dùng `code/site_vn/`, `data/site_vn/` và `checkpoints/site_vn/`.
Nếu cập nhật từ phiên bản trước, chuyển các thư mục dữ liệu và checkpoint cục bộ của site này sang các đường dẫn tương ứng.
```bash
py code/site_vn/prepare_data.py all                 # raw 1-min → hourly → merge → validate
py code/site_vn/train.py --config code/configs/sapra_h24.json  --backbone LSTM
py code/site_vn/train.py --config code/configs/sapra_h168.json --all-backbones
py code/site_vn/analyze.py all                      # ablation / stratified / final
```

### DKASC
```bash
# 1) Đặt Alice_Springs_20{15..25}.csv vào data/raw/
py code/dkasc/prepare_dkasc.py --diagnostics         # → data/dkasc/main_dataset_dkasc.csv (QC)
py code/dkasc/download_nwp_dkasc.py                  # → data/dkasc/gfs_dkasc_*.csv (GFS forecast 2021+)
py code/dkasc/build_merged_dkasc.py                  # → data/dkasc/merged_dkasc{,_h168,_h336}.csv
py code/dkasc/train_dkasc.py --all-backbones --horizon 24   # lặp cho 48/72/168/336
```

### Paper
```bash
py code/paper/make_paper_figs.py                   # sinh hình → report/images/
cd report && xelatex report.tex && xelatex report.tex   # 2 lượt cho tham chiếu chéo
```

---

## 6. Dữ liệu & thiết lập thực nghiệm

| | **Site VN** | **DKASC** |
|---|---|---|
| Vị trí | Ninh Thuận, VN (11.64°N) | Alice Springs, AU (23.76°S) |
| Công suất | ~458 kWp | ~235 kW |
| Target | AC + DC (`C=2`) | AC (`C=1`, không có DC) |
| Đặc trưng SCADA | 29 | 16 |
| Giai đoạn | 2025–2026 | 2015–2025 (10 năm) |
| NWP | GFS (Open-Meteo archive) | GFS **forecast** (historical-forecast-api, chỉ 2021+) |
| Split | train 2025 / test Jan–Feb 2026 | backbone 2015–22, adapter 2021–22 / val 23 / test 24–25 |

**Điểm mấu chốt của DKASC**: NWP forecast chỉ có từ 2021 → backbone (chỉ SCADA) học trên
toàn bộ 2015–2022, còn adapter (cần NWP) học trên phần giao 2021–2022. Cả hai dùng chung
một backbone → so sánh baseline vs SAPRA công bằng. QC dữ liệu thô: cắt spike (100 kW/kênh,
400 kW/site), ép công suất = 0 khi GHI < 5 W/m², resample 5-phút → giờ.

---

## 7. Điểm mạnh & điểm yếu (đánh giá trung thực)

### ✅ Điểm mạnh
- **Cross-site 2 vùng khí hậu** (VN nhiệt đới + AU sa mạc) — hiếm paper solar làm được; là điểm bán hàng chính.
- **DKASC là dataset công khai** → reproducible (điểm cộng lớn với reviewer).
- **Backbone-agnostic**: hiệu quả nhất quán trên 6 kiến trúc khác nhau (RNN / attention / linear / KAN / MLP-mixer / hierarchical).
- **Nhẹ & thực dụng**: ~2.900 tham số, không sửa backbone, gắn được lên bất kỳ mô hình nền nào.
- **Có ràng buộc vật lý + loss vận hành** (peak-weighted) — động cơ thực tế, không chỉ tối ưu MAE trung bình.
- **Kiểm chứng đầy đủ**: ablation, so sánh baseline, kiểm định Diebold–Mariano.
- **Báo cáo trung thực**: nêu cả kết quả âm (H=24 trên DKASC), không giấu.

### ⚠️ Điểm yếu (rủi ro reviewer sẽ tấn công)
1. **Tính point-in-time của NWP (rủi ro lớn nhất).** NWP là "archived forecast" và với
   Site VN thiếu metadata issue-time. Nếu GHI trong NWP quá gần quan trắc thực → toàn bộ
   kết quả "phục hồi đỉnh" có thể bị nghi **rò rỉ thông tin tương lai (leakage)**. Chuỗi
   gain tăng theo horizon + hội tụ dải hẹp là dạng dễ bị chất vấn. **Cần chứng minh NWP
   không hoàn hảo** (report skill NWP GHI vs quan trắc) hoặc khôi phục đúng issue-time.
2. **Novelty vừa phải**: post-hoc correction + residual + NWP fusion + MoE gating là vùng
   đã cày nhiều; đóng góp nằm ở *kết hợp kỹ thuật cụ thể* chứ chưa đột phá.
3. **Baseline còn "yếu"**: mới so với NWP-only / linear / early-fusion (tự dựng), thiếu so
   sánh với phương pháp hybrid NWP+ML đã công bố trong literature.
4. **Related work mỏng** — cần dày hơn và định vị novelty sắc hơn cho tạp chí nghiêm túc.
5. **NWP đơn mô hình** (GFS), chưa ensemble/uncertainty.
6. **DKASC ghép nhiều hệ PV** thành "1 nhà máy tổng" — không phải nhà máy đơn thực địa.

### 🎯 Triển vọng công bố (nếu dịch sang tiếng Anh)
- **Khá tốt** ở nhóm ứng dụng: *MDPI Energies, IEEE Access, Energy Reports, Applied Sciences* (minor–major revision).
- **Trung bình / cần sửa lớn** ở nhóm chuyên sâu: *Solar Energy, Applied Energy, IEEE Trans. Sustainable Energy* — phải xử lý (1) và (3) trước.
- Dịch tiếng Anh là **điều kiện cần, không đủ**; thứ nâng hạng thật sự là **giải quyết nghi vấn NWP-leakage**.

---

## 8. Ràng buộc thiết kế & tái lập
- **Không sửa backbone** — adapter chỉ cần `y_base`.
- **Backbone đóng băng** — thiết lập chính.
- **Chia theo thời gian, không shuffle** — tránh rò rỉ (per-site, xem mục 6).
- **Huấn luyện xác định (deterministic)**, seed = 42.
- **Giữ ngày outage/curtailment** — model học coi gap là nhiễu.
- Data & checkpoint **gitignored** (tái tạo bằng pipeline mục 5). Repo có git; mọi thay đổi lớn đều commit để undo được.
