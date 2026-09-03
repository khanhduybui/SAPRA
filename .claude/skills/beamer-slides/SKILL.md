---
name: beamer-slides
description: >
  Tạo slide LaTeX Beamer cho thuyết trình hội thảo từ báo cáo nghiên cứu SAPRA.
  Dùng khi người dùng nói "làm slide", "tạo presentation", "beamer", "thuyết trình",
  "hội thảo", "báo cáo slide", "làm PowerPoint LaTeX", "tạo bài trình bày",
  hoặc bất kỳ yêu cầu nào liên quan đến việc tạo slide từ report/paper có sẵn.
  Skill này đọc Report/report.tex và codebase, dùng 5 sub-agent song song để
  sinh từng phần nội dung, cross-check chéo, rồi lắp ráp thành file .tex hoàn chỉnh
  theo đúng template HUST Beamer (presentation/Slide_HUST.tex).
---

# Beamer Slides Generator for SAPRA

Sinh bài thuyết trình LaTeX Beamer hoàn chỉnh từ báo cáo SAPRA (`Report/report.tex`)
và codebase. Sử dụng kiến trúc multi-agent: 5 agent sinh nội dung song song,
sau đó cross-check chéo để đảm bảo tính chính xác, nhất quán và mạch lạc.

## Vai trò của skill

Skill này **không** chỉ đơn thuần sao chép văn bản từ report sang slide. Nó:
- Trích xuất thông tin cốt lõi từ report và codebase
- Tổ chức lại nội dung cho phù hợp với khẩu vị hội thảo (ngắn gọn, trực quan)
- Giữ nguyên các con số, công thức, và kết quả từ report
- Tuân thủ nghiêm ngặt template HUST Beamer
- Cho phép 5 agent kiểm tra chéo lẫn nhau để bắt lỗi

## Quy trình tổng thể

Có **5 pha**, chạy tuần tự:

```
Pha 1: Đọc input     (1 agent đọc report + template + codebase)
Pha 2: Sinh nội dung (5 agent song song, mỗi agent 1 phần)
Pha 3: Cross-check   (5 agent song song kiểm tra chéo)
Pha 4: Lắp ráp       (1 agent tổng hợp)
Pha 5: Kiểm tra cuối (đọc lại file output, báo cáo)
```

## Pha 1: Đọc và trích xuất thông tin

Trước khi spawn các agent sinh nội dung, **bạn (main agent)** phải đọc các file sau:

1. `Report/report.tex` — toàn bộ nội dung báo cáo
2. `presentation/Slide_HUST.tex` — template Beamer hiện có
3. `presentation/beamerthemeHUST.sty` — các lệnh tùy chỉnh của HUST theme
4. `CLAUDE.md` — cấu trúc project, các lệnh, file map
5. `SAPRA_ARCHITECTURE.md` — chi tiết kiến trúc SAPRA (nếu tồn tại)
6. `code/adapter/spara.py` — đọc ít nhất 60 dòng đầu để nắm config

Từ các file trên, trích xuất các thông tin sau để cung cấp cho các agent:
- **Metadata**: tên tác giả, trường, advisor, email, title của report
- **Số liệu chính**: Bảng kết quả chính (Bảng 2: main_all), bảng horizon summary, bảng ablation, bảng baselines
- **Công thức quan trọng**: Các phương trình SAPRA chính (Eq. 1-14 trong report)
- **Mô tả kiến trúc**: Mô tả Hình 1 (SAPRA overall architecture)
- **Danh sách hình**: Các file ảnh trong `plot/` và `Report/images/`
- **Danh sách backbone**: iTransformer, LSTM, DLinear, TSMixer, TimeKAN, NHiTS
- **Danh sách horizon**: 24, 48, 72, 168, 336

## Pha 2: Sinh nội dung song song

Spawn **5 agent cùng lúc**, mỗi agent chịu trách nhiệm một phần. Mỗi agent
**phải** được spawn với `mode: "auto"` (không cần user approval cho từng tool call
vì đây là read-only work) nhưng `isolation: "worktree"` là không cần thiết.

Các agent phải được cung cấp **đầy đủ context** trong prompt — bao gồm các số liệu
đã trích xuất từ Pha 1. Không để agent tự đọc lại report vì sẽ gây lãng phí token.

### Agent 1: Introduction & Motivation (3-5 slides)

**Nội dung cần sinh:**
- Slide tiêu đề (giữ nguyên từ report title)
- Slide đặt vấn đề: 3 loại lỗi chính của backbone thuần SCADA
  1. Công suất dương ban đêm (~3,200 W)
  2. Đánh giá thấp đỉnh công suất (L1 → median)
  3. Không bắt được biến động thời tiết tương lai
- Slide: Tại sao không nhồi NWP trực tiếp vào backbone? (3 trở ngại: độ phân giải thô, khác đơn vị W/m² vs W, mỗi backbone kiến trúc khác nhau)
- Slide: Ý tưởng SAPRA — post-hoc adapter, giữ nguyên backbone, học cơ chế can thiệp có điều kiện
- Slide: 3 đóng góp chính (source-aware, backbone-agnostic, physical constraints)

**Output format:** Mỗi slide là một `\begin{frame}...\end{frame}`. Dùng `\useThinBar` và `\useStyleHustFull` cho section này.

**Style notes:**
- Dùng `\alert{}` để nhấn mạnh các con số quan trọng
- Dùng `\textbf{}` cho các khái niệm chính
- Có thể dùng `\pause` để chia ý trong slide phức tạp
- Chèn `\hustintropage{}` và `\hustsectionpage{}` nếu muốn

### Agent 2: Data & Preprocessing (3-4 slides)

**Nội dung cần sinh:**
- Slide: Tổng quan dữ liệu — Trung Nam plant (458 kWp, Ninh Thuận), SCADA 29 features
- Slide: NWP data — GFS qua Open-Meteo, 13 biến, 11.64°N 108.94°E
- Slide: Cơ chế trượt cửa sổ kép — SCADA lookback L + NWP look-ahead H
- Slide: Data split — train 2025 (90/10), test Jan–Feb 2026, chronological

**Bảng cần đưa vào:** Bảng phân nhóm đặc trưng SCADA (4 nhóm: Bức xạ 12, Công suất 8, Khí tượng 5, Thời gian 4)

**Style notes:** Dùng `\useStyleLogoOnly` và `\useThickBar` để tạo sự khác biệt với section trước.

### Agent 3: SAPRA Method & Architecture (5-7 slides)

Đây là phần quan trọng nhất — cần trình bày rõ kiến trúc SAPRA.

**Nội dung cần sinh:**
- Slide: Tổng quan kiến trúc SAPRA (mô tả Hình 1)
  - Nhánh SCADA → Backbone → Y_base
  - Nhánh NWP → NWP Calibrator → Y_nwp
  - Khối trích chọn đặc trưng → Khối ra quyết định → Khối trộn chuyên gia + vật lý
- Slide: NWP Calibrator — MLP 13→16→C, ánh xạ W/m² → W
- Slide: Ngữ cảnh cấp ngày z_d — tóm tắt NWP, độ đồng thuận, xu thế SCADA, thời gian
- Slide: Cơ chế quyết định — gate g_d, trust λ_d, amplitude A_d (kèm công thức)
- Slide: Trộn chuyên gia — Keep path vs Correct path (kèm công thức Eq. keep, Eq. correct)
- Slide: Hiệu chỉnh dư δ_h — hourly modulation, m_h vector, physical scale s_h (kèm công thức)
- Slide: Physical projection + Loss function — night=0, ReLU, peak-weighted pinball + regularization

**Công thức PHẢI đưa vào (chọn lọc, không nhồi nhét):**
- E_corr = λ·y_base + (1-λ)·y_nwp + δ
- y_raw = y_base + g_d(E_corr - y_base)
- ŷ = (1-m_night)·ReLU(y_raw)
- L = L_forecast + β·L_L1 + η·L_night + κ·L_keep

**Style notes:** Dùng `\useStyleHustFull` và `\useThinBar`. Dùng `\begin{columns}` để chia slide phức tạp.

### Agent 4: Results & Analysis (6-8 slides)

**Nội dung cần sinh:**
- Slide: Thiết lập thực nghiệm — 6 backbone × 5 horizon, 2-phase training, ~2,900 params
- Slide: BẢNG KẾT QUẢ CHÍNH — trích từ Bảng 2 (main_all) trong report
  - Chỉ cần chọn subset đại diện, KHÔNG đưa toàn bộ 30 dòng
  - Gợi ý: chọn 3 backbone (LSTM, iTransformer, TimeKAN) × 3 horizon (24, 72, 336)
  - HOẶC: đưa bảng horizon summary (Bảng 3 — gọn hơn, nhiều thông tin hơn)
- Slide: Xu hướng theo horizon — MAE gain tăng từ +10.6% → +60.2%
  - Kèm nhận xét: horizon càng dài, NWP càng có giá trị
- Slide: Peak Gain — luôn > MAE Gain, vùng đỉnh là nơi adapter tạo giá trị lớn nhất
- Slide: Phân tích ablation — kết quả Bảng 4 (ablation trên LSTM H=48)
  - Nhấn mạnh: δ_h là thành phần quan trọng nhất; gate cấp ngày > gate cấp giờ
- Slide: So sánh baselines — Bảng 5 (NWP-only MLP, Linear Fusion, Early-Fusion vs SAPRA)
- Slide (optional): Phân bố sai số theo giờ + Case study
- Slide: Kiểm định Diebold-Mariano — DM-MSE = 19.04 (p < 10⁻⁴)

**Quy tắc trình bày bảng:**
- Dùng `\small` hoặc `\footnotesize` cho bảng
- Luôn có caption ngắn gọn bên trên hoặc bên dưới bảng
- Dùng `\textbf{}` cho các dòng SAPRA để làm nổi bật
- Nếu bảng quá rộng, dùng `\setlength{\tabcolsep}{...}` để điều chỉnh

**Style notes:** Dùng `\useStyleLogoOnly` cho các slide nhiều bảng số liệu.

### Agent 5: Conclusion & References (2-3 slides)

**Nội dung cần sinh:**
- Slide: Tổng kết đóng góp — 4 điểm chính (cải thiện nhất quán, hiệu quả horizon dài, cơ chế an toàn, R² và sai số đêm)
- Slide: Hạn chế & Hướng phát triển — single plant, NWP hồi cứu, δ trade-off, ensemble NWP
- Slide: Tài liệu tham khảo (chọn 5-6 tài liệu quan trọng nhất từ report)

**References cần đưa vào (theo đúng format Beamer HUST):**
```latex
\begin{thebibliography}{10}
\bibitem{lstm} S. Hochreiter and J. Schmidhuber, ``LSTM,'' Neural Computation, 1997.
\bibitem{itransformer} Y. Liu et al., ``iTransformer,'' ICLR, 2024.
\bibitem{dlinear} Z. Zeng et al., ``Are Transformers Effective for Time Series Forecasting?'' AAAI, 2023.
\bibitem{nwp_solar} R. H. Inman et al., ``Solar Forecasting Methods,'' Progress in Energy, 2013.
\bibitem{pinball} I. Takeuchi et al., ``Nonparametric Quantile Estimation,'' JMLR, 2006.
\end{thebibliography}
```

**Style notes:** Dùng `\useStyleLogoOnly` cho trang references. Dùng `\hustthankyou` cho trang kết.

## Pha 3: Cross-check chéo

Sau khi cả 5 agent hoàn thành Pha 2, spawn **5 agent cross-check** song song.
Mỗi agent kiểm tra **một phần khác** (không phải phần mình đã viết).
Sử dụng assignment vòng tròn: Agent 1→check Agent 2, Agent 2→check Agent 3, ..., Agent 5→check Agent 1.

**Mỗi cross-check agent phải kiểm tra 4 tiêu chí:**

1. **Tính chính xác số liệu (Numerical Accuracy):**
   - Đối chiếu MỌI con số trong slide với report gốc
   - MAE, Gain%, R², Night MAE — tất cả phải khớp chính xác
   - Sai một con số → báo lỗi CRITICAL

2. **Tính nhất quán (Consistency):**
   - Các ký hiệu toán học có đồng nhất giữa các section không?
   - Cùng một đại lượng có bị gọi bằng hai tên khác nhau không?
   - Tên backbone, horizon có viết đúng và nhất quán không?

3. **Tính liên kết logic (Logical Flow):**
   - Section trước có đặt nền móng đủ cho section sau không?
   - Có khái niệm nào được dùng ở section sau mà chưa được giới thiệu ở section trước không?
   - Thứ tự slide có hợp lý cho người nghe lần đầu không?

4. **Tuân thủ template (Template Compliance):**
   - Có dùng đúng các lệnh HUST theme không?
   - Style commands (\useStyleFull, \useThinBar, etc.) có được dùng đúng không?
   - Các frame environment có đúng cú pháp không?

**Output của cross-check agent:**
```
SECTION: [tên section được check]
CHECKED_BY: [tên agent]
## Numerical Issues
- [List các con số sai, kèm giá trị đúng từ report]
## Consistency Issues
- [List các vấn đề không nhất quán]
## Logical Flow Issues
- [List các vấn đề về logic]
## Template Issues
- [List các vấn đề về template]
## Overall Verdict: PASS / FAIL_WITH_MINOR / FAIL_WITH_MAJOR
```

## Pha 4: Lắp ráp

**Bạn (main agent)** sẽ tổng hợp output từ tất cả agent và cross-check, rồi viết file
`presentation/sapra_presentation.tex`.

Các bước lắp ráp:

1. **Thu thập output** từ 5 agent nội dung + 5 agent cross-check
2. **Phân loại lỗi:**
   - CRITICAL (sai số liệu): sửa ngay, không hỏi
   - WARNING (không nhất quán, thiếu logic): sửa nếu rõ ràng, nếu không thì ghi chú
   - INFO (template, style): sửa theo template
3. **Lắp ráp theo thứ tự:**
   ```latex
   \documentclass[t, aspectratio=169]{beamer}
   % ... preamble từ template ...
   \begin{document}
   \hustintropage{}
   \husttitlepage
   % Table of contents
   \resetPageCount \showPageNumber
   % === SECTION 1: Introduction ===
   \useStyleHustFull \useThinBar
   \section{Giới thiệu & Động lực nghiên cứu}
   % ... slides từ Agent 1 ...
   % === SECTION 2: Data ===
   \section{Dữ liệu & Tiền xử lý}
   % ... slides từ Agent 2 ...
   % === SECTION 3: Method ===
   \section{Phương pháp đề xuất: SAPRA}
   % ... slides từ Agent 3 ...
   % === SECTION 4: Results ===
   \section{Kết quả thực nghiệm}
   % ... slides từ Agent 4 ...
   % === SECTION 5: Conclusion ===
   \section{Kết luận}
   % ... slides từ Agent 5 ...
   \hustthankyou
   \end{document}
   ```
4. **Thêm các yếu tố toàn cục:**
   - Preamble: giữ nguyên từ `Slide_HUST.tex` (dùng `[blue, 169]` cho beamerthemeHUST)
   - Title/Author/Institute: cập nhật từ report metadata
   - TOC slide: liệt kê 5 section chính
   - Section divider slides: `\hustsectionpage{...}` giữa các section chính
   - Thank you slide: `\hustthankyou`
   - Contact slide (optional): `\hustcontactpage{...}{...}`

5. **Ghi file** vào `presentation/sapra_presentation.tex`

## Pha 5: Kiểm tra cuối

Sau khi lắp ráp, đọc lại file output và kiểm tra:

- [ ] File có compile được không? (kiểm tra cú pháp LaTeX cơ bản)
- [ ] Tất cả `\begin{frame}` đều có `\end{frame}` tương ứng?
- [ ] Tất cả `\begin{columns}` đều có `\end{columns}`?
- [ ] Các lệnh `\useStyle*` và `\useThinBar`/`\useThickBar` có được đặt TRƯỚC mỗi section không?
- [ ] Các section có section divider không? (`\hustsectionpage{TÊN SECTION}`)
- [ ] TOC có khớp với số section thực tế không?
- [ ] Các file ảnh tham chiếu có tồn tại trong `plot/` hoặc `Report/images/` không?
- [ ] File có UTF-8 encoding cho tiếng Việt không?
- [ ] Số trang có được reset sau title page không? (`\resetPageCount`)

Báo cáo cho user:
- Tổng số slide
- Số lượng cross-check issues đã phát hiện và sửa
- Danh sách file ảnh được tham chiếu
- Cảnh báo nếu có vấn đề không thể tự động sửa

## Quy ước quan trọng cho nội dung slide

### Nguyên tắc chung
- **Ngắn gọn:** Mỗi slide ≤ 7 dòng bullet, mỗi bullet ≤ 2 dòng
- **Trực quan:** Ưu tiên bảng, công thức, hình ảnh hơn là text dài
- **Tiếng Việt:** Toàn bộ nội dung bằng tiếng Việt (trừ thuật ngữ kỹ thuật và tên riêng)
- **Số liệu:** Mọi con số PHẢI khớp chính xác với report
- **Ký hiệu toán:** Dùng đúng LaTeX math mode, nhất quán với report

### Cách dùng HUST template commands
Xem `references/hust-template-guide.md` để biết chi tiết về:
- 4 kiểu background (`\useStyleFull`, `\useStyleLogoOnly`, `\useStyleHustFull`, `\useStyleHustOnly`)
- 2 kiểu thanh tiêu đề (`\useThinBar`, `\useThickBar`)
- Các trang đặc biệt (`\husttitlepage`, `\hustsectionpage`, `\hustthankyou`, `\hustcontactpage`)
- Căn lề và màu sắc

### Công thức toán
- Dùng `\begin{equation}...\end{equation}` cho công thức quan trọng
- Dùng `$...$` cho ký hiệu inline
- KHÔNG dùng `\begin{align}` trong Beamer nếu có thể — nó dễ gây lỗi với overlay

### Bảng biểu
- Luôn bọc trong `\begin{table}` environment
- Dùng `\small` hoặc `\footnotesize` để vừa slide
- Dùng `\textbf{}` cho dòng kết quả của mình
- Đặt `[H]` flag nếu cần (cần `\usepackage{float}`)

### Hình ảnh
- Copy ảnh từ `plot/` vào `presentation/images/` nếu cần
- Dùng `\includegraphics[width=0.85\textwidth]{...}`
- Luôn có caption hoặc credit line cho hình

## File đầu ra

File duy nhất được tạo ra: `presentation/sapra_presentation.tex`

File này phải:
- Compile được với `pdflatex` hoặc `lualatex` (có `\usepackage[utf8]{vietnam}`)
- Dùng theme `[blue, 169]` cho beamerthemeHUST
- Bao gồm tất cả nội dung từ 5 section
- Có TOC, section dividers, thank you page
- Số trang hiển thị sau title page
- Tổng độ dài: 20-25 slides

## Cấu trúc thư mục

```
presentation/
├── Slide_HUST.tex           # Template gốc (KHÔNG sửa)
├── beamerthemeHUST.sty      # HUST theme (KHÔNG sửa)
├── sapra_presentation.tex   # OUTPUT — file được tạo ra
└── images/                  # Ảnh nền HUST theme + ảnh plot
```
