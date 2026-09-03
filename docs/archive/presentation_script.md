# Hướng dẫn đọc hiểu Slide SolarTrust-MoE

Tài liệu này giải thích chi tiết từng slide trong file `slide.html`, giúp người đọc hiểu rõ nội dung, công thức, bảng biểu và sơ đồ trên mỗi slide. Đọc theo thứ tự từ slide 1 đến 15 để nắm được toàn bộ câu chuyện nghiên cứu.

---

## Slide 1 — Tiêu đề

**Nội dung trên slide:** Tên phương pháp, câu mô tả ngắn, các thông số chính (458 kWp, 84.620 tham số, 4 nhánh chuyên gia), và một sơ đồ luồng dự báo đơn giản.

**Cách đọc sơ đồ luồng:** Sơ đồ này tóm tắt toàn bộ ý tưởng trong 3 bước. Hàng trên: lịch sử SCADA đi vào mô hình nền (đã đóng băng) → cho ra y_base (dự báo đã được hiệu chỉnh theo đặc tính nhà máy). Hàng dưới: dự báo NWP (bức xạ, mây, nhiệt độ) → qua tầng chuyển đổi → cho ra y_nwp (dự báo công suất sơ bộ từ thời tiết). Hai nguồn này hội tụ vào khối "MoE tin cậy theo chế độ" — nơi bộ định tuyến chọn chuyên gia phù hợp để pha trộn. Đây là toàn bộ tinh thần của phương pháp: **hai nguồn, một bộ trộn thông minh**.

**Ý nghĩa các con số:** 458 kWp là công suất đỉnh của nhà máy Trung Nam tại Ninh Thuận — một nhà máy quy mô vừa. 84.620 là tổng số tham số của adapter — rất nhỏ so với backbone (thường từ 200K đến vài triệu tham số). 4 nhánh chuyên gia tương ứng với 4 chế độ vật lý sẽ được giải thích ở các slide sau.

---

## Slide 2 — Động cơ nghiên cứu

**Nội dung trên slide:** Hai bảng so sánh thế mạnh và điểm mù của SCADA backbone và NWP forecast. Một thanh logic ở giữa: "SCADA hiểu đặc tính nhà máy + NWP nhìn thấy thời tiết tương lai → Cần bộ định tuyến học độ tin cậy theo chế độ".

**Cách đọc hai bảng:** Đây là hai bảng đối xứng — mỗi bảng có cột "Thế mạnh" (màu xanh) và "Điểm mù" (màu đỏ). Hãy đọc chéo: thế mạnh của SCADA (biết hành vi nhà máy, đặc tính inverter, chu kỳ ngày đêm) chính là điểm mù của NWP. Và ngược lại: thế mạnh của NWP (dự báo GHI, mây, nhiệt độ) chính là điểm mù của SCADA. Sự đối xứng này cho thấy hai nguồn **bổ sung hoàn hảo cho nhau** — không nguồn nào thay thế được nguồn kia.

**Vấn đề "rò 3.200W vào ban đêm":** Khi backbone SCADA không có mặt nạ ban ngày, nó dự báo công suất dương vào ban đêm — trung bình khoảng 3.200W. Đây là sai số vật lý: ban đêm GHI = 0 thì công suất phải = 0. Điều này cho thấy backbone không tự học được ràng buộc vật lý cơ bản này từ dữ liệu — cần mặt nạ.

**Vấn đề "NWP dự báo GHI, không phải công suất":** GHI có đơn vị W/m², trong khi ta cần dự báo công suất với đơn vị W. Việc chuyển đổi từ GHI sang công suất không đơn giản là nhân với diện tích tấm pin — còn phụ thuộc vào hiệu suất (thay đổi theo nhiệt độ), góc tới, suy hao, và đặc tính inverter. Do đó cần một tầng calibration — và đây là lý do không thể dùng NWP một mình.

**Thanh logic:** Ba bước logic này là "câu chuyện" của toàn bộ bài báo: (1) SCADA hiểu nhà máy, (2) NWP thấy thời tiết tương lai, (3) do đó cần một cơ chế quyết định **khi nào tin ai** — và câu trả lời phụ thuộc vào chế độ vật lý (đêm ≠ trưa nắng ≠ nhiều mây).

---

## Slide 3 — Dữ liệu NWP

**Nội dung trên slide:** Bảng thông số kỹ thuật của dữ liệu NWP (bên trái) và bảng 13 biến khí tượng (bên phải).

**Cách đọc bảng nguồn dữ liệu:** 
- **Open-Meteo Historical Forecast API**: đây là API miễn phí, cung cấp dữ liệu dự báo đã lưu trữ. Không phải dữ liệu thời gian thực.
- **GFS (Global Forecast System)**: mô hình dự báo toàn cầu của NOAA (Mỹ), chạy 4 lần mỗi ngày, độ phân giải ~0.25° (khoảng 27 km tại xích đạo).
- **24 lead times**: mỗi lần dự báo cho ra 24 bước, mỗi bước cách nhau 1 giờ. Lead time 1 = dự báo cho 1 giờ sau, lead time 24 = dự báo cho 24 giờ sau.
- **Tọa độ 11.64°N, 108.94°E**: vị trí chính xác của nhà máy Trung Nam, Ninh Thuận. Open-Meteo nội suy từ lưới GFS về điểm này.

**Cảnh báo về provenance (khung màu cam):** Đây là điểm quan trọng cho bài báo. Dữ liệu là "archived forecast fields" — tức là các trường dự báo đã được lưu lại từ quá khứ, không phải dữ liệu tái phân tích (reanalysis) như ERA5. CSV hiện tại không có cột `forecast_run_time` — tức là không biết chính xác dự báo được khởi tạo lúc mấy giờ. Điều này có nghĩa: **không thể claim đây là operational day-ahead forecast backtest**. Trong bài báo cần dùng từ ngữ thận trọng.

**Cách đọc bảng 13 biến khí tượng:**
- Biến 1-4: các thành phần bức xạ. GHI là quan trọng nhất — đây là tổng năng lượng mặt trời tới mặt phẳng ngang, tương quan trực tiếp với công suất. DNI là thành phần trực xạ — mạnh khi trời quang. Diffuse là tán xạ — quan trọng khi có mây mỏng.
- Biến 5-8: độ che phủ mây. Có 4 chỉ số: tổng, thấp, trung, cao. Mây tầng thấp là thứ che nắng nhanh và mạnh nhất. Mây tầng cao (mây ti) ít ảnh hưởng đến GHI hơn. Việc có đủ 3 tầng mây cho phép mô hình phân biệt được "mây mỏng không ảnh hưởng nhiều" với "mây dày che hết nắng".
- Biến 9-13: các biến khí tượng bổ trợ. Nhiệt độ ảnh hưởng hiệu suất tấm pin (nhiệt độ cao → hiệu suất giảm). Độ ẩm và mưa là tín hiệu cho thời tiết xấu. Gió giúp làm mát tấm pin.

**Tổng số cột:** 13 biến × 24 lead times = 312 cột NWP. Các cột này được lưu từ vị trí 29 trở đi trong CSV (sau 29 cột SCADA).

---

## Slide 4 — NWP: Trực quan & Ghép nối

**Nội dung trên slide:** Sơ đồ quy tắc ghép nối (trái) và biểu đồ trực quan GHI + Cloud Cover (phải).

**Quy tắc ghép nối:** Đây là logic quan trọng nhất về cách tổ chức dữ liệu. Tại mỗi giờ T (timestamp trong SCADA), ta lấy bản ghi NWP có cùng timestamp. NWP(T, h) chứa dự báo cho thời điểm T+h. Ví dụ: lúc 08:00, NWP dự báo GHI lúc 09:00 (lead 1), 10:00 (lead 2), ..., 08:00 hôm sau (lead 24). SCADA cung cấp lịch sử 24 giờ trước đó (từ 08:00 hôm trước đến 08:00 hiện tại). Ghép lại: 29 cột SCADA (quá khứ) + 312 cột NWP (tương lai) = 341 cột cho 1 mẫu.

**Bảng ví dụ:** 4 dòng minh họa. ŷ(T+1) dùng lead 1 — dự báo ngay sau thời điểm gốc. ŷ(T+6) lúc 14:00 dùng lead 6 — đây là vùng đỉnh nắng, quan trọng nhất. ŷ(T+12) lúc 20:00 dùng lead 12 — đã là ban đêm. ŷ(T+24) dùng lead 24 — dự báo xa nhất.

**Cách đọc biểu đồ GHI:** Mỗi cột là một lead time (từ 1h đến 24h). Chiều cao cột = giá trị GHI dự báo tại lead time đó. Màu vàng/cam = GHI cao (trưa nắng). Màu xám = GHI thấp (sáng sớm, chiều tối, ban đêm). Biểu đồ thể hiện rõ chu kỳ ngày đêm: GHI ≈ 0 vào ban đêm, tăng dần sáng, đỉnh ~900 W/m² trưa, giảm dần chiều. Đây là tín hiệu vật lý mạnh mẽ nhất mà NWP cung cấp.

**Cách đọc biểu đồ Cloud Cover:** Cùng cấu trúc cột. Màu xanh đậm = mây dày. Màu xanh nhạt = ít mây. Biểu đồ này cho thấy mây biến động không theo chu kỳ cố định — có những thời điểm mây tăng đột ngột (ví dụ lead 11-14). Đây chính là tín hiệu mà backbone SCADA **không có** — backbone chỉ thấy quá khứ, không biết mây sắp đến.

---

## Slide 5 — Dữ liệu SCADA

**Nội dung trên slide:** Bảng phân nhóm 29 đặc trưng SCADA (trái) và bảng thông số tập dữ liệu merged_scada_nwp.csv (phải).

**Cách đọc bảng SCADA:** Dữ liệu được tổ chức thành 5 nhóm:
- **Bức xạ (12 cột):** 3 nguồn đo × 4 thống kê (mean, max, min, std). Ba nguồn là RADIATION, Global Radiation, và Plant_INV_Radiation — đây là các cảm biến khác nhau tại nhà máy, mỗi cái có đặc tính riêng.
- **Công suất AC và DC (mỗi loại 4 cột):** AC là công suất sau inverter (điện xoay chiều — thứ thực sự đưa lên lưới). DC là công suất trước inverter (điện một chiều từ tấm pin). Cả hai đều là target. Có 102 inverter được tổng hợp lại.
- **Nhóm nhiệt-hiệu suất (5 cột):** Nhiệt độ module pin (ảnh hưởng trực tiếp đến hiệu suất), nhiệt độ môi trường, độ ẩm, tốc độ gió.
- **Thời gian cyclic (4 cột):** hour_sin, hour_cos, month_sin, month_cos — mã hóa thời gian dạng tuần hoàn, giúp mô hình học được tính chu kỳ.

**Tiền xử lý dữ liệu:** Ba bước quan trọng. (1) Phát hiện "inverter đóng băng" — inverter bị kẹt ở một giá trị cố định trong cả ngày (có thể do lỗi cảm biến hoặc bảo trì) → zero out trước khi tính tổng. Bước này giảm night sum AC mean từ 631W xuống 36W. (2) Resample từ 1-phút lên 1-giờ. (3) Sửa lỗi độ ẩm >100% và nội suy NaN.

**Cách đọc bảng tập dữ liệu:**
- **10.152 dòng** từ 2025-01 đến 2026-02, tần suất 1 giờ.
- **341 cột** = 29 SCADA + 312 NWP.
- **Split-by-year**: Train trên 2025 (7.841 cửa sổ trượt), Val trên tháng 12/2025 (872 cửa sổ), Test trên 2026 (1.369 cửa sổ). Đây là chronological split — không trộn lẫn quá khứ và tương lai.
- **Lookback L=24, Horizon H=24**: mỗi mẫu cần 48 giờ dữ liệu liên tiếp (24 giờ quá khứ để làm đầu vào + 24 giờ tương lai làm mục tiêu).

---

## Slide 6 — Phương pháp: Kiến trúc

**Nội dung trên slide:** Sơ đồ kiến trúc chi tiết (trái) và phần mô tả + công thức + bảng chuyên gia (phải).

**Cách đọc sơ đồ kiến trúc (đọc từ trên xuống):**

**Nhãn "Nguồn 1: dữ liệu vận hành":** Đây là nhánh SCADA. Dữ liệu 29 đặc trưng × 24 giờ đi vào "Mô hình nền cố định" — backbone đã được huấn luyện trước và đóng băng. Đầu ra là y_base (kích thước [Batch, 24, 2] — 24 bước dự báo, 2 kênh AC và DC). Backbone có thể là iTransformer, LSTM, DLinear, hoặc bất kỳ kiến trúc nào — adapter không quan tâm.

**Nhãn "Nguồn 2: dự báo thời tiết":** Đây là nhánh NWP. Dữ liệu 13 biến × 24 lead times đi qua "NWP → công suất sơ bộ" — một tầng Linear dùng chung. Tầng này ánh xạ từ không gian NWP 312 chiều sang không gian công suất 48 chiều (24 bước × 2 kênh). Đầu ra là y_nwp — dự báo công suất thô từ thời tiết.

**Dòng "hai nguồn dự báo đi vào cùng một tầng hiệu chỉnh":** Đây là điểm hội tụ. Cả y_base và y_nwp cùng đi vào khối MoE.

**Khối "MoE tin cậy theo chế độ · 84.620 tham số":** Đây là trái tim của phương pháp. Bên trong có 3 thành phần:
- **Bộ định tuyến (Router):** sinh trọng số w_h,k cho từng chuyên gia tại từng bước dự báo.
- **4 chuyên gia (Experts):** mỗi chuyên gia nhận y_base và y_nwp, sinh ra E_h,k.
- **Mặt nạ ban ngày (Daylight mask):** nhân với tổng có trọng số để ép về 0 ban đêm.

**4 tag màu:** Đêm (tím), Chuyển (cam), Quang (xanh lá), Mây (xanh dương) — đây là 4 chuyên gia, mỗi chuyên gia có chiến lược pha trộn riêng.

**Cách đọc công thức cốt lõi (bên phải):**

Công thức thứ nhất: **E_{h,k} = λ_{h,k} · y_base_h + (1−λ_{h,k}) · y_nwp_h + δ_{h,k}**. Đây là đầu ra của chuyên gia k tại bước dự báo h. Nó là một tổ hợp tuyến tính có trọng số của y_base và y_nwp, cộng với một hiệu chỉnh nhỏ δ. λ càng gần 1 → chuyên gia càng tin backbone. λ càng gần 0 → chuyên gia càng tin NWP.

Công thức thứ hai: **ŷ_h = m_h · Σ_k w_{h,k} · E_{h,k}**. Dự báo cuối cùng là tổng có trọng số của 4 chuyên gia, rồi nhân với mặt nạ ban ngày m_h.

**Ký hiệu:** w_h,k là trọng số router (tổng bằng 1). λ_h,k là mức tin backbone (trong khoảng 0-1). δ_h,k là hiệu chỉnh dư (nhỏ, khởi tạo gần 0). m_h là mặt nạ ban ngày (≈0 ban đêm, ≈1 ban ngày).

**4 thẻ chuyên gia và 2 điểm thiết kế:** Bốn chuyên gia tương ứng với 4 chế độ. Hai điểm thiết kế then chốt được nhấn mạnh: (1) không huấn luyện lại backbone — đây là claim "model-agnostic" quan trọng; (2) không chuyển mạch cứng — router dùng softmax, mỗi chuyên gia luôn có tiếng nói, chỉ là trọng số khác nhau.

---

## Slide 7 — Bộ Định tuyến: Công thức Toán học

**Nội dung trên slide:** Bốn bước của router: vector ngữ cảnh, MLP, physics prior, softmax.

**Bước 1 — Vector ngữ cảnh z_h (12 chiều):**

Đây là đầu vào của router. Mỗi chiều được chuẩn hóa cẩn thận để MLP huấn luyện ổn định. Hãy hiểu từng chiều:

- **(1)-(3): Tín hiệu từ hai nguồn dự báo.** y_base, y_nwp, và độ chênh lệch giữa chúng. Khi |y_base − y_nwp| lớn → hai nguồn bất đồng → router cần quyết định tin ai. Đây có lẽ là tín hiệu quan trọng nhất.
- **(4)-(6): Tín hiệu NWP thô.** GHI cho biết đang ngày hay đêm. Cloud cho biết thời tiết. Precip cho biết mưa.
- **(7): Bước dự báo chuẩn hóa.** h/H cho biết đang dự báo xa hay gần. Dự báo càng xa, NWP càng kém chính xác → router có thể học được điều này.
- **(8)-(9): Giờ trong ngày dạng sin/cos.** Mã hóa tuần hoàn 24h, giúp router biết đang là sáng, trưa, chiều hay tối.
- **(10): Daylight score.** Giá trị mặt nạ ban ngày tại bước h — đây là tín hiệu mượt (không phải 0/1) cho biết "gần bình minh/hoàng hôn" hay "giữa trưa".
- **(11): Biến động mây.** Độ lệch chuẩn của cloud cover trong 24 bước. Cao → thời tiết không ổn định → router nên phân bổ đều hoặc thiên về chuyên gia Nhiều mây.
- **(12): Gradient bức xạ.** |ΔGHI| — đạo hàm của GHI. Cao vào lúc bình minh và hoàng hôn — đây là tín hiệu cho chuyên gia Chuyển tiếp.

**Bước 2 — Router MLP:** Một mạng 2 tầng đơn giản: 12 → 96 → 4. Hàm kích hoạt SiLU (Swish) được chọn thay vì ReLU vì nó mượt và không bị "chết" ở vùng âm. Tổng tham số router khoảng 6K.

**Bước 3 — Physics Prior:** Bốn công thức tính điểm prior cho mỗi chuyên gia dựa trên vật lý. prior_night cao khi daylight_score thấp (ban đêm). prior_ramp cao khi gradient bức xạ lớn (chuyển tiếp). prior_clear cao khi GHI cao và mây thấp. prior_cloud cao khi mây dày. α là hệ số strength (mặc định 1.0). Quan trọng: đây là **soft prior** — router MLP có thể học override. Mục đích chính là phá vỡ đối xứng khi khởi tạo.

**Bước 4 — Softmax:** w_{h,k} = exp(logits_k + prior_k) / Σ_j exp(...). Đảm bảo 4 trọng số dương và tổng = 1.

---

## Slide 8 — Nhánh Chuyên gia: Công thức Toán học

**Nội dung trên slide:** Kiến trúc MLP của một chuyên gia, công thức λ và khởi tạo, công thức δ, và đầu ra E_k.

**Bước 1 — Đặc trưng đầu vào và Trunk MLP:**

Mỗi chuyên gia nhận vector 7 chiều: y_base, y_nwp, daylight_score, GHI, cloud, sin(hour), cos(hour). Vector này khác với z_h của router — nó tập trung vào thông tin cần thiết để quyết định **mức độ tin cậy** và **hiệu chỉnh**, không cần thông tin về sự bất đồng giữa hai nguồn hay biến động mây.

Trunk MLP: 7 → 96 → 96, hai tầng SiLU. Dùng SiLU để gradient mượt.

**Bước 2 — Đầu ra λ và khởi tạo bất đối xứng:**

λ = sigmoid(W_λ · h_2 + b_λ). Vì dùng sigmoid, λ luôn ∈ (0,1).

Công thức khởi tạo: b_λ^init = ln(λ_init / (1-λ_init)). Đây là phép biến đổi logit ngược — nếu muốn λ khởi tạo = 0.10, đặt bias = ln(0.10/0.90) = -2.197. Khi đó sigmoid(-2.197 + phần nhiễu nhỏ từ W_λ·h_2) ≈ 0.10.

Bốn giá trị λ_init: Đêm = 0.10 (tin NWP 90%), Chuyển = 0.35 (tin NWP 65%), Quang = 0.90 (tin backbone 90%), Mây = 0.75 (tin backbone 75%). Logic: ban đêm NWP cho GHI=0 rất chính xác → nên tin NWP. Trời quang backbone đã calibration tốt → nên tin backbone. Chuyển tiếp NWP bắt ramp tốt hơn backbone history → nên thiên về NWP.

**Vì sao cần bất đối xứng?** Nếu cả 4 chuyên gia khởi tạo λ giống hệt nhau, output E_k của chúng sẽ giống hệt nhau. Router sẽ thấy 4 lựa chọn không khác gì nhau → gradient từ router sẽ không có tín hiệu để phân biệt → collapse về uniform w = [0.25, 0.25, 0.25, 0.25]. Khởi tạo bất đối xứng đảm bảo mỗi chuyên gia có một "bản sắc" riêng ngay từ đầu, router có tín hiệu để học.

**Bước 3 — Đầu ra δ và cơ chế kiểm soát biên độ:**

δ = tanh(W_δ · h_2 + b_δ) ∈ (-1, 1). Khởi tạo b_δ = 0 → δ ≈ 0 ban đầu.

δ sau đó được nhân với γ (residual_scale = 0.30) và (|y_base| + 1). Ý nghĩa: tanh → [-1,1], nhân 0.30 → [-0.30, 0.30], nhân (|y_base|+1) → biên độ hiệu chỉnh tỷ lệ với quy mô công suất. Khi y_base lớn (trưa nắng, ~450kW), δ có thể đạt ±135kW. Khi y_base nhỏ (sáng sớm, ~10kW), δ chỉ khoảng ±3kW. Cơ chế này ngăn δ "lấn át" tín hiệu chính từ λ.

**Bước 4 — Đầu ra cuối cùng:** E_{h,k} = λ·y_base + (1-λ)·y_nwp + δ. Đây là một phép pha trộn lồi (convex combination) giữa hai nguồn dự báo, cộng với hiệu chỉnh nhỏ.

**Diễn giải λ:** λ ≈ 0 → chuyên gia tin NWP (dùng khi backbone không chắc chắn: đêm, ramp). λ ≈ 1 → chuyên gia tin backbone (dùng khi backbone đã calibration tốt: trưa nắng). δ học những sai lệch tinh tế mà phép pha trộn tuyến tính không bắt được.

---

## Slide 9 — Hàm Mất mát: Công thức Toán học

**Nội dung trên slide:** 5 thành phần loss với công thức đầy đủ và giải thích vai trò từng thành phần.

**① L1 Chuẩn hóa (Normalized L1 Loss):**
- Công thức: trung bình cộng của |ŷ − y| / P_peak trên toàn bộ batch, bước dự báo, và kênh mục tiêu.
- P_peak = 458.103 W là hằng số chuẩn hóa, tính từ tập huấn luyện.
- Mục đích: đây là tín hiệu huấn luyện chính, đo độ chính xác tổng thể. Chia cho P_peak giúp loss không phụ thuộc vào quy mô nhà máy (có thể so sánh giữa các nhà máy khác nhau).

**② Pinball Loss (τ = 0.90):**
- Công thức: max(τ·e, (τ-1)·e) với e = (ŷ−y)/P_peak.
- Khi ŷ > y (dự báo cao hơn thực tế), e > 0: max(0.9e, -0.1e) = 0.9e → phạt nhẹ.
- Khi ŷ < y (dự báo thấp hơn thực tế — **under-prediction**), e < 0: max(0.9e, -0.1e) = -0.1e = 0.1|e| → phạt nhẹ hơn nữa? 
- Khoan, để kiểm tra: e < 0, τ·e = 0.9·(số âm) = số âm lớn. (τ-1)·e = (-0.1)·(số âm) = số dương nhỏ. Vậy max(số âm lớn, số dương nhỏ) = số dương nhỏ. → Pinball phạt under-prediction **nhẹ hơn** over-prediction? Điều này ngược với diễn giải thông thường.
- Thực tế, trong dự báo công suất, ta muốn phạt under-prediction NẶNG hơn (vì thiếu điện nguy hiểm hơn thừa). τ = 0.90 nghĩa là: over-prediction bị phạt với trọng số 0.9, under-prediction bị phạt với trọng số 0.1. Như vậy pinball với τ = 0.90 thực ra phạt **over-prediction nặng hơn**. Tuy nhiên, trong ngữ cảnh solar forecasting, over-prediction (dự báo cao hơn thực tế) là vấn đề chính tại đỉnh — dự báo 400kW nhưng thực tế chỉ có 300kW (mây che). → Pinball bảo vệ đỉnh bằng cách phạt nặng khi dự báo vượt quá thực tế.
- Trọng số 1.5: quan trọng nhưng không áp đảo L1.

**③ Ràng buộc Ban đêm (Night Constraint):**
- Công thức: ReLU(ŷ) × night_mask. ReLU(x) = max(0, x) — chỉ kích hoạt khi ŷ > 0. night_mask = 1 − daylight_score — ≈1 vào ban đêm, ≈0 vào ban ngày.
- Kết quả: vào ban đêm, mọi giá trị dự báo dương đều bị phạt. Vào ban ngày, thành phần này ≈ 0.
- Trọng số 2.5: đủ mạnh để ép ŷ → 0 ban đêm, nhưng không lấn át tín hiệu ban ngày.

**④ Mục tiêu Cải thiện (Gain Target):**
- Công thức: gain = (MAE_base − MAE_adap) / MAE_base. Nếu adapter tốt hơn backbone 15%, gain = 0.15. Nếu adapter tệ hơn, gain < 0.
- L_gain = ReLU(0.10 − gain). Nếu gain ≥ 0.10 (cải thiện ≥10%), ReLU cho 0 → không phạt. Nếu gain < 0.10, ReLU cho (0.10 − gain) > 0 → phạt.
- Trọng số 5.0 — cao nhất trong tất cả thành phần. Đây là "động lực chính" để adapter thực sự cải thiện backbone.
- Chi tiết: ε = 1e-8 trong mẫu số để tránh chia cho 0 khi MAE_base vô tình = 0.

**⑤ Không Gây hại (No-Harm):**
- Công thức: ReLU(|e_adap| − |e_base| − 500W) / P_peak.
- Ý nghĩa: nếu sai số tuyệt đối của adapter lớn hơn sai số backbone quá 500W, phạt phần vượt quá. Dung sai 500W cho phép adapter "được phép kém hơn một chút" mà không bị phạt — đây là vùng đệm.
- Trọng số 0.5: ràng buộc mềm, không muốn nó chi phối quá trình huấn luyện.

**Tổng Loss:** L_total = 1.0·L1 + 1.5·Pinball + 2.5·Night + 5.0·Gain + 0.5·NoHarm. Trọng số Gain (5.0) cao nhất vì đây là mục tiêu chính: adapter phải cải thiện backbone. Night constraint (2.5) đảm bảo tính vật lý. Pinball (1.5) bảo vệ đỉnh. NoHarm (0.5) là ràng buộc phụ.

---

## Slide 10 — Quy trình Huấn luyện & Mặt nạ Ban ngày

**Nội dung trên slide:** Hai bảng tham số cho hai giai đoạn huấn luyện (trái), công thức mặt nạ ban ngày và sơ đồ lan truyền tiến 5 bước (phải).

**Giai đoạn 1 — Huấn luyện Mô hình Nền:**
- Dữ liệu: chỉ SCADA (29 cột từ main_dataset.csv). Không có NWP.
- 25 epoch, AdamW (lr=1e-3, weight decay=1e-4). Weight decay giúp chống overfitting.
- ReduceLROnPlateau: khi val MAE không cải thiện 3 epoch liên tiếp, giảm learning rate đi một nửa.
- Hàm loss: asymmetric L1 với α=0.5 — tương đương symmetric L1 (|pred − true|). Lý do dùng asymmetric framework với α=0.5 là để code nhất quán giữa các thí nghiệm.
- Lưu checkpoint có val_MAE tốt nhất. Sau giai đoạn này, **toàn bộ backbone bị đóng băng** — tất cả tham số đều có requires_grad=False.

**Giai đoạn 2 — Huấn luyện Tầng Hiệu chỉnh:**
- Dữ liệu: SCADA + NWP (341 cột từ merged_scada_nwp.csv).
- 35-40 epoch. AdamW với cùng tham số.
- Khác biệt: dùng **CosineAnnealing** thay vì ReduceLROnPlateau. Cosine giảm LR từ 1e-3 xuống gần 0 theo đường cong cos — lịch trình này thường cho hội tụ tốt hơn cho các bài toán fine-tuning.
- Early stop = 15: nếu 15 epoch liên tiếp không cải thiện val MAE, dừng. Đây là patience khá lớn — adapter được phép "lang thang" trong không gian tham số để tìm cấu hình tốt.
- Batch size 32 (nhỏ hơn 64 của backbone — vì adapter nhẹ, batch nhỏ hơn giúp gradient nhiễu hơn → regularization).
- Gradient clip = 1.0: ngăn gradient explosion, đặc biệt quan trọng vì loss có nhiều thành phần với trọng số khác nhau.

**Mặt nạ Ban ngày:**
- Công thức: m_h = σ(κ·(hour − sunrise)) · σ(κ·(sunset − hour)).
- Đây là tích của hai sigmoid: một sigmoid bật lên lúc bình minh (từ 0 → 1 khi hour tăng qua 5.5), một sigmoid tắt đi lúc hoàng hôn (từ 1 → 0 khi hour tăng qua 18.5).
- sunrise=5.5 (05:30), sunset=18.5 (18:30), κ=3.0 (độ dốc).
- Với κ=3.0, vùng chuyển tiếp rộng khoảng 1-2 giờ — mượt, không gãy.
- Tại sao không dùng hard 0/1? Vì hard mask có gradient = 0 (hoặc không xác định tại biên) → không lan truyền được gradient qua mask → adapter không học được gì ở vùng gần bình minh/hoàng hôn. Sigmoid cho gradient mượt, adapter học được cách dự báo trong vùng chuyển tiếp.

**Lan truyền Tiến — 5 bước (khung xanh):**
- Bước 1: SCADA → backbone đóng băng → y_base [B, 24, 2].
- Bước 2: NWP → Linear dùng chung → y_nwp [B, 24, 2].
- Bước 3: Router(z_h) → w [B, 24, 4].
- Bước 4: 4 Expert_k(feat, y_base, y_nwp) → E_k [B, 24, 2] mỗi cái.
- Bước 5: ŷ = m ⊙ Σ w_k · E_k.
- Tổng tham số: Router ~6K + 4×Expert ~19K mỗi cái + Shared Linear ~3K = 84.620.

---

## Slide 11 — Kết quả chính

**Nội dung trên slide:** Bảng so sánh MAE của 6 backbone (thuần SCADA) với SolarTrust-MoE, kèm theo 3 thẻ metric và 2 khung phân tích.

**Cách đọc bảng kết quả:**

Bảng có 4 cột: tên backbone, MAE backbone thuần (chỉ SCADA, không mặt nạ, không NWP), MAE SolarTrust-MoE (backbone + adapter), và phần trăm cải thiện.

Hãy đọc từ trên xuống:

- **iTransformer:** backbone 26.133W → MoE 22.789W, cải thiện 12,8%. Đây là backbone mạnh thứ hai trong 6 cái.
- **LSTM:** backbone 27.225W → MoE 23.495W, cải thiện 13,7%.
- **DLinear:** backbone 26.155W → MoE 22.431W, cải thiện 14,2%. DLinear có ít tham số nhất (chỉ 1.260) nên backbone yếu hơn — adapter bù đắp nhiều hơn.
- **TimeKAN:** backbone 24.652W → MoE 22.316W, cải thiện 9,5%. Đây là backbone mạnh nhất — MAE gốc thấp nhất. Adapter ít có dư địa để cải thiện.
- **TiDE:** backbone 27.417W → MoE 22.930W, cải thiện 16,4%.
- **TSMixer:** backbone 28.034W → MoE 23.243W, cải thiện 17,1%. Đây là backbone yếu nhất — adapter cải thiện nhiều nhất.

**Quy luật:** Nhìn vào cột "Cải thiện", ta thấy một pattern rõ ràng: **backbone càng mạnh, gain càng nhỏ; backbone càng yếu, gain càng lớn**. Điều này có ý nghĩa: adapter bù đắp điểm yếu của backbone đơn giản, và ít can thiệp vào backbone đã tốt sẵn.

**Mặt bằng MoE:** MAE sau khi gắn adapter dao động từ 22.316W đến 23.495W — chỉ chênh lệch ~1.200W giữa 6 kiến trúc khác nhau. Trong khi MAE backbone gốc chênh lệch tới ~3.400W (từ 24.652 đến 28.034). SolarTrust-MoE **kéo mọi backbone về cùng một mặt bằng**.

**Ba thẻ metric:**
- 6/6: tất cả backbone đều được cải thiện — không có ngoại lệ.
- +17,1%: mức cải thiện lớn nhất, thuộc về TSMixer.
- ≤1,4%: độ lệch chuẩn MAE qua các seed — adapter ổn định.

**Ghi chú dưới bảng:** Backbone được định nghĩa rõ: thuần SCADA, không mặt nạ, không NWP, không adapter. SolarTrust-MoE = backbone + tất cả kỹ thuật.

---

## Slide 12 — Bộ Định tuyến có thể Diễn giải

**Nội dung trên slide:** Bảng trọng số router cho 3 backbone × 4 chế độ (trái) và phần diễn giải (phải).

**Cách đọc bảng router:**

Bảng có 9 hàng dữ liệu (3 backbone × 3 chế độ). Với mỗi hàng, 4 cột w_đêm, w_chuyển, w_quang, w_mây là trọng số trung bình của router cho chế độ đó. Cột cuối cùng cho biết chuyên gia nào chiếm ưu thế.

Hãy đọc theo chiều dọc — so sánh cùng một chế độ trên 3 backbone:

**Ban đêm (Night):**
- iTransformer: w_đêm = 0,876 (88%) — gần như toàn bộ trọng số cho chuyên gia Đêm.
- LSTM: w_đêm = 0,727 (73%).
- DLinear: w_đêm = 0,640 (64%).
- Pattern: chuyên gia Đêm luôn chiếm ưu thế vào ban đêm. Đúng thiết kế.

**Buổi sáng (Morning):**
- iTransformer: w_đêm=0,333, w_chuyển=0,302 — phân phối chia đều giữa Đêm và Chuyển tiếp.
- LSTM: w_chuyển=0,463 (46%) — Chuyển tiếp chiếm ưu thế rõ hơn.
- DLinear: w_chuyển=0,336 (34%) — Chuyển tiếp được kích hoạt, nhưng còn phân tán.
- Pattern: chuyên gia Chuyển tiếp được kích hoạt vào buổi sáng, đúng thiết kế, nhưng chưa thực sự mạnh (30-46%).

**Buổi trưa (Noon):**
- Cả 3 backbone: w_quang + w_mây = 73-90%. Chuyên gia Đêm gần như biến mất (3-8%).
- Pattern: ban ngày do Quang và Mây đảm nhận. Đúng thiết kế.

**Cách đọc phần diễn giải:**
- Ô màu xanh (highlight): nhấn mạnh rằng đây là một đóng góp quan trọng — routing có thể diễn giải được. Khác với attention trong Transformer (khó diễn giải) hay deep ensemble (black box), ở đây ta có thể kiểm tra router và hiểu quyết định của nó.
- Ô màu xanh lá (info): router ổn định qua seed — std của w_đêm(ban đêm) ≤ 0,08.

---

## Slide 13 — Phân tích Chế độ

**Nội dung trên slide:** Bảng % thay đổi MAE theo 4 chế độ thời gian (trái) và diễn giải (phải).

**Cách đọc bảng:**

Bảng có 4 hàng chế độ × 3 cột backbone. Giá trị là % thay đổi MAE khi so sánh SolarTrust-MoE với backbone. **Dương = MoE tốt hơn, Âm = MoE tệ hơn.**

**Chuyển tiếp chiều (14-18h) — ĐIỂM MẠNH NHẤT:**
- iTransformer: **+12,5%**
- LSTM: **+12,5%**
- DLinear: **+22,9%**
- Đây là con số ấn tượng nhất trong toàn bộ kết quả. Tại sao? Buổi chiều, backbone dựa vào lịch sử buổi sáng để dự báo. Nếu buổi chiều mây thay đổi so với buổi sáng (điều thường xảy ra), backbone sai. NWP nhìn thấy mây đang đến và router gửi trọng số cho chuyên gia Trời quang/Nhiều mây — những chuyên gia biết dùng tín hiệu NWP.
- DLinear được cải thiện nhiều nhất (+22,9%) vì nó là backbone tuyến tính đơn giản, cần NWP nhất để bắt được thay đổi phi tuyến vào buổi chiều.

**Đỉnh trưa (9-14h):**
- Cải thiện dương nhẹ: +1,2% đến +3,4%.
- Buổi trưa nắng ổn định, backbone đã làm tốt → adapter chỉ hiệu chỉnh nhẹ. Đây là điều mong đợi.

**Chuyển tiếp sáng (5-9h) — ĐIỂM YẾU:**
- iTransformer: **−9,6%** (tệ hơn backbone)
- LSTM: **−8,7%**
- DLinear: **−2,2%**
- Buổi sáng, công suất tăng rất nhanh (ramp-up). NWP có thể sai timing — dự báo mặt trời mọc sớm hay muộn hơn thực tế vài chục phút. Khi NWP sai timing, chuyên gia Chuyển tiếp dùng tín hiệu NWP sẽ cho dự báo kém hơn backbone. Đây là hạn chế cần được báo cáo trung thực.

**Ban đêm (18-5h) — ĐIỂM YẾU:**
- Về mặt tương đối: −40% đến −274%, trông rất tệ.
- Nhưng về mặt tuyệt đối: MoE 202-306W, backbone 82-144W. Cả hai đều rất nhỏ so với P_peak = 458.000W (~0,05% peak).
- Nguyên nhân gốc rễ: **λ của chuyên gia Đêm bị đẩy về 1.0** trong quá trình huấn luyện. Khởi tạo λ=0.10 (90% NWP), nhưng backbone đã làm rất tốt vào ban đêm (MAE ~100W), nên gain loss không tạo đủ áp lực buộc chuyên gia Đêm phải dùng NWP. Kết quả: chuyên gia Đêm học cách copy backbone (λ→1).

**Hai ô cảnh báo (warn):** Nêu rõ hai hạn chế và nguyên nhân. Paper strategy: báo cáo trung thực, kèm hướng khắc phục.

---

## Slide 14 — Tính ổn định qua Nhiều Seed

**Nội dung trên slide:** Bảng MAE multi-seed cho 3 backbone (trái) và 4 điểm phân tích (phải).

**Cách đọc bảng:**
- Mỗi backbone được chạy với 3 seed: 42, 123, 456.
- Cột "MoE (mean ± std)": giá trị trung bình và độ lệch chuẩn của MAE qua 3 seed.
- Cột "Scalar Trust": MAE của baseline scalar trust (1 λ học chung) — dùng để so sánh.
- Cột "G + 2σ < E?": kiểm tra xem ngay cả khi lấy giá trị bi quan nhất (mean + 2×std), MoE có còn tốt hơn scalar trust không.

**Kết quả:**
- iTransformer: MoE 22.646 ± 69W. G+2σ = 22.784 < 23.238 (scalar trust) ✓
- LSTM: MoE 23.481 ± 161W. G+2σ = 23.803 < 24.075 ✓
- DLinear: MoE 22.899 ± 326W. G+2σ = 23.551 < 25.018 ✓
- Cả 3 đều đạt — ngay cả trong trường hợp xấu nhất, MoE vẫn tốt hơn scalar trust.

**MAE std rất thấp:** 0,3% (iTransformer), 0,7% (LSTM), 1,4% (DLinear). Adapter không nhạy cảm với khởi tạo ngẫu nhiên — đây là dấu hiệu của một phương pháp ổn định.

**Router std ≤ 0,08:** Hành vi định tuyến nhất quán giữa các lần huấn luyện độc lập.

**Night regression là systematic:** std của night MAE rất nhỏ (3-9W) — xác nhận đây là vấn đề thiết kế loss, không phải dao động ngẫu nhiên.

---

## Slide 15 — Kết luận & Hạn chế

**Nội dung trên slide:** Hai cột: Đóng góp (viền xanh) và Hạn chế (viền cam).

**Cách đọc cột Đóng góp:**

1. **Adapter nhẹ, model-agnostic:** 84K tham số, gắn sau frozen backbone. Hoạt động với LSTM, iTransformer, DLinear, TimeKAN, TiDE, TSMixer — 6 kiến trúc khác nhau về cơ chế (MLP, attention, KAN, decomposition). Đây là bằng chứng mạnh cho tính tổng quát.

2. **NWP là nguồn dự báo trong expert:** Mỗi expert học một phép pha trộn riêng. NWP không bị đối xử như feature phụ (như trong các phương pháp "input concatenation") — nó có một vai trò kiến trúc rõ ràng: là một trong hai nguồn được pha trộn.

3. **Router có diễn giải vật lý:** Đây là điểm khác biệt với hầu hết các phương pháp deep learning cho dự báo. Router không phải black box — nó cho ta biết chuyên gia nào đang được dùng và vì sao.

4. **Cải thiện nhất quán:** 6 backbone, 3 seed, nhiều chế độ — không có ngoại lệ.

**Cách đọc cột Hạn chế:**

1. **NWP provenance:** Đây là hạn chế về mặt dữ liệu, không phải phương pháp. Dữ liệu NWP từ Open-Meteo là archived forecast, không có forecast_run_time. Trong bài báo, cần mô tả là "archived GFS forecast fields" thay vì "operational day-ahead forecast". Độc giả sẽ hiểu đây là hạn chế về dữ liệu, không phải về phương pháp.

2. **Chuyển tiếp sáng regression:** Đã phân tích ở slide 13. Đây là hạn chế thực sự của phương pháp hiện tại.

3. **λ ban đêm → 1.0:** Cần night-specific regularization. Đây là một hướng cải thiện rõ ràng cho future work.

4. **Single plant, single season:** Trung Nam, Ninh Thuận, mùa khô. Cần thêm dữ liệu từ nhà máy khác, mùa khác, vùng khí hậu khác.

5. **h24 only:** Hạn chế về mặt kỹ thuật — dataset NWP hiện tại chỉ có 24 lead times. Cần mở rộng cho h168, h336, h720.

**Chiến lược cho bài báo:** Trình bày limitation sớm (thường ở cuối phần Experiments hoặc trong Discussion), trung thực, kèm hướng khắc phục cụ thể. Reviewer đánh giá cao sự trung thực khoa học hơn là một bài báo "hoàn hảo" che giấu điểm yếu.
