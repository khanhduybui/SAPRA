# SAPRA Presentation Script — Kịch bản thuyết trình hội thảo (~18 phút)

## Slide 1 — Intro (5 giây)
- *(Im lặng, để khán giả nhìn)*

---

## Slide 2 — Title (10 giây)
> "Xin chào các thầy cô và các bạn. Em là Bùi Khánh Duy, đến từ khoa Toán Tin, Đại học Bách Khoa Hà Nội. Hôm nay em xin trình bày về SAPRA — một tầng hiệu chỉnh hậu nghiệm nhẹ cho bài toán dự báo công suất điện mặt trời có sử dụng NWP."

---

## Slide 3 — Contents (10 giây)
> "Bài trình bày của em gồm 5 phần. Đầu tiên là động lực nghiên cứu — tại sao backbone thuần SCADA mắc lỗi hệ thống. Sau đó là dữ liệu, phương pháp SAPRA, kết quả thực nghiệm trên 6 backbone và 5 horizon, và cuối cùng là kết luận và hướng phát triển."

---

## Slide 4 — Section: MOTIVATION & APPROACH (3 giây, tự động chuyển)

---

## Slide 5 — Three Systemic Errors of SCADA-Only Backbones (2 phút)
**Dẫn vào:**
> "Trước hết em xin nói về vấn đề. Các backbone time-series như LSTM, Transformer, DLinear học rất tốt các đặc trưng riêng của nhà máy từ dữ liệu SCADA. Nhưng chúng mắc phải 3 lỗi có tính cấu trúc mà không thể khắc phục chỉ bằng cách thêm dữ liệu huấn luyện."

**Chỉ block 1:**
> "Lỗi thứ nhất — công suất dương ban đêm. Backbone dự báo khoảng 3.200 watt vào ban đêm, trong khi vật lý yêu cầu chính xác bằng 0. Tại sao? Vì hàm loss trung bình không đủ sức ép một sai số vài nghìn watt về 0, khi mà sai số ban ngày lên tới hàng chục nghìn watt."

**Chỉ block 2:**
> "Lỗi thứ hai — đánh giá thấp đỉnh công suất. Đây là hệ quả của việc mô hình không biết trước thời tiết. Tại một giờ nắng mạnh, có ngày trời quang cho 400 kilowatt, có ngày mây chỉ cho 50 kilowatt. Mô hình không phân biệt được ngày nào với ngày nào, nên nó chọn một giá trị an toàn ở giữa để tối thiểu expected loss. Kết quả là backbone luôn dự báo thấp hơn thực tế ở những giờ nắng tốt nhất — đúng vào lúc độ chính xác dự báo có giá trị kinh tế cao nhất."

**Chỉ block 3:**
> "Lỗi thứ ba — mù thông tin thời tiết tương lai. Backbone chỉ thấy quá khứ 24 đến 72 tiếng. Một đám mây sẽ xuất hiện sau 2 tiếng nữa? Không có dấu vết gì trong SCADA. Mô hình ngoại suy từ chu kỳ lịch sử và bị trễ pha."

**Chỉ block 4:**
> "Vậy tại sao không nhồi thẳng NWP vào backbone? Có 3 trở ngại. Một — ô lưới GFS rộng 27 nhân 27 km, trong khi nhà máy chỉ vài km vuông. Hai — NWP dự báo bức xạ W trên mét vuông, còn mình cần công suất W — hai đại lượng khác đơn vị, khác bản chất vật lý. Muốn quy đổi phải học từ dữ liệu, vì mỗi nhà máy có đặc tính chuyển đổi riêng. Ba — mỗi backbone có kiến trúc khác nhau, muốn tích hợp NWP vào phải sửa riêng từng cái, không dùng chung được. SAPRA thì viết một lần, gắn lên mọi backbone."

---

## Slide 6 — SAPRA: Post-Hoc Correction Adapter (1.5 phút)
> "Ý tưởng của bọn em: thay vì nhồi NWP vào backbone, thiết kế một tầng hiệu chỉnh hậu nghiệm nằm bên ngoài backbone."

**Chỉ trái → phải:**
> "Bên trái — cách làm truyền thống: NWP là input của backbone. Phải thiết kế lại kiến trúc, huấn luyện lại toàn bộ, khó so sánh giữa các backbone."

> "Bên phải — SAPRA. Backbone được đóng băng hoàn toàn. NWP đi qua một bộ hiệu chỉnh riêng để ánh xạ sang thang công suất. Adapter chỉ có khoảng 2.900 tham số — nhẹ hơn backbone 84 lần. Hai đường suy luận: Keep path với 0 tham số giữ nguyên đầu ra backbone, và Correct path kích hoạt hiệu chỉnh có NWP dẫn dắt khi cần. Dùng chung cho mọi backbone — bọn em đã test trên 6 kiến trúc."

**Chỉ 3 block dưới:**
> "Ba đóng góp chính. Một — Source-aware: cổng gate cấp ngày và trọng số trust lambda quyết định khi nào và sửa bao nhiêu. Hai — Backbone-agnostic: chỉ cần đầu ra của backbone, không đụng gì bên trong. Ba — Physics-guided: ràng buộc cứng — đêm bằng 0, công suất không âm, loss pinball đánh trọng số đỉnh."

> "Tóm lại: SAPRA bổ trợ chứ không thay thế. Backbone làm tốt việc học đặc trưng nhà máy. Adapter tiêm thông tin thời tiết tương lai vào."

---

## Slide 7 — Section: DATA & PREPROCESSING (3 giây)

---

## Slide 8 — Data: Dual-Window SCADA + NWP (1 phút)
> "Về dữ liệu. Nhà máy Trung Nam, Ninh Thuận — 458 kWp, 102 inverter."

**Chỉ trái:**
> "Bên trái là luồng SCADA — quá khứ. Dữ liệu thô 1 phút được tổng hợp xuống 1 giờ, 29 đặc trưng gồm bức xạ, công suất, khí tượng và thời gian. Khoảng 10 nghìn mẫu từ tháng 1/2025 đến tháng 2/2026."

**Chỉ phải:**
> "Bên phải là luồng NWP — tương lai. GFS qua Open-Meteo, 13 biến: GHI, DNI, mây 4 tầng, nhiệt độ, độ ẩm, gió, mưa. Độ phân giải 1 giờ."

> "Thiết kế cửa sổ kép là mấu chốt: tại thời điểm dự báo t, SCADA cung cấp cửa sổ quá khứ L bước. NWP cung cấp cửa sổ tương lai H bước — thông tin tương lai thực sự, không phải NWP quá khứ nhồi vào làm proxy."

> "Chia dữ liệu: huấn luyện trên năm 2025 theo thứ tự thời gian 90-10, kiểm thử trên tháng 1-2/2026. Không xáo trộn — mô phỏng đúng điều kiện triển khai thực tế."

---

## Slide 9 — Section: SAPRA METHOD (3 giây)

---

## Slide 10 — SAPRA Architecture Overview (1.5 phút)
> "Về kiến trúc SAPRA. Hai nguồn thông tin, ba khối xử lý, mọi quyết định ở cấp ngày."

**Chỉ trái — Feature Extraction:**
> "Khối trích xuất đặc trưng: vector ngữ cảnh ngày z_d 22 chiều — tóm tắt NWP, độ bất đồng giữa hai nguồn, chỉ số chế độ vận hành SCADA, và mã hóa thời gian. Riêng phần điều biến theo giờ m_h có 8 đặc trưng. Ngữ cảnh ngày qua MLP tạo ra h_d."

**Chỉ phải — Decision pipeline:**
> "Từ h_d, ba head tuyến tính sinh ra ba quyết định cấp ngày: cổng g_d — có nên sửa không? Trọng số lambda_d — tin backbone hay NWP hơn? Biên độ A_d — sửa mạnh đến đâu?"

> "Hai chuyên gia: E_keep đơn giản là đầu ra backbone — 0 tham số, luôn có sẵn. E_corr trộn backbone và NWP theo lambda, cộng thêm phần dư delta. Đầu ra cuối cùng là hiệu chỉnh chọn lọc: backbone cộng với gate nhân với hiệu của correct path và backbone. Phép chiếu vật lý áp night mask và ReLU."

> "Một quyết định mỗi ngày cộng với phần dư nhỏ theo giờ — bắt được cả thay đổi chế độ thời tiết chậm lẫn biến động nhanh trong ngày."

---

## Slide 11 — Hourly Residual & Physical Projection (1.5 phút)
> "Cho phép em đi sâu vào hai thành phần then chốt."

**Chỉ trái — Residual:**
> "Tại sao cần phần dư? Lấy một ví dụ cụ thể: backbone dự báo 300 kilowatt, NWP dự báo 350 kilowatt, nhưng thực tế ngoài kia là 420 kilowatt — trời quang, cả hai nguồn cùng đoán thấp. Mọi phép pha trộn giữa 300 và 350 — dù chọn trọng số lambda thế nào — cũng chỉ cho ra kết quả nằm trong khoảng 300 đến 350. Không thể nào chạm tới 420. Muốn thoát ra ngoài khoảng đó, cần một số hạng cộng thêm — không phải pha trộn, mà là cộng thẳng vào. Đó chính là delta_h."

> "Delta_h được tham số hóa bằng gamma nhân biên độ A_d nhân đầu ra tanh của MLP nano nhân thang vật lý s_h. MLP nano cực nhỏ — 8 vào, 16 ẩn, 2 ra, chỉ 194 tham số."

**Chỉ phải — Physics + Loss:**
> "Phép chiếu vật lý: night mask từ 18h đến 6h sáng, ReLU đảm bảo không âm. Đây là ràng buộc cứng — không học."

> "Hàm loss có 4 thành phần. L_forecast là pinball có trọng số đỉnh với tau bằng 0.9 — dự báo thấp bị phạt gấp 9 lần dự báo cao. Các giờ trên 70% công suất đỉnh được nhân trọng số gấp 5. L_keep là trung bình của gate — khuyến khích adapter tôn trọng backbone khi không có lý do rõ ràng để sửa."

> "Delta_h là thành phần quan trọng nhất. Không có nó, correct path chỉ là tổ hợp lồi — không đủ."

---

## Slide 12 — Section: EXPERIMENTAL RESULTS (3 giây)

---

## Slide 13 — Experimental Setup (45 giây)
> "Thiết lập thực nghiệm. 6 backbone — iTransformer, LSTM, DLinear, TSMixer, TimeKAN, NHiTS — bao phủ các họ kiến trúc attention, hồi quy, tuyến tính, MLP, KAN, và phân cấp. 5 horizon từ 24 giờ đến 14 ngày. Huấn luyện hai pha: backbone 25 epoch, sau đó SAPRA 50 epoch với backbone đóng băng. AdamW, cosine annealing, early stop 12, seed cố định 42. Khoảng 2.900 tham số adapter. Chỉ số đánh giá: MAE, Peak MAE tại 10% mẫu cao nhất, phần trăm cải thiện, R bình phương, và Night MAE."

---

## Slide 14 — Main Results (1.5 phút)
> "Đây là bảng tổng hợp kết quả chính, trung bình trên 6 backbone."

**Chỉ từng dòng:**
> "Ở 24 giờ — dự báo 1 ngày — cải thiện 10.6%. Ở 48 giờ — 29%. 72 giờ — 39%. 168 giờ — 7 ngày — 50%. Và 336 giờ — 14 ngày — 60.2%. Mức cải thiện tăng đơn điệu theo horizon."

**Chỉ observations:**
> "Năm quan sát chính. Thứ nhất, MAE gain tăng đơn điệu — giá trị của NWP tăng theo tầm dự báo. Thứ hai, SAPRA MAE thực sự giảm từ 24 xuống 16 kilowatt khi horizon dài hơn, trong khi backbone MAE tăng — bộ hiệu chỉnh khai thác NWP tốt hơn ở tầm xa. Thứ ba, tại H bằng 336, SAPRA hội tụ về dải hẹp 15 đến 17 kilowatt bất kể chất lượng backbone — adapter chuẩn hóa đầu ra. Thứ tư, peak gain 46 đến 75 phần trăm luôn vượt MAE gain. Thứ năm, night MAE chỉ 135 đến 179 watt trên toàn bộ 30 cấu hình — đó là ràng buộc vật lý cứng, không phải học. Gate thích nghi từ 0.74 ở 1 ngày lên 0.91 ở 14 ngày."

---

## Slide 15 — Ablation Study (1 phút)
> "Vậy yếu tố nào tạo nên hiệu quả của SAPRA? Ablation trên LSTM ở H bằng 48."

**Chỉ dòng đỏ:**
> "Bỏ delta_h — phần dư — gây ra thất bại thảm khốc. MAE tăng gấp 3.2 lần, Peak tăng gấp 10.9 lần. Dòng màu đỏ nói lên tất cả: tổ hợp lồi không thể sửa được lỗi cùng chiều."

**Chỉ tiếp:**
> "Chuyển gate từ cấp ngày xuống cấp giờ làm Peak tệ hơn cả backbone — âm 11%. Chế độ thời tiết thay đổi theo ngày, không phải theo giờ. Bỏ lambda học được mất 5% gain. Bộ hiệu chỉnh NWP: chỉ khác 118 watt về MAE tổng, nhưng giảm tới 56% sai số ở phân vị thứ 9 — nơi hiệu ứng phi tuyến GHI sang công suất thể hiện rõ nhất."

---

## Slide 16 — Baseline Comparison (1 phút)
> "Liệu có phải cứ thêm NWP là cải thiện, hay là nhờ cơ chế? Bọn em so sánh 4 phương pháp ở H bằng 48."

**Chỉ từng cột:**
> "NWP-only MLP — không dùng SCADA — làm tệ đi 5 trên 6 backbone. NWP không thể thay thế lịch sử vận hành riêng của nhà máy. Linear Fusion — tổ hợp tuyến tính học được — gây nhiễu nghiêm trọng: tệ hơn 37 đến 121%. Early-Fusion — nhồi NWP vào backbone — cải thiện trung bình 8% nhưng tốn 78 nghìn tham số, gấp 27 lần SAPRA."

**Chỉ cột SAPRA:**
> "SAPRA: trung bình 29% cải thiện với chỉ 2.900 tham số. Cơ chế chọn lọc theo ngày mới là yếu tố quyết định, không phải cứ có NWP là tự động tốt lên."

---

## Slide 17 — Statistical Significance & Error Distribution (45 giây)
> "Những cải thiện này có ý nghĩa thống kê không? Kiểm định Diebold-Mariano trên LSTM H bằng 48: DM-MSE 19, DM-MAE 53, cả hai đều có p nhỏ hơn 10 mũ trừ 4. 33 trên 48 bước dự báo — 69% — đạt ý nghĩa thống kê riêng lẻ."

**Chỉ hình:**
> "Phân bố sai số theo giờ: giờ đỉnh 10h đến 14h giảm 33% MAE. Giờ 6h sáng — ramp sáng — vẫn là thách thức chung. Ban đêm sai số gần như bằng 0."

> "Các cải thiện có ý nghĩa thống kê và tập trung vào những giờ có giá trị vận hành cao nhất."

---

## Slide 18 — Section: CONCLUSION (3 giây)

---

## Slide 19 — Summary & Limitations (1 phút)
> "Tổng kết bốn đóng góp chính."

**Chỉ trái:**
> "Cải thiện nhất quán — 10 đến 60 phần trăm MAE trên 5 horizon, không một trường hợp regression nào trong 30 tổ hợp backbone-horizon. Hiệu quả ở horizon dài — tại 14 ngày, R bình phương đạt 0.96. An toàn — keep path identity ngăn chặn suy giảm, gate tự thích nghi từ 0.74 lên 0.91. Nhẹ — 2.900 tham số, nhẹ hơn backbone 84 lần."

**Chỉ phải:**
> "Bốn hạn chế đồng thời là hướng phát triển. Mới một nhà máy — cần kiểm chứng đa nhà máy. NWP hồi cứu — cần pipeline thời gian thực. Đánh đổi của delta — cần cơ chế gamma thích nghi theo độ tin cậy của NWP. Và trần horizon 336 giờ — cần mở rộng lên 720 giờ với NWP ensemble."

> "Tóm lại: SAPRA cho thấy hiệu chỉnh hậu nghiệm có nhận thức nguồn thông tin là hướng tiếp cận tổng quát, nhẹ, và hiệu quả — không cần đụng vào backbone."

---

## Slide 20 — References (5 giây)
> "Đây là các tài liệu tham khảo chính. Em sẵn sàng trao đổi thêm trong phần Q&A."

---

## Slide 21 — Contact (10 giây)
> "Thông tin liên hệ của em. Rất mong được trao đổi thêm với các thầy cô và các bạn."

---

## Slide 22 — Thank You (5 giây)
> "Em xin cảm ơn các thầy cô và các bạn đã lắng nghe. Em xin nhận câu hỏi ạ."

---

## Phân bổ thời gian

| Phần | Số slide | Thời lượng |
|---|---|---|
| Mở đầu (title + TOC) | 3 | 0.5 phút |
| Động lực & Ý tưởng | 2 | 3.5 phút |
| Dữ liệu | 1 | 1 phút |
| Phương pháp SAPRA | 2 | 3 phút |
| Kết quả thực nghiệm | 5 | 5 phút |
| Kết luận | 1 | 1 phút |
| Section dividers + Ref + Contact | 8 | 1.5 phút |
| **Tổng** | **22** | **~15.5 phút** |
| Q&A dự phòng | — | **~4.5 phút** |

## Lưu ý khi trình bày

- **Giọng điệu:** đều, chậm vừa phải. Với slide nhiều số liệu, cho khán giả 5--10 giây đọc trước khi bắt đầu nói.
- **Chỉ bảng:** luôn đọc con số cụ thể + ý nghĩa. Không đọc từng ô một — chỉ dòng quan trọng.
- **Chỉ hình:** mô tả 1 câu trục x, trục y, rồi vào insight chính.
- **Câu chốt:** kết thúc mỗi phần bằng takeaway trên slide. Dừng 1--2 giây trước khi chuyển slide.
- **Q&A:** nếu có câu hỏi kỹ thuật sâu về kiến trúc, có thể tham khảo lại báo cáo `Report/report.tex` hoặc `SAPRA_ARCHITECTURE.md`.
