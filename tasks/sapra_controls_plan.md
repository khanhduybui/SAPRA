# Kế hoạch: Đối chứng Physics và độ nhạy pinball cho SAPRA

## Mục tiêu

Bổ sung phép so sánh công bằng giữa backbone thô, backbone sau phép chiếu vật lý và SAPRA; đồng thời đánh giá độ nhạy của SAPRA khi đổi pinball quantile từ $\tau=0.90$ sang $\tau=0.50$. Chỉ các kết quả được tái tạo từ code và checkpoint/dữ liệu hiện có mới được đưa vào paper.

## Quyết định thực nghiệm

- Dùng một hàm mask vật lý nhân quả duy nhất, tính từ forecast timestamp, tọa độ địa điểm và múi giờ; không dùng công suất hoặc bức xạ quan sát tương lai.
- `Backbone+Physics` được định nghĩa là $(1-m_{night})\operatorname{ReLU}(y_{base})$ và đánh giá trên đúng test windows của SAPRA.
- Đánh giá Physics trên toàn bộ 30 cấu hình tại mỗi địa điểm bằng checkpoint hiện có, không huấn luyện lại backbone.
- Độ nhạy $\tau=0.50$ dùng LSTM tại $H\in\{24,336\}$ trên Trung Nam và DKASC; mọi thiết lập khác giữ nguyên.
- Kết quả chính báo MAE tổng, MAE ban ngày, Peak MAE và mức cải thiện tăng thêm so với `Backbone+Physics`.

## Các pha

1. Viết test thất bại cho solar-elevation mask, projection và truyền $\tau$ vào loss/training.
2. Cài đặt mask dùng chung và metrics ba phương pháp; chạy focused tests.
3. Tạo entry point tái đánh giá checkpoint và chạy Physics cho 60 cấu hình.
4. Thêm tùy chọn $\tau$, huấn luyện bốn cấu hình sensitivity và lưu kết quả tách biệt.
5. Cập nhật bảng, diễn giải và claim trong `report/report.tex`; biên dịch PDF.
6. Rà soát code, kết quả và paper; chạy full verification.

## Rủi ro và kiểm soát

- Checkpoint SAPRA cũ được huấn luyện với mask 18:00--06:00: kết quả tái đánh giá bằng solar-elevation mask phải được ghi rõ; nếu sai khác đáng kể, cần huấn luyện lại adapter liên quan trước khi dùng claim.
- Worktree đang có nhiều thay đổi của người dùng: chỉ sửa các file trực tiếp phục vụ thí nghiệm và không commit hoặc dọn các thay đổi ngoài phạm vi.
- Thí nghiệm $H=336$ có thể kéo dài: tái sử dụng backbone/y-base cache và lưu output theo tag riêng để có thể tiếp tục an toàn.

