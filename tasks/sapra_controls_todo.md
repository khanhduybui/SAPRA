# Checklist đối chứng SAPRA

- [ ] RED: test mask theo góc cao Mặt Trời thất bại trên implementation hiện tại
- [ ] RED: test `Backbone+Physics` và cấu hình $\tau$ thất bại
- [ ] GREEN: mask/projection dùng chung qua test
- [ ] GREEN: training nhận $\tau$ từ CLI/config và không ghi đè checkpoint chính
- [ ] Đánh giá Physics trên 30 cấu hình Trung Nam
- [ ] Đánh giá Physics trên 30 cấu hình DKASC
- [ ] Huấn luyện LSTM $\tau=0.50$, Trung Nam, $H=24,336$
- [ ] Huấn luyện LSTM $\tau=0.50$, DKASC, $H=24,336$
- [ ] Tổng hợp MAE/Day MAE/Peak MAE và gain so với `Backbone+Physics`
- [ ] Cập nhật paper bằng kết quả thực tế
- [ ] Chạy full tests và build `report.pdf`
- [ ] Rà soát diff, cảnh báo LaTeX và tính nhất quán số liệu

