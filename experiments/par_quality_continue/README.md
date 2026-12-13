# Train tiếp baseline clean từ epoch 6 đến 30

Triển khai theo yêu cầu tiếp tục train ngày 04/11/2026. Đây là baseline classification thuần, không phải EOPAR và không thay gate geometry.

- Parent: pilot clean hoàn tất 5 epoch, checkpoint latest/best được giữ nguyên; best clean validation mA 75,2825%.
- Chỉ thêm 25 epoch, tổng cộng 30. Giữ nguyên dữ liệu, augmentation, seed, microbatch 16, accumulation 4, optimizer, scaler và scheduler horizon 30; không khởi động lại warmup.
- Không mở continuation mixed hiện tại: cùng ngân sách 5 epoch, clean validation mA của mixed là 73,3180%, thấp hơn clean 1,9645 điểm. Chờ kết quả degradation validation trước khi quyết định train dài cho augmentation.
- Nguồn nằm trong snapshot mới `experiments/releases/par_quality_continue_v1/repo`; tái sử dụng nguyên vẹn hàm dataset/model/loss/train từ snapshot pilot, kiểm hash với checkpoint parent.

## Cổng bắt buộc

1. Hai regression tests PASS: các mốc LR của horizon 30; liên tục 6 epoch so với 5 → lưu → tiến trình mới → epoch 6, đối chiếu model, optimizer, scheduler, scaler và RNG.
2. Audit checkpoint thật: epoch 5, optimizer/scheduler step 2370, LR đúng công thức, đủ 57 thuộc tính, scaler hợp lệ và provenance parent khớp.
3. Đánh giá validation clean/×2/×4/×8 của checkpoint clean hoàn tất, marker/checksum hợp lệ và đúng checkpoint parent best. Kiểm clean parity được thực hiện bởi evaluator trước khi xuất COMPLETE.
4. GPU trống, cooperative lock; chạy smoke resume thật gồm một accumulated optimizer step, save/load và prediction parity, còn ít nhất 15% VRAM theo allocator. Checkpoint diagnostic được bỏ; train tiếp luôn khôi phục lại chính xác parent epoch 5.
5. Source/config/environment/parent hash phải khớp cổng smoke khi mở continuation. Không chạy test, không dùng nhãn geometry hoặc thay ngưỡng classification.

## Vận hành

Worker chờ validation gate rồi mới chiếm GPU lock; đánh giá validation có ưu tiên trước continuation nên không tạo vòng chờ. Kiểm GPU không có compute process và đủ VRAM hai lần trước mỗi child job; không dừng job khác. Chờ tối đa 24 giờ; upstream failure/timeout hoặc train lỗi thì dừng, không retry vô hạn.

Outputs: `experiments/par_quality_continue/outputs/v1/`. `resume_smoke/resume_gate.json` là cổng kỹ thuật; `clean_epoch06_30/status.json` phản ánh epoch cộng dồn; checkpoint mới có trường `extension` ghi parent và source continuation. Pilot gốc vẫn có thể đánh giá/tái lập độc lập.

Không đưa checkpoint continuation vào adapter pilot 5 epoch. Đánh giá cuối 30 epoch phải dùng lineage `extension` và cùng protocol, không trộn các bảng có ngân sách train khác nhau.

## Cập nhật sau validation đầy đủ — 04/11/2026

Augmentation đạt mean gain 6,053 điểm mA trên ×2/×4/×8 so với clean ở cùng ngân sách 5 epoch. Đã mở thêm continuation mixed epoch 6–30 **như baseline đối chứng cùng ngân sách**, chưa chọn làm phương pháp đề xuất và vẫn báo clean tradeoff gần 2 điểm. Nguồn continuation v2 thêm mode mixed, qua kiểm thử fresh-process resume và audit checkpoint thật; smoke GPU PASS trước train. Outputs: experiments/par_quality_continue/outputs/v2_mixed/mixed_epoch06_30. Clean continuation v1 vẫn chạy độc lập, source không sửa.
