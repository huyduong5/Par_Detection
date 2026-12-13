# Validation resolution sau pilot classification

Đánh giá checkpoint `best.pth` được chọn bằng clean validation của pilot đã hoàn tất 5 epoch, trên cùng validation clean/×2/×4/×8. Không đọc test.jsonl, không train, không calibration threshold, không sửa checkpoint.

Các điều kiện bắt buộc:

- `status.json` upstream phải PILOT_COMPLETE đủ 5 epoch. Không đánh giá checkpoint best còn bị ghi đè khi train.
- Strict state dict, attributes/split/protocol/source/environment khớp run đã train; checksum checkpoint cố định cả trước/sau inference.
- 6 CPU regression tests và strict loading checkpoint/model thật trên CPU. Import Mamba/Triton cần CUDA driver khả dụng dù trọng số ở CPU; không chạy forward/backward GPU trong preflight đó.
- Batch 16, AMP như evaluator lúc train; kiểm 128 ảnh gốc/clean PNG có tensor bằng nhau. V2 chạy lại validator production nguyên vẹn trong cùng CUDA context, lưu prediction oracle và yêu cầu mọi quyết định nhị phân trùng; metric tolerance vẫn 1e-6. Sai lệch với metric lịch sử được lưu riêng, không sửa số lịch sử.
- Mỗi PNG được kiểm checksum và kích thước. Prediction NPZ lưu ID, thuộc tính, labels và probabilities; JSON lưu checksum, source, split, checkpoint và thời gian. Các mức có cùng thứ tự ID/labels.
- Eval và no_grad giống production, không chạy backward/optimizer; kiểm version toàn bộ tham số để xác nhận không cập nhật. Marker COMPLETE chỉ ghi sau khi đủ bốn mức và báo cáo. Partial artifact chỉ resume nếu provenance và prediction hash hợp lệ.

Worker chờ upstream hoàn tất, cooperative lock và GPU không còn process/đủ VRAM. Chờ tối đa 24 giờ, không dừng job khác; khi timeout/lỗi không retry vô hạn. Dừng worker sẽ dừng nhóm child process.

Snapshot server: `experiments/releases/par_quality_eval_v2/repo`. Outputs: `experiments/par_quality_eval/outputs/v2/{clean,mixed}/results/`. Báo cáo của hai mode chỉ được so sánh khi đều đủ 5 epoch và đủ bốn mức validation; chưa ghép với các baseline lịch sử 30 epoch hoặc gọi là EOPAR/SOTA.

V1 clean historical-score gate đã dừng đúng khi phát hiện không lặp bitwise. Kiểm đủ 6.002 ảnh và replay bằng chính production validator cho thấy biến thiên số học giữa CUDA context. V2 thay oracle lịch sử không ổn định bằng so sánh production/candidate theo cặp trong cùng context; probability tolerance FP16 0,002 và mọi quyết định nhị phân phải giống nhau. Canonical NPZ và canonical_replay.json được lưu để kiểm toán.
