# Đánh giá validation sau 30 epoch — 05/11/2026

Hai classification controls clean/mixed đã TRAIN_COMPLETE 30/30. Adapter chỉ nhận checkpoint best của lượt hoàn tất, đối chiếu manifest recovery, mode, source model, environment, split, epoch, score và tensor hữu hạn; strict load model.

Đánh giá validation 6.002 ảnh clean/×2/×4/×8, threshold 0,5 cố định, không đọc test. Giữ nguyên evaluator resolution, SHA PNG, ánh xạ label/ID, production replay cùng CUDA context và kiểm parity quyết định nhị phân. Lưu prediction NPZ, JSON, checksum và complete marker. Không cập nhật trọng số.

Snapshot server: experiments/releases/par_quality_final_eval_v1/repo. Worker PID 1385481, GPU 1, allocator fraction 0,34 (~8 GiB). Cần ít nhất 12 GiB VRAM trống trước mỗi mode; một lượt evaluation tại một thời điểm qua lock. Không dừng job khác. Nếu thiếu bộ nhớ hoặc evaluator lỗi, dừng và ghi FAILED, không retry vô hạn.

Preflight: 5 regression tests của evaluator PASS; hai checkpoint hoàn tất qua audit. Không tuyên bố toàn bộ giao diện mới đã có test đầy đủ; audit và strict loader vẫn chặn mismatch tại runtime.

Outputs trên server: experiments/par_quality_final_eval/outputs/v1/{clean,mixed}/. Worker status/CPU audit/log tại outputs/v1/. Source/content khác pilot evaluation; kết quả chỉ gọi là validation comparison, không phải SOTA hay EOPAR. Dữ liệu human-reviewed của EOPAR chưa hoàn tất.
