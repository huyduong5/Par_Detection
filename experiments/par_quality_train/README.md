# PAR quality controls — classification thuần

Nhánh tự chạy không cần nhãn vùng. Đây là đối chứng nghiên cứu chất lượng ảnh, **không phải EOPAR**, không phải kết quả SOTA và không mở khóa gate anatomy của EOPAR.

## Protocol khóa trước pilot

- Cùng pretrained VMamba/Mamba frozen và Attribute Query + multiscale (preset C3_MS), seed 42, microbatch 16, accumulation 4, LR 5e-5; AdamW weight decay .05, warmup 2 epoch, cosine horizon 30 epoch.
- Hai mode: `clean` và `mixed`. Mixed lấy đều hệ số 1/2/4/8 trên train, từ ảnh RGB từng mẫu trước preprocessing, bicubic giảm rồi tăng lại đúng kích thước. Không tạo thư mục train suy giảm hoặc thay ảnh gốc.
- Flip/brightness có RNG riêng giống nhau giữa hai mode; RNG chọn scale độc lập và thay theo epoch. Validation chỉ clean, không augmentation ngẫu nhiên. Không đọc test trong trainer.
- Chỉ dùng weighted BCE + ASL, trọng số BCE theo microbatch. Visibility/consistency/observability không vào objective; freeze visibility head và các nhánh không đóng góp đã xác định trong wrapper.
- Checkpoint pilot chọn theo clean validation mA threshold 0,5; chưa so kết quả pilot với 30-epoch baseline để khẳng định chất lượng phương pháp.

## Các phase tự chạy

1. Kiểm thử CPU: bộ EOPAR hiện có + augmentation/nhãn, workers, oracle classification loss và resume qua tiến trình mới, bao gồm accumulation cuối thiếu batch.
2. Đợi GPU trống, giữ cooperative lock; smoke đúng mode trên model thật: 105 batch train + 105 batch validation, gradient hữu hạn, save/load strict, kiểm tra prediction, còn tối thiểu 15% VRAM theo allocator.
3. Chỉ sau smoke PASS khớp source/config/pretrained/environment/split mới khởi chạy pilot mới tối đa 5 epoch, giữ horizon 30. Pilot không lấy checkpoint smoke làm warmstart.
4. Giữ checkpoint và báo cáo mỗi epoch; không tự train 30 epoch. Sau pilot mới tổng hợp validation và lập thí nghiệm tiếp theo. Không sử dụng test resolution đã xem để lựa chọn siêu tham số.

## Vận hành

Snapshot server: `experiments/releases/par_quality_v1/repo`. Outputs nằm riêng dưới `experiments/par_quality_train/outputs/v1`, CPU report ở `experiments/par_quality_train/reports/v1/cpu.json`.

Worker không dừng job khác. Chờ lock/GPU tối đa 24 giờ; smoke/train lỗi thì ghi FAILED, không retry vô hạn. Signal dừng cả nhóm child process. EOPAR v7 tiếp tục kiểm thử riêng; chưa có annotation người duyệt thì không chạy pilot EOPAR.

File `*_worker.json` là trạng thái điều phối; `*_smoke/smoke_gate.json` chỉ cho phép nhánh classification cùng mode; `*_pilot/status.json` phân biệt RUNNING và PILOT_COMPLETE. Cả hai mode có cùng số epoch tối đa để đối chiếu công bằng. GPU/time có thể khác do thời gian chờ tài nguyên.
