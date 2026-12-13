# PAR chạy chung GPU — được người dùng cho phép ngày 04/11/2026

Hai GPU có khoảng 14,5 GiB VRAM trống khi bắt đầu. Supervisor tài nguyên chạy quanh các snapshot model đã kiểm thử; không đổi microbatch 16, accumulation 4, loss, dữ liệu, optimizer hoặc lịch học.

## Chính sách tài nguyên

- Một tiến trình PAR/GPU, giữ cooperative lock riêng PAR; cho phép cùng GPU với job dự án khác theo yêu cầu mới.
- Giới hạn **PyTorch allocator** 6 GiB cho evaluation, 8 GiB cho smoke/train. Context CUDA và workspace ngoài PyTorch không nằm trong cap này.
- Chỉ mở child khi VRAM trống ít nhất cap + 4 GiB, kiểm hai lần cách nhau 5 giây.
- Theo dõi VRAM toàn GPU mỗi 10 giây. Nếu trống dưới 2 GiB hoặc truy vấn lỗi trong ba lần liên tiếp, dừng riêng nhóm child PAR, giữ checkpoint tốt gần nhất; không retry vô hạn, không dừng job khác.
- Mỗi launch lưu module, args, snapshot, cap, free memory trước chạy và hash wrapper/supervisor. Thời gian đo trong điều kiện chạy chung không dùng làm benchmark latency.

Ba kiểm thử policy PASS: ngưỡng cấp tài nguyên, hysteresis bộ nhớ và signal chỉ nhắm nhóm child sở hữu. Test/gate model trước đây vẫn được thực thi bên trong child của snapshot đóng băng.

## Luồng hiện tại v2

GPU 0: validation clean/×2/×4/×8 → smoke resume checkpoint epoch 5 → train baseline clean epoch 6–30.

GPU 1: validation clean/×2/×4/×8 của pilot augmentation đã hoàn tất.

Một job CPU tổng hợp so sánh ghép cặp sau khi cả hai evaluation đủ bốn mức. Báo cáo này chỉ là validation của classification controls 5 epoch, seed 42, không gọi là EOPAR/SOTA.

Trạng thái chính: `experiments/par_shared/outputs/v2/gpu{0,1}_worker.json`. Snapshot supervisor: `experiments/releases/par_shared_v2`. Training continuation vẫn dùng source `par_quality_continue_v1` đã kiểm thử và checkpoint parent giữ nguyên.

## Sửa kiểm tra parity

Lượt v1 dừng vì so metric hiện tại với số lịch sử ở tolerance 1e-6. Kiểm tra đủ 6.002 ảnh cho thấy byte nguồn/pixel clean đều giữ nguyên; chạy lại chính validator production trên checkpoint clean cho mA 75,3077088%, so với lịch sử 75,2824968% (chênh 0,0252120 điểm). Không sửa số lịch sử và không coi đây là cải thiện model.

V2 dùng validator production nguyên vẹn làm oracle trong cùng CUDA context và lưu thêm prediction oracle. Candidate PNG phải có cùng ID/labels, chênh probability FP16 tối đa 0,002 theo phép kiểm parity resolution đã dùng, **mọi quyết định nhị phân phải giống nhau**, metric tolerance vẫn 1e-6. Có regression test chặn trường hợp metric tổng bằng nhau nhưng quyết định theo ảnh bị hoán đổi. Sai lệch với số lịch sử được xuất riêng trong canonical_replay.json.

V2 giữ nguyên model, checkpoint, preprocessing và precision AMP; dùng no_grad giống validator production. Không chạy backward/optimizer trong evaluation. Nếu oracle theo cặp vẫn không khớp, continuation tiếp tục bị chặn; không sửa threshold hoặc tạo marker PASS giả.

## Trạng thái mới nhất

Cả hai đã qua validation và smoke resume. GPU 0 supervisor v2 đang train clean epoch 6–30; GPU 1 supervisor v3 đang train mixed epoch 6–30 như đối chứng cùng ngân sách sau khi verified degradation mean gain 6,053 điểm. Mỗi job train cap 8 GiB, không đổi microbatch. Xem STATUS_20261104.md và outputs/v2/gpu0_worker.json, outputs/v3/gpu1_worker.json.
