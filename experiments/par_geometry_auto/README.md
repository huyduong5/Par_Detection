# Sàng lọc hình học tự động — nhánh riêng

Theo yêu cầu tự thực hiện, đã kiểm tra 1.000 preview bằng SHA-256, ID/split và ràng buộc manifest–pose; chạy sàng lọc pose trên đúng dải đang dùng. Script dừng khi ảnh đổi hash, ID trùng/thiếu hoặc keypoint không hữu hạn.

Ứng viên tự động (không phải nhãn hợp lệ):

| Vùng | Train / 800 | Validation / 200 |
|---|---:|---:|
| Đầu | 214 | 54 |
| Thân trên | 413 | 101 |
| Thân dưới | 17 | 7 |
| Giày | 305 | 79 |

Heuristic yêu cầu toàn bộ keypoint đại diện có score ≥0,6 và nằm trong đúng dải. Confidence pose không chứng minh tính hợp lệ của can thiệp. Riêng vùng dưới chỉ có 17/7 ứng viên theo heuristic, thấp hơn yêu cầu 100/25 của protocol cũ; không thể chuyển tất cả ảnh thành nhãn hợp lệ chỉ bằng xác nhận chung. Ít ứng viên có thể do heuristic, pose hoặc dải ngang; chưa kết luận nguyên nhân từ bảng này.

`screening.json` có trạng thái AUTOMATED_SCREENING_NOT_REVIEWED_NOT_FOR_TRAINING, không có reviewer giả, không tạo runtime human-reviewed và không cấp gate PASS. Đây không phải bộ nhãn observability.

Để bỏ người duyệt hoàn toàn, cần một protocol mới cho supervision tự động và kiểm chứng nhiễu nhãn, tách khỏi thí nghiệm human-reviewed. Không sửa snapshot/gate cũ hoặc các job đang chạy.
