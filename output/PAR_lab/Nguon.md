# PAR lab meeting — nguồn và cách dựng

## Mạch trình bày

Trang 1–5 đặt câu hỏi về độ phân giải và tổng quan bốn hướng tiếp cận. Trang 6–11 lần theo tensor từ crop người đến xác suất của từng thuộc tính. Trang 12–15 trình bày các mục tiêu học và tác động của gradient. Trang 16–23 đối chiếu kết quả và lỗi. Trang 24 đề xuất thí nghiệm tiếp theo. Ghi chú từng trang có đường dẫn nguồn cụ thể.

## Kiến trúc và cấu hình

Mã công khai được đối chiếu ở [Par_Detection, commit b7f61bd](https://github.com/huyduong5/Par_Detection/tree/b7f61bd76a87513dde5abe3aab2131bb697e7c12). Workspace chứa thêm các báo cáo, manifest và dự đoán xuất từ máy thực nghiệm.

| Tên dùng khi trình chiếu | Đối chiếu trong code và thí nghiệm |
|---|---|
| 32 token / một tỉ lệ | C3, dùng conditioned_vision trong attribute-query decoder |
| 160 token / đa tỉ lệ | C3_MS, nối 32 token chính và 128 token từ tầng trung gian |
| Huấn luyện ảnh tham chiếu / trộn độ phân giải | Hai checkpoint 30 epoch có cùng kiến trúc C3_MS, chỉ tối ưu phân loại |
| Visibility và consistency | Loss phụ của biến thể lịch sử có cặp ảnh. C3/C3_MS lịch sử có hệ số visibility 0,5. C4b thêm consistency 0,2 |

Xem forward của mô hình, encoder, tokenizer và query decoder trong [aq_visibility/model](https://github.com/huyduong5/Par_Detection/tree/b7f61bd76a87513dde5abe3aab2131bb697e7c12/aq_visibility/model). Đường tính dùng Cross-Mamba và pooling ở baseline cũ nằm trong `_my_model_8/model/climp_par.py`. Phân biệt đầu ra của module với tensor thực sự đi vào head. EOPAR là nhánh thử nghiệm khác.

## Công thức

Nguồn LaTeX của từng phương trình nằm trong `equations.py`. Script render thành SVG đường vector và PNG dự phòng. Mở PowerPoint để sửa chữ, bảng, sơ đồ hoặc dữ liệu biểu đồ trực tiếp. Khi thay biểu thức toán, sửa chuỗi LaTeX và chạy lại script.

Đối chiếu [CLIMPPARLoss](https://github.com/huyduong5/Par_Detection/blob/b7f61bd76a87513dde5abe3aab2131bb697e7c12/aq_visibility/losses/climpar_loss.py), `experiments/par_quality_train/run.py`, `experiments/par_clean_benchmark/train.py` và saved_config của từng checkpoint. Control dùng weighted BCE + ASL; benchmark PA/PETA có mask loại nhãn thiếu. Trong biến thể có cặp ảnh, KL dạng Bernoulli tính bằng BCE với soft target trừ entropy teacher. Phiên bản consistency L1 dùng khoảng cách xác suất trên mask và cho gradient về cả hai nhánh. Khi mask rỗng, các loss có mask trả 0. Các hạng contrastive, distillation và observability trong các tuyến code khác không thuộc tổng loss của đối chứng độ phân giải.

## Dữ liệu, ảnh và kết quả

- Phân hoạch chuẩn lấy từ `experiments/par_clean_benchmark/data.py`. MSP60K dùng random split và đánh giá các mức suy giảm trên cùng ID.
- Ảnh trong `assets/case_*png` xuất phát từ `experiments/par_publication_report/outputs/v1/cases/`. Hai CSV cùng thư mục là `case_index.csv` (ID, điều kiện, SHA-256) và `case_predictions.csv` (nhãn, xác suất, quyết định, checkpoint). Các ví dụ A/B lấy từ validation, các bảng định lượng chính lấy từ test. Workspace có dự đoán và ảnh đã lưu. Không tìm thấy tệp trọng số của các checkpoint để chạy lại inference trong lần dựng này. Manifest ghi quyền tái xuất bản ảnh chưa được xác nhận.
- Test PA-100K và PETA lấy từ `server_snapshots/par_clean_20261118/results/test_metrics.csv`, subset official. Các ô dùng trung bình và độ lệch chuẩn mẫu qua ba seed.
- Đối chứng 32/160 token trên MSP60K lấy từ `experiments/par_publication_report/outputs/v1/tables/historical_test.csv`. Cấu hình tương ứng có trong `experiments/par_resolution/reports/release_v5/checkpoint_registry.json`.
- Đường mA và bảng blur/noise lấy từ JSON theo từng điều kiện ở `experiments/par_robustness_paper/evidence/msp60k/predictions/test/{clean,mixed}/`. Mức tăng 14,783 điểm tương ứng hai kết quả test tại ×8 của seed 42. Mức tăng 15,44 trong một báo cáo khác thuộc validation.
- Các lưới token và sơ đồ là hình minh họa kiến trúc dựng bằng shape PowerPoint. Lưới minh họa kích thước pooling, không biểu diễn attention hoặc activation đã đo. Mẫu `Slide (6).pdf` định hướng bố cục bốn vùng, thanh tiêu đề và bảng màu.

## Paper

| Chủ đề | Nguồn gốc |
|---|---|
| Kiến trúc Mamba cho PAR | [MambaPAR](https://arxiv.org/abs/2407.10374) |
| Chú ý đa mức | [HydraPlus-Net, ICCV 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Liu_HydraPlus-Net_Attentive_Deep_ICCV_2017_paper.html) |
| Phụ thuộc giữa nhãn | [SequencePAR](https://arxiv.org/abs/2312.01640) |
| Hợp nhất ảnh và văn bản | [CrossPAR, ACCV 2024](https://openaccess.thecvf.com/content/ACCV2024/papers/Ngo_CrossPAR_Enhancing_Pedestrian_Attribute_Recognition_with_Vision-Language_Fusion_and_Human-Centric_ACCV_2024_paper.pdf) |
| Bộ dữ liệu MSP60K | [Jin và cộng sự](https://arxiv.org/abs/2408.09720) |
| Backbone VMamba | [VMamba](https://arxiv.org/abs/2401.10166) |

## Dựng lại

Cần Node.js, PptxGenJS 4.0.1, Python 3, Matplotlib, LibreOffice và font Liberation Sans. Kho ảnh và các công thức đã render nằm trong `assets`. Có thể bỏ bước render lại công thức nếu chỉ thay nội dung slide. `build.cjs` tự gọi `embed_svg.py` để gắn hình vector với bản PNG dự phòng.

```bash
npm install --no-save pptxgenjs@4.0.1
python3 equations.py
node build.cjs
libreoffice --headless --convert-to pdf --outdir . PAR_lab_meeting.pptx
```
