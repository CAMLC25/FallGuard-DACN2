# Kịch bản đánh giá cảnh báo theo điểm rủi ro

Dashboard dùng cấu hình `configs/runtime.json` với chế độ `repo_risk`. RTMO-s, ByteTrack và Transformer cung cấp các dấu hiệu cho bộ chấm điểm rủi ro theo từng người. Máy trạng thái còn xét thời gian duy trì của tín hiệu. Sơ đồ dưới đây thể hiện các chuyển trạng thái chính của luồng cảnh báo và phần theo dõi sau cảnh báo.

```mermaid
flowchart TD
    A[Bình thường] --> B[Nghi ngã]
    A -->|Điểm tăng mạnh| C[Bất thường]
    B -->|Tín hiệu duy trì| C
    B -->|Rủi ro giảm| A
    C -->|Điểm cao duy trì| D[Nguy cơ cao]
    D -->|Đủ điều kiện xác nhận| E[Đã xác nhận cảnh báo]
    E --> F[Lọc trùng và lưu sự kiện SQLite]
    F --> G[Phát chuông và gửi Telegram kèm ảnh nếu bật]
    F --> H[Theo dõi cùng người sau cảnh báo]
    H --> I[Đếm thời gian nằm bất động quan sát được]
    I -->|Trên 15 giây liên tục| J[Ghi mốc bất động vào sự kiện]
    H --> K[Ghi trạng thái cử động hoặc mất quan sát]
    I -->|Cử động hoặc mất quan sát| K
    J -->|Cử động hoặc mất quan sát| K
    K -->|Quan sát lại được cùng người nằm yên| I
    H --> L[Kết thúc theo dõi khi xác nhận đứng dậy]
    I --> L
    J --> L
    K --> L
```

### Kịch bản chạy dashboard

| Ca | Nguồn | Kết quả đối chiếu |
|---|---|---|
| Cảnh báo ngã và ảnh Telegram | `data/evaluation/gmdcsa24/holdout/subject-01-fall-14.mp4` | Một sự kiện gần giây 4,99. Khi bật thông báo cho phiên và các kênh đã cấu hình, kiểm tra chuông, ảnh và trạng thái gửi trong lịch sử. |
| Sinh hoạt dễ nhầm | `data/evaluation/gmdcsa24/subject-02-adl-21.mp4` | Cúi nhặt đồ, không có sự kiện. |
| Người thứ hai bước vào sau cảnh báo | `data/evaluation/mcfd/chute06-cam8-30fps.mp4` | Một cảnh báo ở giây 35,60. Người đang nằm lấy lại cùng ID khi thấy lại, người bước vào có ID riêng. Đối chiếu cột **Sau cảnh báo**. |
| Nằm bất động trên 15 giây sau cảnh báo | Kiểm thử mô phỏng `test_followup_resets_on_stale_pose_and_updates_the_same_event` | Khi qua mốc, cập nhật sự kiện đã lưu. Kiểm tra cử động, đứng dậy và mất quan sát. Cần thêm clip đủ dài để xác minh ca này trên video. |

Khi tổng hợp kết quả, dùng nhãn ngã theo clip để tính các chỉ số cảnh báo theo rủi ro, đối chiếu đúng người ở các ca nhiều người và ghi riêng cảnh báo lặp. Đo độ trễ từ mốc bắt đầu ngã đến lúc ứng dụng xác nhận trên dấu thời gian nguồn. Nếu đo thời điểm điện thoại nhận Telegram, ghi thành phép đo riêng. Các clip ngắn vẫn hữu ích để chấm cảnh báo theo điểm rủi ro. Chỉ dùng clip đủ dài và có tư thế nhìn rõ để chấm mốc theo dõi sau cảnh báo.

Lượt chạy lại với cấu hình dashboard trên 8 clip GMDCSA-24 có cảnh báo ở 4/6 clip ngã và 0/2 clip sinh hoạt. Lượt này tắt gửi thông báo ra ngoài. [Kết quả chạy lại](../reports/evaluation-risk-mode-current/summary.json)

## Bộ clip đánh giá ban đầu

`configs/evaluation-step1-v3.csv` là manifest hiện tại, gồm 10 clip với nhãn xác nhận MCFD đã rà lại. Bản v2 giữ nhãn thử ban đầu, và `configs/evaluation-step1.csv` lưu bộ 6 clip. Đường dẫn được tính từ thư mục gốc dự án. Giữ một phiên bản manifest cố định khi so sánh hai checkpoint.

| Nhóm | Clip hiện có | Dùng để kiểm tra |
|---|---|---|
| Đi bộ | `walking.mp4` | Đối chứng không ngã, nhãn hành động `walking` |
| Sinh hoạt | `adl-01.mp4`, `adl-02.mp4` | Đối chứng không ngã theo URFD |
| Ngã ngắn | `fall-01.mp4`, `fall-02.mp4`, `fall-03.mp4` | Có mốc bắt đầu ngã, khoảng 2,27–2,56 giây sau mốc trong bản MP4 |
| Sinh hoạt dễ báo nhầm | GMDCSA-24 Subject 2 ADL `09`, `12`, `21` | Ngồi xuống sàn, chủ động nằm trên giường, cúi nhặt bút theo mô tả nguồn |
| Ngã rồi cử động khi nằm | MCFD `chute06`, camera 8 | Kiểm tra nghi ngã và việc bộ đếm bị ngắt khi có chuyển động |

Các clip URFD lấy từ camera 0, theo [nguồn Kwolek và Kępski](https://fenix.ur.edu.pl/mkepski/ds/uf.html), giấy phép CC BY-NC-SA 4.0. Ảnh RGB và CSV thời gian gốc nằm trong `data/evaluation/urfd/raw/`. Script `scripts/prepare_evaluation_urfd.py` đối chiếu ID khung hình, chuyển sang MP4 30 FPS theo mốc thời gian gốc, và lấy mốc ngã từ khung đầu tiên có nhãn chuyển tiếp `0` trong `urfall-cam0-falls.csv`. Đây là mốc theo nhãn nguồn, chưa phải mốc va chạm gán tay. Cột `action` để trống cho URFD vì một clip có thể chứa nhiều hành động. Nhãn `is_fall` vẫn dùng được ở cấp clip.

`data/evaluation/urfd/urfd-duration-audit.csv` kiểm kê cả 30 ca ngã từ các CSV nguồn. Thời lượng còn lại tối đa sau mốc bắt đầu là 3,070 giây. Cả 30 đều thiếu thời lượng để đánh giá xác nhận sau hơn 15 giây. Không lặp khung cuối hay kéo dài clip để đưa những ca này vào mẫu số recall xác nhận.

Ba clip đối chứng mới lấy từ [bản GMDCSA-24 của nhóm tác giả](https://doi.org/10.5281/zenodo.12921216). Manifest trỏ tới video và `ADL.csv` nguồn. Cột nhãn hành động toàn clip để trống vì các clip này gồm nhiều động tác.

Ca MCFD lấy từ [gói `chute06.zip` của Đại học Montréal](https://www.iro.umontreal.ca/~labimage/Dataset/chute-zip/chute06.zip). AVI báo 120 FPS trong header. Bản MP4 ghi từng khung giải mã theo tốc độ thu **30 FPS** mô tả trong [bài báo của nhóm tác giả](https://pubmed.ncbi.nlm.nih.gov/20952341/). Bản chuyển mã gồm **1.345 khung**, PTS cuối **44,8 giây**, có một cảnh báo bộ giải mã ở AVI gốc. Không thêm khung để kéo dài đoạn nằm. Góc camera 8 cho thấy người ngã mô phỏng lên đệm. [Nhãn OmniFall](https://huggingface.co/datasets/simplexsigil2/omnifall/blob/main/labels/mcfd.csv) ghi chuyển tiếp ngã từ **22,934 giây** và tư thế sau ngã từ **25,320 đến khoảng 41,945 giây**, dài **16,625 giây**. Các ảnh quanh **27,63** và **31,10 giây** cho thấy cử động tay phân đoạn này thành các khoảng ngắn hơn 15 giây. Manifest v3 ghi `confirmation_expected=no` cho ca này, vẫn giữ `is_fall=1` để chấm nghi ngã. Xem `reports/mcfd-tracking-timer-breaks.jpg` và `reports/mcfd-tracking-diagnosis.json`.

Cần bổ sung vào manifest khi có video và nhãn đã kiểm tra:

- Các ca ngã đủ dài khác ở góc quay và môi trường khác để mở rộng bộ xác nhận. Ghi mốc bắt đầu ngã, mốc bắt đầu bất động, khoảng bị che và thời điểm kết thúc quan sát.
- Ca đứng dậy sau nghi ngã, mất dấu hoặc có hai người. Ghi ID người theo nội dung clip và các mốc quan sát để đối chiếu đúng đối tượng.
- [Le2i/IMViA](https://search-data.ubfc.fr/imvia/FR-13002091000019-2024-04-09_Fall-Detection-Dataset.html) và 30 tình huống của nhóm. Portal Le2i trả về lỗi truy cập trong lần chuẩn bị này. Chưa có tệp nhóm trong workspace.

Các clip hiện có dùng để chấm nghi ngã và cảnh báo theo điểm rủi ro. Cần thêm ca ngã có hơn 15 giây bất động liên tục sau thời điểm cảnh báo để kiểm chứng riêng phần theo dõi sau cảnh báo. Các cột về điều kiện xác nhận trong manifest v3 phục vụ lượt đối chứng 15 giây trước đây.

## Đối chiếu theo góc máy MCFD

`configs/evaluation-mcfd-alternate-views.csv` liệt kê camera 3 và 6 cùng ca `chute06`. Hai góc này dùng để xem độ nhạy theo vị trí camera và được ghi riêng khỏi kết quả 10 clip. Chuyển từng khung AVI giải mã được sang MP4 tại 30 FPS, với 1.362 khung ở camera 3 và 1.359 khung ở camera 6. Tệp AVI gốc có cảnh báo giải mã. Hash và thời gian ghi trong `reports/mcfd-alternate-views-preparation.json`.

Với checkpoint gốc, camera 3 báo tại giây 27,97 và camera 6 tại 27,83. Đối chiếu ảnh có khung bao xác nhận ở cả hai góc là người nằm trên đệm. Camera 8 báo ở 35,60. Cả ba góc kết thúc theo dõi ở trạng thái mất quan sát. Khoảng từ cảnh báo đến hết đoạn nằm theo nhãn còn khoảng 14,55 giây (camera 3), 14,11 giây (camera 6) và 6,35 giây (camera 8). Video còn cần một ví dụ có hơn 15 giây quan sát bất động sau cảnh báo để kiểm chứng mốc này ngoài mô phỏng. Xem `reports/evaluation-mcfd-alternate-views/summary.json`.

## Bộ kiểm tra bổ sung GMDCSA-24

Manifest `configs/evaluation-gmdcsa-holdout.csv` có 6 clip ngã mô phỏng và 2 clip sinh hoạt. Chọn clip theo mô tả trước khi xem kết quả, gồm thiếu hai cổ chân, khuất phần thân trên, ánh sáng ban đêm, chủ động nằm trên sàn và cúi nhặt điện thoại. Dữ liệu lấy từ bản `v2.1` của Ekram Alam. Manifest lưu URL, hash video và mốc bắt đầu ngã trong CSV nguồn. Mỗi ca ngã còn khoảng 3,33–7,99 giây sau mốc bắt đầu theo PTS giải mã, phù hợp để kiểm tra cảnh báo theo rủi ro. [GMDCSA-24 v2.1](https://doi.org/10.5281/zenodo.13354453)

Ở clip `subject-04-fall-16.mp4`, hai kết quả RTMO tại giây 3,216 có IoU khoảng 0,63 và 12 khớp đáng tin trùng vị trí. ByteTrack cấp thêm ID cho cùng người. Lọc hai phát hiện trùng trước ByteTrack giữ được một ID trong đoạn kiểm tra 2,3–5,0 giây. Lượt dùng checkpoint gốc nhận `fast_drop` và đạt điểm rủi ro 0,975 ở giây 4,096. Ở khung tiếp theo điểm giảm xuống 0,139 với nhãn `bending`. Xem `reports/gmdcsa-clip16-track-trace.json` và `reports/gmdcsa-clip16-filtered-trace.json`.

Sau khi lọc, checkpoint gốc vẫn cảnh báo đúng 5/10 ca ngã và có 0/8 clip sinh hoạt bị báo nhầm. Clip 16 có lần nghi ngã tại giây 4,096 và 0 cảnh báo xác nhận. MCFD báo ở giây 35,60. Độ trễ ở GMDCSA `subject-01-fall-14.mp4` tăng 0,46 giây và ở `subject-02-fall-02.mp4` giảm 0,08 giây. Xem `reports/pose-filter-regression-comparison.json`.

Lượt chẩn đoán clip 16 ghi đầu ra ONNX trước khi kết hợp các dấu hiệu tư thế. Tại giây 4,128, checkpoint gốc xếp `walking` cao nhất và cho `falling` 0,0715. Sau hiệu chỉnh với `feet_supported`, nhãn cuối thành `bending`. Trong 88 lần suy luận từ mốc đó trở đi, checkpoint gốc xếp `lying` hoặc `falling` cao nhất 79 lần, còn nhãn cuối là `bending` cả 88 lần. Với checkpoint NTU, `falling` cao nhất về xác suất chỉ đạt 0,0326 trong đoạn này. Xem `reports/gmdcsa-clip16-classifier-trace.json`.

Lượt đối chứng tạm vô hiệu điều kiện `feet_supported` trong tiến trình kiểm tra. Clip 16 và bốn clip sinh hoạt đều có 0 cảnh báo. Clip ngồi xuống sàn có điểm đỉnh 0,925 và 12 lượt chấm đạt ít nhất 0,88. Kết quả cho thấy cần đối chiếu cả ca ngã và ca sinh hoạt khi thử thay đổi quy tắc này. Xem `reports/feet-support-ablation.json`.

## Đối chiếu nhãn theo đoạn video

`configs/evaluation-gmdcsa-phases.csv` có 5 đoạn gán nhãn bằng cách xem ảnh ở các mốc thời gian. Các đoạn thuộc bộ đối chứng 18 clip và được dùng để kiểm tra hồi quy. `configs/evaluation-caucafall-pilot-phases.csv` có 12 đoạn trên 9 video bổ sung. Bộ CAUCAFall có ba tình huống gồm ngã về trước, nhặt đồ và quỳ ở mỗi người. Người 01 và 05 dành cho phát triển, người 09 dành cho validation thăm dò. Các video trong nhóm nhỏ này quay cùng một phòng. [CAUCAFall v5, Eraso và cộng sự, CC BY 4.0](https://doi.org/10.17632/7w7fccy7ky.5)

Các mốc trong hai CSV là khoảng quan sát được chọn thủ công. Cột `expected_action` để trống cho đoạn quỳ, nhặt đồ ở tư thế thấp hoặc chuyển từ đứng xuống ngồi khi chưa có nhãn tương ứng trong 10 lớp của Transformer. `reports/caucafall-v5-pilot-inventory.json` ghi nguồn tải chính thức, hash, số khung và ảnh dùng để rà nhãn. Các AVI được tải nguyên bản và đọc ở 20 FPS theo metadata video. Bộ nhỏ này dùng để đối chiếu nhãn và khả năng quan sát trước khi mở rộng dữ liệu fine-tune.

Lệnh so sánh nhãn ONNX và nhãn sau hiệu chỉnh trên cùng mốc thời gian:

```powershell
.\.venv-app\Scripts\python.exe -m scripts.evaluate_action_phases --manifest configs/evaluation-caucafall-pilot-phases.csv --out reports/caucafall-phases-upstream.json
.\.venv-app\Scripts\python.exe -m scripts.evaluate_action_phases --manifest configs/evaluation-caucafall-pilot-phases.csv --config configs/runtime-ntu-candidate.json --out reports/caucafall-phases-ntu.json
```

`assessed` đếm khung có đúng một kết quả đánh giá người. `ambiguous_frames` đếm khung có từ hai kết quả trở lên và nằm ngoài số đếm nhãn. Tổng `raw_actions` đếm số khung đã chạy ONNX. `final_actions` gồm nhãn từ toàn bộ luồng, kể cả khi cổng suy luận chọn chỉ dùng quy tắc tư thế.

Trên ba pha xuống sàn CAUCAFall, mỗi checkpoint có đầu ra ONNX trên 30/46 khung. Checkpoint gốc cho `falling` cao nhất ở 27/30 khung, còn NTU ở 14/30. Sau hiệu chỉnh, các số này là 7/30 và 4/30. Hai checkpoint cùng cho `falling` hoặc `immobile` ở 208/215 khung được đánh giá trong pha sau ngã. Trên đoạn hạ người ngồi của GMDCSA, 134/140 khung của pha ngồi có nhiều kết quả đánh giá người, nên mẫu dùng để chấm nhãn pha này chỉ còn 6 khung. Xem `reports/action-phase-comparison.json` và từng tệp báo cáo theo checkpoint.
