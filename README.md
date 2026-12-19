# Automated Video Localization & Dubbing Pipeline

Lồng tiếng Việt cho một video MP4 bằng ba notebook Kaggle độc lập. Mỗi notebook chạy trên một phiên GPU T4 ×2. GitHub giữ kịch bản, trạng thái, nguồn video và thành phẩm. Một job dùng cùng một `job_id` làm release tag trong suốt quy trình.

```mermaid
flowchart LR
    S["Release · source.mp4"] --> P["Phân tích hình ảnh và âm thanh"]
    P --> R["Release · no_vocals.wav và ref_speaker_X.wav"]
    P --> Analysis["pipeline-state · perception.json"]
    Analysis --> T["Dịch lời thoại"]
    T --> Script["pipeline-state · dub_script.json"]
    R --> V["Lồng tiếng video"]
    Script --> V
    S --> V
    V --> F["Release · final_dubbed_JOB.mp4"]
    F --> N["Telegram · link tải"]
```

## Trước khi chạy

- Dùng GitHub repo đã có ít nhất một commit. Đưa toàn bộ nội dung thư mục dự án, gồm `.github/workflows/`, vào **gốc repo** trên default branch. Bật GitHub Actions. PAT cần quyền ghi Contents, tạo Releases, tạo branch và gửi `repository_dispatch`. Với classic PAT, cấu hình scope `repo` và `workflow` theo yêu cầu triển khai. Branch protection cần cho phép tác nhân này ghi vào `pipeline-state`.
- Dùng ba tài khoản hoặc ba bộ credentials Kaggle có quyền dùng GPU và Internet. CLI trong dự án dùng username cùng API token Kaggle hoặc legacy key. Mỗi lần chạy được cấp một slug riêng. GitHub Actions theo dõi **đúng version** Kaggle trả về khi push.
- Máy điều khiển local dùng Python 3.11 hoặc 3.12. Máy chạy AI cần Linux x86-64, hai GPU CUDA, driver tương thích PyTorch, FFmpeg và ffprobe trên `PATH`. Notebook phân tích kiểm tra bộ PyTorch 2.8.0, torchvision 0.23.0 và torchaudio 2.8.0 theo yêu cầu của pyannote. Khi bộ thư viện có sẵn không tương thích hoặc kiểm tra import/GPU thất bại, notebook cài bộ đã ghim trong CPython 3.11 riêng. Hai notebook còn lại dùng PyTorch CUDA có sẵn khi phát hiện đúng hai GPU, còn lại mới tải PyTorch 2.8/cu128. Môi trường Python riêng chia sẻ các package có sẵn để tránh tải lại bộ PyTorch nhiều GB. Paddle/cu126 vẫn ở virtualenv riêng để cô lập thư viện CUDA. Chừa đĩa cho checkpoint, môi trường Python, các stem PCM và timeline thoại.
- Để tránh cài lại các thư viện phân tích trên mỗi phiên, chạy workflow **Prepare perception environments** một lần. Sau khi dataset Kaggle riêng sẵn sàng, chép giá trị `PERCEPTION_RUNTIME_CACHE` trong log vào Repository Variable cùng tên. Khi danh sách dependency đổi, chạy lại workflow để tạo cache mới. Notebook kiểm tra import và CUDA sau khi giải nén, rồi cài từ gói gốc nếu kiểm tra thất bại.
- Để tái sử dụng gói Paddle GPU, chạy workflow `Prepare private Paddle wheel` một lần với tài khoản phân tích. Sau khi dataset sẵn sàng, đặt Repository Variable `USE_PADDLE_CACHE=true`. Notebook gắn dataset này bên cạnh video của từng job.
- **Checkpoint thị giác cho tác vụ phân tích cần được chọn trước lần chạy đầu.** Notebook phân tích mặc định dùng `Qwen/Qwen3-VL-4B-Instruct`. Đặt Repository Variable `PERCEPTION_VLM_MODEL` để chọn checkpoint khác. Có thể thay bằng đường dẫn checkpoint tương thích với `AutoModelForImageTextToText` trên worker. Notebook phân tích lưu lại tên model thực dùng trong JSON. Notebook dịch luôn dùng Qwen3-VL-4B-Instruct. [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
- Qwen nhận một khung hình riêng cho mỗi câu. `PERCEPTION_VLM_BATCH` mặc định là 8, tự giảm khi thiếu VRAM. Đặt biến này trong Repository Variables hoặc `.env` để đổi cỡ lô. PaddleOCR vẫn đọc một frame cho từng câu thoại để đối chiếu phụ đề, gộp tối đa bốn ảnh trong một lô qua `PADDLE_OCR_BATCH`. ASR mặc định dùng `large-v3-turbo`, có thể đặt `PERCEPTION_ASR_MODEL=large-v3` khi ưu tiên transcript hơn tốc độ.
- Đầu vào là MP4 có video stream với duration và ít nhất một audio stream. Mỗi release asset phải nhỏ hơn 2 GiB, kể cả WAV nền và MP4 cuối. Repo này công khai. Bất kỳ ai cũng có thể tải video nguồn, giọng mẫu và thành phẩm từ Releases, cũng như đọc kịch bản và trạng thái trên nhánh `pipeline-state`. [Giới hạn GitHub Releases](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)

## Cấu hình lần đầu

Chạy tại thư mục gốc dự án.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt kaggle==2.2.5 six
cp .env.example .env
```

Điền `GITHUB_REPOSITORY=owner/repo` vào `.env`. Trên Actions, GitHub tự cấp biến này. Điền các biến sau vào `.env` cho thao tác local và vào **Settings → Secrets and variables → Actions → Secrets** cho CI.

| Repository Secret | Mục đích |
|---|---|
| `PERCEPTION_KAGGLE_USER`, `PERCEPTION_KAGGLE_KEY` | Gửi notebook phân tích |
| `TRANSLATION_KAGGLE_USER`, `TRANSLATION_KAGGLE_KEY` | Gửi notebook dịch |
| `SYNTHESIS_KAGGLE_USER`, `SYNTHESIS_KAGGLE_KEY` | Gửi notebook lồng tiếng |
| `GH_PAT_TOKEN` | Contents, Releases và dispatch |
| `HF_TOKEN` | Quyền đọc checkpoint pyannote Community-1 |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Thông báo vào chat đã cho bot quyền gửi tin |

### Trao đổi dữ liệu với notebook

Actions tải đúng input từ GitHub vào một dataset Kaggle riêng dành cho từng attempt. Notebook đọc dataset, ghi kết quả vào thư mục output của Kaggle. Actions theo dõi đúng phiên notebook, xác minh job/attempt, công bố JSON và media vào GitHub rồi gửi Telegram. Thông tin xác thực GitHub, Telegram và Kaggle thuộc về runner. Runner dùng HF_TOKEN để tải các tệp trọng số pyannote và gắn chúng vào dataset riêng. Tài khoản Hugging Face của token cần chấp nhận điều kiện truy cập model. [Pyannote Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) Dataset tạm được dọn sau khi kết thúc, output Kaggle nằm trong notebook riêng tư của lượt chạy. Nếu Kaggle xác nhận `QUEUED`, Actions xóa riêng notebook của lần gửi đó rồi gửi lại với cùng dataset. Khi Kaggle trả về `RUNNING`, Actions giữ phiên này. Workflow **Inspect Kaggle job** đọc trạng thái và log của đúng version từ mã tác vụ.

#### Chọn mô hình và ngôn ngữ OCR

Trong **Actions → Variables**, chọn `PERCEPTION_VLM_MODEL` như phần trên và đặt `OCR_LANG` theo ngôn ngữ hardsub, ví dụ `ch`, `en` hoặc `japan`. Ngôn ngữ mặc định là `ch`. Các script local đọc cùng tên biến từ `.env`.

## Gửi video và nhận MP4

```bash
python -m tools.submit phim-demo ./episode.mp4
```

Lệnh tạo branch trạng thái nếu cần, tạo hoặc tìm release tag `phim-demo`, upload video dưới tên `source.mp4` và gửi sự kiện `dub.submitted`. `job_id` gồm 1–63 ký tự thường, chữ số, gạch ngang hoặc gạch dưới, bắt đầu bằng chữ hoặc số. Gửi lại cùng file và ID dùng lại asset có cùng checksum. Đổi video nguồn cần một ID mới.

Cũng có thể tạo release trong GitHub UI, upload file **đúng tên `source.mp4`**, rồi vào **Actions → Video localization → Run workflow** và nhập tag release. Bot báo tên tác vụ khi bắt đầu, hoàn tất hoặc gặp lỗi. Khi video đã lồng tiếng sẵn sàng, Actions gửi `browser_download_url` của `final_dubbed_phim-demo.mp4`.

Trong lần chạy kiểm thử perception riêng, bật input **Dừng sau khi hoàn tất phân tích hình ảnh và âm thanh**. Job sẽ lưu kết quả perception và không kích hoạt dịch. Một lần **Run workflow** mới với cùng `job_id` sẽ tiếp tục ở phần dịch nếu bỏ chọn tùy chọn dừng.

## Phân bổ GPU theo tác vụ

| Tác vụ | GPU 0 | GPU 1 | Đầu ra được công bố |
|---|---|---|---|
| Phân tích hình ảnh và âm thanh | faster-whisper large-v3-turbo FP16 với VAD và word timestamps, htdemucs, pyannote Community-1 và Light-ASD | PaddleOCR đọc hardsub. Qwen-VL đọc thẻ chữ và mô tả cảnh theo lô tối đa tám ảnh | JSON thô, WAV nền stereo và WAV tham chiếu mono cho từng giọng |
| Dịch lời thoại | Qwen3-VL-4B-Instruct FP16 | Phần còn lại của cùng model qua Accelerate | Kịch bản tiếng Việt, ASR đã sửa, ID giọng, cảm xúc và timecode |
| Lồng tiếng video | VieNeu v3 Turbo xử lý index chẵn | VieNeu v3 Turbo xử lý index lẻ | MP4 với video stream gốc và audio AAC tiếng Việt |

**Phân tích hình ảnh và âm thanh.** Pyannote Community-1 đối chiếu từng từ Whisper với lượt nói, tách câu khi đổi giọng và ghi mức tin cậy vào `speaker_confidence`. WAV tham chiếu ưu tiên khoảng chỉ có một giọng. YuNet phát hiện các mặt, SFace so embedding bằng cosine (`FACE_SIMILARITY`, mặc định 0.45) và giữ `face_id` trong phạm vi video. Light-ASD chấm điểm từng mặt bằng chuỗi ảnh 25 fps và âm thanh mono 16 kHz trong một lượt pyannote chỉ có một giọng. Mỗi đoạn dùng tối đa 0,96 giây và cần ít nhất 10 khung liên tục cùng cảnh. Mặt nhận phiếu khi điểm đạt 0,8 và hơn ứng viên kế tiếp ít nhất 0,2. Kết quả từng khung lấy mẫu nằm trong `active_speaker.observations`. `speaker_character_map` khóa `speaker_id` với `face_id` khi có ít nhất hai quan sát, tỷ lệ đồng thuận đạt 70%, dẫn trước ứng viên kế tiếp hai quan sát và có ít nhất gấp ba lượt bằng chứng. Các câu của speaker đó giữ cùng nhân vật. Speaker thiếu bằng chứng nhất quán mang nhãn chưa xác định. [Light-ASD, Liao và cộng sự](https://github.com/Junhua-Liao/Light-ASD)

PaddleOCR đọc hardsub thoại trên khung hội thoại và các khung lấy mẫu cách nhau hai giây. Qwen đọc nguyên văn thẻ tên, vai trò, thời gian, địa điểm và lời dẫn ở cùng các khung hình. Bộ lọc bỏ mục Qwen nhận nhầm hardsub bằng kết quả OCR tại đúng khung. `scene_text` lưu mốc quan sát và loại chữ. `perception_text.srt` hiển thị các quan sát kể cả khoảng không có thoại. Thẻ quá ngắn có thể nằm giữa hai mẫu. `perception_review.srt`, `perception_review.vtt` và `character_map.json` phục vụ đối chiếu giọng và mặt. [YuNet](https://huggingface.co/opencv/face_detection_yunet) · [SFace](https://huggingface.co/opencv/face_recognition_sface)

**Dịch lời thoại.** Model đọc từng cửa sổ tám đoạn, có thoại trước/sau, danh mục giọng mẫu và ghi chú xưng hô xuyên cửa sổ. Mỗi dòng giữ nguyên ID và timecode. Bộ kiểm tra xác nhận ID tham chiếu, số dòng, giới hạn ký tự và ngân sách âm tiết theo duration. Câu có cả thẻ cảm xúc phải dưới 220 ký tự. Model có tối đa ba lượt để sửa đầu ra sai hợp đồng.

**Lồng tiếng video.** Hai worker dùng cơ chế spawn. Mỗi worker gọi `add_voice` một lần cho mỗi giọng cần dùng, sau đó `infer_batch` theo nhóm cùng giọng, tối đa bốn câu/lô. SDK dùng chung một voice cho các câu trong một batch. Timeline trên đĩa có độ phân giải một mẫu ở 48 kHz và cộng các lượt lời chồng nhau. FFmpeg dùng `atempo` trong [0.85, 1.25], đệm phần còn thiếu, giảm nhẹ nền khi có giọng bằng sidechain compressor rồi stream-copy video. Nếu câu vẫn quá dài sau ba lần sinh, notebook báo ID và thời lượng để biên tập viên rút gọn. Giới hạn tốc độ và việc giữ trọn lời có thể khiến một câu không thể tự khớp. [VieNeu-TTS v3 Turbo SDK](https://pypi.org/project/vieneu/3.8.7/)

## Dữ liệu và khôi phục

```text
Default branch
├── .github/workflows/pipeline_orchestrator.yml
├── .env.example
├── requirements.txt
├── core/                 github_sync, telegram_notifier, jobs, batch, runtime, media, qwen, script, review
├── perception/           perception.ipynb, run_perception.py, read_subtitles.py, requirements.txt, kernel-metadata.json
├── translation/          translation.ipynb, run_translation.py, requirements.txt, kernel-metadata.json
├── synthesis/            synthesis.ipynb, run_synthesis.py, requirements.txt, kernel-metadata.json
├── tools/                submit, orchestrate, package_kernel, install_task
└── tests/

pipeline-state
└── state/
    ├── jobs.json
    └── phim-demo/
        ├── perception.json
        └── dub_script.json

Release tag phim-demo
├── source.mp4
├── no_vocals.wav
├── ref_speaker_1.wav
├── ...
└── final_dubbed_phim-demo.mp4
```

`state/jobs.json` là object có key là job ID. Mỗi record có `status`, `task`, `attempt`, phiên bản kernel và con trỏ tới các đầu ra đã công bố. Trường `task` nhận `perception`, `translation` hoặc `synthesis`. Khi tải media, notebook dùng asset ID lưu trong kịch bản. JSON kịch bản mang `schema=1`, `job_id`, `duration` tính bằng giây, bản đồ `speakers` và danh sách `segments`. Một dòng trong kịch bản lồng tiếng có dạng sau.

```json
{"id":0,"start":1.25,"end":2.75,"duration":1.5,"speaker_id":"speaker_1","corrected_asr":"Hello.","vi":"Chào em.","emotion":"","address_note":"anh-em"}
```

- Mỗi tác vụ đi qua `SUBMITTED` và `RUNNING`. Các mốc bền vững là `QUEUED`, `PERCEPTION_COMPLETED`, `TRANSLATION_COMPLETED`, `COMPLETED`. Ghi JSON dùng SHA hiện tại của Contents API và đọc lại khi xung đột. Notebook ghi trạng thái hoàn tất sau khi tải xong các đầu ra lên GitHub. Sự kiện `dub.perception.completed` kích hoạt dịch lời thoại, `dub.translation.completed` kích hoạt lồng tiếng và `dub.completed` kích hoạt gửi link Telegram. Bộ điều phối đối chiếu trạng thái và attempt khi nhận sự kiện lặp.
- Actions theo dõi version kernel trong khi Kaggle chạy, kể cả lúc cài dependencies. Giới hạn kernel là 5 giờ, job Actions là 350 phút. Bước theo dõi dùng phút Actions. Nếu workflow bị gián đoạn sau khi Kaggle hoàn tất, chạy lại với cùng mã để thu hồi output theo phiên. Lỗi được ghi vào `error` và gửi Telegram với traceback rút gọn khi lỗi phát sinh trong script.
- Với `FAILED`, sửa cấu hình hoặc dữ liệu rồi chọn **Run workflow** với cùng ID để chạy lại tác vụ gặp lỗi. Nếu notebook lồng tiếng báo câu quá dài, sửa trường `vi` của ID tương ứng trong `dub_script.json` trên branch `pipeline-state` trước khi retry. Với `PERCEPTION_COMPLETED` hoặc `TRANSLATION_COMPLETED`, manual dispatch tiếp tục từ mốc đó. Với `COMPLETED` và Telegram chưa xác nhận, manual dispatch gửi lại link. Telegram có thể nhận trùng nếu việc giao tin thành công nhưng ghi xác nhận bị gián đoạn.
- Nếu monitor bị ngắt, chạy **Run workflow** để theo dõi lại version đang chạy. Nếu runner mất kết nối đúng lúc push, kiểm tra notebook trên Kaggle. Chỉ sau khi xác nhận version cũ đã kết thúc hoặc đã hủy xong, lấy `attempt` hiện tại từ index và chạy lệnh dưới, rồi **Run workflow**. Token attempt giúp một thao tác phục hồi cũ tránh ghi đè lượt chạy mới.

```bash
python -m tools.orchestrate release-attempt --job-id phim-demo --attempt ATTEMPT_TRONG_INDEX
```

## Chạy local và kiểm thử

Trên máy hai GPU, `python -m tools.submit phim-demo ./episode.mp4 --prepare-only` chuẩn bị release và index. Đặt `JOB_ID=phim-demo` trong `.env`. Mở ba notebook từ checkout và chạy lần lượt. Mỗi notebook tự tạo môi trường Python riêng. Chế độ local dùng cùng dữ liệu GitHub và người vận hành khởi chạy từng notebook. Có thể chạy script trực tiếp từ gốc repo, trong virtualenv riêng của từng notebook, như sau.

```bash
python tools/install_task.py perception
# Cho CTranslate2 thấy cuDNN/cuBLAS của PyTorch khi chạy script trực tiếp.
export DUB_SYSTEM_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$(python -c 'import pathlib,site; print(":".join(map(str,(pathlib.Path(site.getsitepackages()[0])/"nvidia").glob("*/lib"))))'):${LD_LIBRARY_PATH:-}"
python perception/run_perception.py --local --job-id phim-demo

# Trong virtualenv dịch lời thoại
python tools/install_task.py translation
python translation/run_translation.py --local --job-id phim-demo

# Trong virtualenv lồng tiếng video
python tools/install_task.py synthesis
python synthesis/run_synthesis.py --local --job-id phim-demo
```

Bộ kiểm thử CPU dùng HTTP server local để kiểm tra upload/retry/download, mô phỏng xung đột Contents, đóng gói notebook, giới hạn bản dịch, phục hồi dispatch và xử lý timeline. Test tích hợp đi qua ba entry point với inference mô phỏng. Test media tạo MP4, chạy FFmpeg thật và đọc lại kết quả bằng ffprobe.

```bash
python -m pip install -r requirements.txt pytest nbformat numpy soundfile scipy
python -m pytest -q
```

Để kiểm chứng inference và hạ tầng thực, gửi một clip ngắn có nhiều người nói, đối chiếu transcript/OCR trong `perception.json`, kiểm tra giọng tham chiếu và xưng hô trong `dub_script.json`, sau đó nghe MP4 từ link Telegram. Chất lượng phân vai, bản dịch và giọng clone phụ thuộc nội dung phim.

## Tra cứu trên GitHub Pages

[Giao diện tra cứu](https://subelips.github.io/video-localization-ui/) đọc các bản trạng thái công khai. Khi muốn chia sẻ mã tác vụ và tiến độ, chọn **Công khai mã tác vụ và tiến độ** trong **Run workflow**, hoặc thêm `--public-status` vào lệnh `python -m tools.submit`. Lựa chọn này điều khiển hiển thị trên Pages. Dữ liệu gốc trên GitHub luôn công khai trong repo này. Dùng mã phù hợp để công bố vì Git lưu cả lịch sử.

Workflow **Sync public progress** chạy khi `state/jobs.json` thay đổi trên nhánh `pipeline-state`. Workflow đọc index mới nhất, xuất mã tác vụ, công việc hiện tại, trạng thái và thời điểm cập nhật vào repo giao diện. Khi có MP4 cuối, trang hiển thị liên kết tải từ GitHub Releases. Có thể chạy lại workflow đồng bộ bằng tay. Trang Pages cập nhật sau khi bản triển khai giao diện hoàn tất.

Khóa SSH trong Actions Secret `PUBLIC_STATUS_DEPLOY_KEY` ghép với deploy key có quyền ghi của repo giao diện. Quyền đọc index do GitHub Actions cấp cho riêng lần chạy. Notebook Kaggle không cần khóa triển khai web.
