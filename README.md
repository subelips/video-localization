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
- Dùng ba tài khoản hoặc ba bộ credentials Kaggle có quyền dùng GPU và Internet. CLI trong dự án dùng username cùng API token Kaggle hoặc legacy key. Mỗi notebook có slug ổn định. GitHub Actions theo dõi **đúng version** Kaggle trả về khi push.
- Máy điều khiển local dùng Python 3.11 hoặc 3.12. Máy chạy AI cần Linux x86-64, hai GPU CUDA, driver tương thích PyTorch 2.8/cu128, FFmpeg và ffprobe trên `PATH`. Chừa đĩa cho checkpoint, virtualenv, các stem PCM và timeline thoại. Notebook phân tích cài Paddle/cu126 ở virtualenv riêng.
- **Checkpoint thị giác cho tác vụ phân tích cần được chọn trước lần chạy đầu.** Notebook phân tích mặc định dùng `Qwen/Qwen3-VL-4B-Instruct`. Đặt Repository Variable `PERCEPTION_VLM_MODEL` để chọn checkpoint khác. Có thể thay bằng đường dẫn checkpoint tương thích với `AutoModelForImageTextToText` trên worker. Notebook phân tích lưu lại tên model thực dùng trong JSON. Notebook dịch luôn dùng Qwen3-VL-4B-Instruct. [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
- Đầu vào là MP4 có video stream với duration và ít nhất một audio stream. Mỗi release asset phải nhỏ hơn 2 GiB, kể cả WAV nền và MP4 cuối. Người nhận link Telegram của repo private cần đăng nhập GitHub bằng tài khoản có quyền đọc. [Giới hạn GitHub Releases](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)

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
| `HF_TOKEN` | Tuỳ chọn, dùng khi checkpoint Hugging Face yêu cầu xác thực |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Thông báo vào chat đã cho bot quyền gửi tin |

### Cấp quyền cho ba notebook Kaggle

Kaggle chạy notebook ở máy khác với Actions runner. Pipeline dùng **PyNaCl sealed box** để Actions chuyển PAT và thông tin Telegram sang đúng notebook. Mỗi phiên nhận một gói mã hóa gắn với repo, job và attempt. Worker giải mã vào môi trường của tiến trình. Credentials đăng nhập Kaggle chỉ được dùng tại nơi push kernel. [Sealed boxes](https://pynacl.readthedocs.io/en/stable/public/#nacl-public-sealedbox)

#### Tạo notebook

Dùng workflow **Prepare Kaggle notebook** để tạo notebook riêng tư ở chế độ quick save. Khi chạy từ máy local, các lệnh sau đọc thông tin xác thực của từng notebook từ `.env`.

```bash
python -m tools.orchestrate bootstrap --task perception
python -m tools.orchestrate bootstrap --task translation
python -m tools.orchestrate bootstrap --task synthesis
```

#### Tạo khóa cho notebook

Trên terminal local, chạy đoạn sau **một lần cho mỗi notebook** để tạo ba cặp khóa riêng. Giá trị private chỉ cần nhập vào Kaggle Secrets của notebook tương ứng. Giữ giá trị private ngoài repo và CI logs.

```bash
python - <<'PY'
from nacl.encoding import Base64Encoder
from nacl.public import PrivateKey
key = PrivateKey.generate()
print("Private for Kaggle:", key.encode(Base64Encoder).decode())
print("Public for Actions:", key.public_key.encode(Base64Encoder).decode())
PY
```

#### Liên kết khóa với Kaggle và GitHub

Mở từng notebook theo URL mà lệnh bootstrap in ra. Trong **Add-ons → Secrets**, thêm `DUB_WORKER_PRIVATE_KEY` và bật quyền truy cập secret cho notebook đó. Trong **Actions → Variables**, nhập public key tương ứng vào `PERCEPTION_WORKER_PUBLIC_KEY`, `TRANSLATION_WORKER_PUBLIC_KEY` hoặc `SYNTHESIS_WORKER_PUBLIC_KEY`. Nếu nhiều notebook dùng chung một tài khoản Kaggle, có thể liên kết cùng secret và đặt cùng public key cho các notebook đó. Đây là bước cấu hình một lần cho mỗi notebook. Khi thay private key, cập nhật cả public key và tạo attempt mới.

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
| Phân tích hình ảnh và âm thanh | faster-whisper large-v3 FP16 với VAD và word timestamps, sau đó htdemucs và embedding ECAPA | PaddleOCR ở ba thời điểm mỗi đoạn và Qwen-VL đọc frame hội thoại | JSON thô, WAV nền stereo và WAV tham chiếu mono cho từng giọng |
| Dịch lời thoại | Qwen3-VL-4B-Instruct FP16 | Phần còn lại của cùng model qua Accelerate | Kịch bản tiếng Việt, ASR đã sửa, ID giọng, cảm xúc và timecode |
| Lồng tiếng video | VieNeu v3 Turbo xử lý index chẵn | VieNeu v3 Turbo xử lý index lẻ | MP4 với video stream gốc và audio AAC tiếng Việt |

**Phân tích hình ảnh và âm thanh.** FFmpeg đưa audio về mốc bắt đầu của video. Whisper tạo các đoạn thoại rồi thoát tiến trình để giải phóng VRAM. Nhánh Demucs và nhánh OCR/VLM chạy song song. Demucs đọc khối audio có phần biên chồng lấn để giới hạn RAM. OCR đọc vùng 45% phía dưới frame. VLM ghi ngoại hình, biểu hiện giới tính, nhóm tuổi ước tính, cảm xúc và hành động, có thể trả về `unknown`. ECAPA gom cụm theo cosine similarity. Có thể chỉnh ngưỡng local bằng `SPEAKER_SIMILARITY` (mặc định 0.68). Mẫu tham chiếu ưu tiên đoạn 3–8 giây theo tỷ lệ năng lượng giọng/nền, mức clipping và độ tin cậy ASR. Với thoại ngắn, notebook ghép các đoạn cùng cụm. Nếu tổng vẫn dưới 3 giây, WAV được đệm yên lặng và JSON ghi rõ `source_seconds`, `padded=true`. Những giọng này có ít dữ liệu để clone.

**Dịch lời thoại.** Model đọc từng cửa sổ tám đoạn, có thoại trước/sau, danh mục giọng mẫu và ghi chú xưng hô xuyên cửa sổ. Mỗi dòng giữ nguyên ID và timecode. Bộ kiểm tra xác nhận ID tham chiếu, số dòng, giới hạn ký tự và ngân sách âm tiết theo duration. Câu có cả thẻ cảm xúc phải dưới 220 ký tự. Model có tối đa ba lượt để sửa đầu ra sai hợp đồng.

**Lồng tiếng video.** Hai worker dùng cơ chế spawn. Mỗi worker gọi `add_voice` một lần cho mỗi giọng cần dùng, sau đó `infer_batch` theo nhóm cùng giọng, tối đa bốn câu/lô. SDK dùng chung một voice cho các câu trong một batch. Timeline trên đĩa có độ phân giải một mẫu ở 48 kHz và cộng các lượt lời chồng nhau. FFmpeg dùng `atempo` trong [0.85, 1.25], đệm phần còn thiếu, giảm nhẹ nền khi có giọng bằng sidechain compressor rồi stream-copy video. Nếu câu vẫn quá dài sau ba lần sinh, notebook báo ID và thời lượng để biên tập viên rút gọn. Giới hạn tốc độ và việc giữ trọn lời có thể khiến một câu không thể tự khớp. [VieNeu-TTS v3 Turbo SDK](https://pypi.org/project/vieneu/3.8.7/)

## Dữ liệu và khôi phục

```text
Default branch
├── .github/workflows/pipeline_orchestrator.yml
├── .env.example
├── requirements.txt
├── core/                 github_sync, telegram_notifier, jobs, handoff, runtime, media, qwen, script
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
- Actions theo dõi version kernel trong khi Kaggle chạy, kể cả lúc cài dependencies. Giới hạn kernel là 5 giờ, job Actions là 350 phút. Bước theo dõi dùng phút Actions. Nếu callback bị mất sau khi ghi trạng thái, monitor có thể gửi lại. Lỗi được ghi vào `error` và gửi Telegram với traceback rút gọn khi lỗi phát sinh trong script.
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

Bộ kiểm thử CPU dùng HTTP server local để kiểm tra upload/retry/download, mô phỏng xung đột Contents, xác thực sealed box, đóng gói notebook, giới hạn bản dịch, phục hồi dispatch và xử lý timeline. Test tích hợp đi qua ba entry point với inference mô phỏng. Test media tạo MP4, chạy FFmpeg thật và đọc lại kết quả bằng ffprobe.

```bash
python -m pip install -r requirements.txt pytest nbformat numpy soundfile
python -m pytest -q
```

Để kiểm chứng inference và hạ tầng thực, gửi một clip ngắn có nhiều người nói, đối chiếu transcript/OCR trong `perception.json`, kiểm tra giọng tham chiếu và xưng hô trong `dub_script.json`, sau đó nghe MP4 từ link Telegram. Chất lượng phân vai, bản dịch và giọng clone phụ thuộc nội dung phim.

## Tra cứu trên GitHub Pages

[Giao diện tra cứu](https://subelips.github.io/video-localization-ui/) đọc các bản trạng thái công khai. Khi muốn chia sẻ mã tác vụ và tiến độ, chọn **Công khai mã tác vụ và tiến độ** trong **Run workflow**, hoặc thêm `--public-status` vào lệnh `python -m tools.submit`. Lựa chọn này được giữ lại khi thử lại cùng mã. Dùng mã phù hợp để công bố vì Git lưu cả lịch sử.

Workflow **Sync public progress** chạy khi `state/jobs.json` thay đổi trên nhánh `pipeline-state`. Workflow đọc index mới nhất, xuất mã tác vụ, công việc hiện tại, trạng thái và thời điểm cập nhật vào repo giao diện. Khi có MP4 cuối, trang hiển thị liên kết tải trên repo riêng tư. Có thể chạy lại workflow đồng bộ bằng tay. Trang Pages cập nhật sau khi bản triển khai giao diện hoàn tất.

Khóa SSH trong Actions Secret `PUBLIC_STATUS_DEPLOY_KEY` ghép với deploy key có quyền ghi của repo giao diện. Quyền đọc index do GitHub Actions cấp cho riêng lần chạy. Notebook Kaggle không cần khóa triển khai web.
