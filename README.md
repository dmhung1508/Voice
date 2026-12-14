# Cohere Transcribe 2.0 · tích hợp API

Python 3.11, FFmpeg trong PATH. Cài Torch và TorchAudio cùng bản 2.8.0
cho CPU hoặc CUDA tương ứng, rồi chạy pip install -r requirements.txt.
Transformers được ghim tại commit dùng khi benchmark.

Tải model về thư mục local bằng Hugging Face CLI:
```sh
hf download CohereLabs/cohere-transcribe-2.0 --revision 48365bd792a8542f8a833ee468c261106a9dc80d --local-dir ./model
```

Thử với file của bên tích hợp:
```sh
python transcribe.py sample.wav --model-dir ./model --device cpu --timestamps
```

API khởi tạo CohereTranscriber một lần mỗi worker và gọi transcribe(Path(...)).
Trả text và duration_seconds. Nếu bật timestamps=True, trả thêm alignment.chunks
có text và timestamp tính bằng giây. Model tự chia rồi ghép audio dài.
Endpoint HTTP, giới hạn upload và kiểm soát truy cập do bên tích hợp cấu hình.
Model xử lý tại máy chủ API.

## Phân người nói và so giọng qua nhiều file

Tải model riêng cho hai bước này:
```sh
hf download nvidia/Nemotron-3-Diarization --local-dir ./nemotron
hf download welcomyou/campplus-3dspeaker-200k-onnx campplus_cn_en_common_200k.onnx --local-dir ./campp
```

```python
from pathlib import Path
from transcribe import CohereTranscriber, load_audio
from speakers import Embeddings, NemotronDiarizer, match_recordings, transcribe_with_speakers

asr = CohereTranscriber('./model')
diar = NemotronDiarizer(Path('./nemotron'))
first = Path('call1.wav')
second = Path('call2.wav')
result = transcribe_with_speakers(first, asr, diar)
samples = load_audio(first)
other = load_audio(second)
groups = match_recordings(
    {'call1': (samples, result['speaker_segments']), 'call2': (other, diar.diarize(other))},
    Embeddings(Path('./campp/campplus_cn_en_common_200k.onnx')),
)
```

speaker_turns dùng nhãn A, B, C trong từng cuộc gọi. overlap và unknown là các
trạng thái cần nghe đối chiếu. Giọng giống nhau qua nhiều file là nhóm dự đoán,
và cần nghe đối chiếu trước khi kết luận danh tính. Nếu thiếu tiếng nói riêng
hoặc thiếu giọng đối chứng ở một trong hai file, kết quả sẽ để giọng ở mục
`unmatched`. `clusters` chứa các nhóm vượt ngưỡng cùng điểm so sánh.
