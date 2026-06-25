# test_whisper.py
import whisper

# 모델 로드
model = whisper.load_model("small", device="cpu")

# 음성 파일 → 텍스트 변환
result = model.transcribe("test_1.m4a", language="ko")

print("변환된 텍스트:", result["text"])