# 🎙️ Audio → Text → Image 파이프라인

> 음성을 입력하면 **텍스트로 변환 → 프롬프트 강화 → 이미지 생성 → 유사도 검증**까지 한 번에 처리하는 멀티모달 파이프라인
> *Speak, and get an AI-generated image back — a Whisper → GPT → gpt-image-1 → CLIP multimodal pipeline.*

딥러닝 기말 프로젝트로, 서로 다른 4개의 AI 모델을 하나의 흐름으로 연결해 직접 구현했습니다.

---

## 🔁 파이프라인 구조

```
🎤 음성(.m4a/마이크)
      │
      ▼
[1] Whisper (small)        음성 → 한국어 텍스트 (STT)
      │
      ▼
[2] GPT-4o-mini            한국어 → 영어 이미지 프롬프트로 번역·강화
      │
      ▼
[3] gpt-image-1           프롬프트 → 1024×1024 이미지 생성
      │
      ▼
[4] CLIP (ViT-B/32)       생성 이미지와 원문의 유사도(%) 검증
```

각 단계의 처리 시간과 CLIP 유사도를 함께 출력해, 결과를 **수치로 확인**할 수 있습니다.

---

## ✨ 주요 기능

| 기능 | 설명 |
|---|---|
| 🎙️ 음성 인식 | Whisper로 한국어 음성을 텍스트로 변환 (마이크·파일 업로드 지원) |
| 🤖 프롬프트 강화 | GPT-4o-mini로 한국어를 영어 이미지 프롬프트로 변환 |
| 🎨 스타일 선택 | 사실적 / 만화풍 / 수채화 중 선택 |
| 🖼️ 이미지 생성 | gpt-image-1로 1024×1024 이미지 생성 |
| 🔍 유사도 검증 | CLIP으로 생성 이미지와 원문의 일치도를 % 로 측정 |
| 🖥️ 웹 UI | Gradio 기반 인터페이스로 브라우저에서 바로 실행 |

---

## 🧪 핵심 실험 — CLIP의 한국어 취약성 발견

파이프라인을 만들던 중, **CLIP의 이미지–텍스트 유사도가 한국어에서 비정상적으로 동작**하는 문제를 발견했습니다.

| 입력 | CLIP 유사도 |
|---|---|
| 올바른 설명 (한국어) | **3.2%** ❌ |
| 무관한 설명 (한국어) | **77.1%** ❌ |
| 올바른 설명 (영어 번역 후) | **100%** ✅ |

→ 원인은 **CLIP이 영어 중심으로 학습**되어 한국어에 취약하다는 것이었고, 동일 문장을 영어로 번역해 검증하자 정확도가 회복됐습니다.
이를 통해 **GPT 번역 단계가 단순 편의가 아니라 시스템 정확도를 좌우하는 필수 요소**임을 수치로 입증했습니다.

---

## 🛠 기술 스택

- **STT:** OpenAI Whisper (`small`, CPU)
- **LLM:** OpenAI GPT-4o-mini (프롬프트 번역·강화)
- **이미지 생성:** OpenAI gpt-image-1
- **유사도 검증:** CLIP (`openai/clip-vit-base-patch32`, PyTorch / Transformers)
- **UI:** Gradio
- **언어:** Python

---

## 🚀 실행 방법

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 환경 변수 설정 (.env.example을 복사해 .env로 만들고 키 입력)
cp .env.example .env
#   .env 안에 본인의 OpenAI API 키를 넣으세요

# 3. 앱 실행
python app.py
#   실행 후 안내되는 로컬 주소(예: http://127.0.0.1:7860)를 브라우저에서 열기
```

> ⚠️ **API 키 주의:** `.env` 파일은 절대 깃헙에 올리지 마세요. (`.gitignore`로 제외돼 있습니다.)
> Whisper와 CLIP 모델은 최초 실행 시 자동 다운로드됩니다.

---

## 📁 파일 구조

```
audio_to_image/
├── app.py             # 전체 파이프라인 + Gradio UI
├── test_whisper.py    # Whisper 단독 테스트 스크립트
├── test_dalle.py      # 이미지 생성 단독 테스트 스크립트
├── requirements.txt   # 의존성 목록
├── .env.example       # 환경 변수 예시 (키 값은 비어 있음)
├── .gitignore         # .env 등 제외 설정
├── test_1.m4a         # 샘플 음성 (선택)
└── output.png         # 샘플 생성 이미지 (선택)
```

---

## 👤 만든 사람

**이서빈 (westkong)** · 가톨릭대학교 인공지능학과
GitHub: [@westkong](https://github.com/westkong)
