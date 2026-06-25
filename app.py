# app.py
import gradio as gr
import whisper
from openai import OpenAI
from dotenv import load_dotenv
import os
import base64
from PIL import Image
from io import BytesIO
import torch
from transformers import CLIPProcessor, CLIPModel
import time

load_dotenv()

# 모델 초기화
print("모델 로딩 중...")
stt_model = whisper.load_model("small", device="cpu")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
print("모든 모델 로딩 완료!")

def enhance_prompt(text):
    """GPT로 이미지 생성용 프롬프트 강화"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": f"Convert this Korean text into an optimized English image generation prompt. Return only the prompt:\n{text}"
        }]
    )
    return response.choices[0].message.content

def calculate_similarity(image, text):
    """CLIP으로 이미지-텍스트 유사도 계산"""
    inputs = clip_processor(
        text=[text],
        images=image,
        return_tensors="pt",
        padding=True
    )
    with torch.no_grad():
        outputs = clip_model(**inputs)
    
    score = outputs.logits_per_image[0][0].item()
    # 0~100% 범위로 정규화
    similarity = min(max((score / 100) * 100, 0), 100)
    return round(similarity, 1)

def pipeline(audio_path, style):
    if audio_path is None:
        return "오디오를 입력해주세요.", "", None, ""

    # Step 1: Whisper - 음성 → 텍스트
    t0 = time.time()
    result = stt_model.transcribe(audio_path, language="ko")
    transcript = result["text"].strip()
    stt_time = round(time.time() - t0, 1)

    # Step 2: GPT - 프롬프트 강화
    t1 = time.time()
    enhanced_prompt = enhance_prompt(transcript)
    if style == "만화풍":
        enhanced_prompt += ", comic book style, illustration"
    elif style == "수채화":
        enhanced_prompt += ", watercolor painting style"
    elif style == "사실적":
        enhanced_prompt += ", photorealistic, high quality"
    gpt_time = round(time.time() - t1, 1)

    # Step 3: gpt-image-1 - 이미지 생성
    t2 = time.time()
    response = client.images.generate(
        model="gpt-image-1",
        prompt=enhanced_prompt,
        size="1024x1024",
        n=1
    )
    image_data = base64.b64decode(response.data[0].b64_json)
    image = Image.open(BytesIO(image_data))
    gen_time = round(time.time() - t2, 1)

    # Step 4: CLIP - 유사도 검증
    similarity = calculate_similarity(image, transcript)

    info = (
        f"🎙️ Whisper 인식: {stt_time}초\n"
        f"🤖 GPT 프롬프트 강화: {gpt_time}초\n"
        f"🎨 이미지 생성: {gen_time}초\n"
        f"🔍 CLIP 유사도: {similarity}%"
    )

    return transcript, enhanced_prompt, image, info

# UI
with gr.Blocks(title="Audio → Image", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎙️ Audio → Text → Image")
    gr.Markdown("Whisper + GPT + gpt-image-1 + CLIP 파이프라인")

    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="음성 입력"
            )
            style_select = gr.Radio(
                ["사실적", "만화풍", "수채화"],
                value="사실적",
                label="이미지 스타일"
            )
            run_btn = gr.Button("실행", variant="primary")

        with gr.Column():
            text_output = gr.Textbox(label="Whisper 인식 텍스트")
            prompt_output = gr.Textbox(label="GPT 강화 프롬프트")
            image_output = gr.Image(label="생성된 이미지")
            info_output = gr.Textbox(label="처리 정보", lines=4)

    run_btn.click(
        fn=pipeline,
        inputs=[audio_input, style_select],
        outputs=[text_output, prompt_output, image_output, info_output]
    )

if __name__ == "__main__":
    demo.launch()