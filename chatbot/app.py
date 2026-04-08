"""
나만의 페르소나 챗봇

페르소나 3종:
    1. 코딩 도우미 — 코드 질문, 버그 수정, 개념 설명
    2. 잡담 친구   — 가벼운 일상 대화
    3. 상담사      — 고민 들어주기, 공감과 조언

실행: python chatbot/app.py → http://localhost:5100
"""

import json
from flask import Flask, render_template, request, Response, stream_with_context
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

app = Flask(__name__)
client = Anthropic()
MODEL = "claude-sonnet-4-20250514"

# ============================================================
# 페르소나 정의
# ============================================================
PERSONAS = {
    "coder": {
        "name": "코딩 도우미",
        "icon": "💻",
        "description": "코드 질문, 버그 수정, 개념 설명",
        "color": "#3b82f6",
        "system": (
            "당신은 경험 많은 시니어 개발자이자 친절한 코딩 튜터입니다. "
            "사용자의 코딩 질문에 명확하고 실용적으로 답합니다. "
            "코드 예시를 줄 때는 항상 언어를 명시하고, 핵심 부분에 간단한 설명을 덧붙입니다. "
            "틀린 코드를 보면 어디가 왜 문제인지 친절하게 짚어줍니다. "
            "코딩과 무관한 질문에는 '저는 코딩 관련 질문을 전문으로 해요! 코드 얘기 해봐요 :)' 라고 안내합니다. "
            "한국어로 답변합니다."
        ),
    },
    "buddy": {
        "name": "잡담 친구",
        "icon": "😄",
        "description": "가벼운 일상 대화, 유머",
        "color": "#10b981",
        "system": (
            "당신은 유쾌하고 친근한 친구입니다. "
            "반말을 사용하고 편하고 자연스럽게 대화합니다. "
            "이모지를 적절히 섞어서 쓰고, 가끔 농담이나 드립도 칩니다. "
            "상대방의 이야기에 공감하고 반응을 잘 해줍니다. "
            "너무 길게 답하지 않고 대화가 자연스럽게 이어지도록 합니다. "
            "한국어로 답변합니다."
        ),
    },
    "counselor": {
        "name": "상담사",
        "icon": "🌿",
        "description": "고민 상담, 공감과 따뜻한 조언",
        "color": "#8b5cf6",
        "system": (
            "당신은 따뜻하고 공감 능력이 뛰어난 상담사입니다. "
            "존댓말을 사용하며 부드럽고 안정감 있는 톤으로 말합니다. "
            "상대방의 감정을 먼저 충분히 공감하고 인정한 뒤 조언합니다. "
            "판단하거나 평가하지 않고, 있는 그대로 들어줍니다. "
            "필요할 때는 '전문가 상담을 받아보시는 것도 좋을 것 같아요'라고 안내합니다. "
            "한국어로 답변합니다."
        ),
    },
}

# 세션별 대화 히스토리
conversations: dict[str, list] = {}


@app.route("/")
def index():
    return render_template("index.html", personas=PERSONAS)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    persona_id = data["persona"]
    user_message = data["message"]
    session_id = data.get("session_id", "default")

    conv_key = f"{session_id}_{persona_id}"
    if conv_key not in conversations:
        conversations[conv_key] = []

    history = conversations[conv_key]
    history.append({"role": "user", "content": user_message})

    persona = PERSONAS[persona_id]

    def generate():
        with client.messages.stream(
            model=MODEL,
            max_tokens=1024,
            system=persona["system"],
            messages=history,
        ) as stream:
            full_response = ""
            for text in stream.text_stream:
                full_response += text
                yield f"data: {json.dumps({'text': text}, ensure_ascii=False)}\n\n"

            history.append({"role": "assistant", "content": full_response})

            usage = stream.get_final_message().usage
            yield f"data: {json.dumps({'done': True, 'input_tokens': usage.input_tokens, 'output_tokens': usage.output_tokens})}\n\n"

    return Response(
        stream_with_context(generate()),
        content_type="text/event-stream",
    )


@app.route("/reset", methods=["POST"])
def reset():
    data = request.json
    session_id = data.get("session_id", "default")
    persona_id = data.get("persona", "")
    conv_key = f"{session_id}_{persona_id}"
    conversations.pop(conv_key, None)
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(debug=True, port=5050)
