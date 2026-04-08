"""
AI 일정관리 비서

일본 취업 활동 중 면접·설명회·수업·아르바이트 등
복수의 일정을 자연어로 관리할 수 있는 AI Agent입니다.

구조:
    사용자 자연어 입력
        ↓
    Claude (Tool Use)
        ↓
    도구 실행 (일정 CRUD, 충돌 검사)
        ↓
    결과 반환 → Claude 최종 답변
        ↓
    UI 일정 목록 자동 갱신

실행: python schedule_bot/app.py → http://localhost:5200
"""

import json
import uuid
from datetime import datetime, date
from pathlib import Path
from flask import Flask, render_template, request, Response, stream_with_context, jsonify
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

app = Flask(__name__)
client = Anthropic()
MODEL = "claude-sonnet-4-20250514"

# 일정 데이터 파일 경로
DATA_FILE = Path(__file__).parent / "schedules.json"

# ============================================================
# 카테고리 정의
# ============================================================
CATEGORIES = {
    "면접":   {"color": "#ef4444", "icon": "🏢"},
    "설명회": {"color": "#f97316", "icon": "📋"},
    "수업":   {"color": "#3b82f6", "icon": "📚"},
    "아르바이트": {"color": "#10b981", "icon": "💼"},
    "기타":   {"color": "#8b5cf6", "icon": "📌"},
}


# ============================================================
# 일정 데이터 관리 (JSON 파일)
# ============================================================
def load_schedules() -> list:
    if not DATA_FILE.exists():
        return []
    with open(DATA_FILE, encoding="utf-8") as f:
        return json.load(f)


def save_schedules(schedules: list):
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(schedules, f, ensure_ascii=False, indent=2)


# ============================================================
# 도구 정의 (Tool Use)
# ============================================================
TOOLS = [
    {
        "name": "add_schedule",
        "description": (
            "새로운 일정을 추가합니다. "
            "일정 추가 후 같은 날 시간이 겹치는 일정이 있으면 자동으로 알려줍니다."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "일정 제목 (예: 'Sony 1차 면접', '경영학 수업')",
                },
                "date": {
                    "type": "string",
                    "description": "날짜 (YYYY-MM-DD 형식, 예: '2026-04-10')",
                },
                "time_start": {
                    "type": "string",
                    "description": "시작 시간 (HH:MM 형식, 예: '10:00'). 종일 일정이면 '00:00'",
                },
                "time_end": {
                    "type": "string",
                    "description": "종료 시간 (HH:MM 형식, 예: '11:30'). 종일 일정이면 '23:59'",
                },
                "category": {
                    "type": "string",
                    "enum": ["면접", "설명회", "수업", "아르바이트", "기타"],
                    "description": "일정 카테고리",
                },
                "memo": {
                    "type": "string",
                    "description": "메모 (선택사항, 예: '지원서 지참, 역에서 도보 5분')",
                },
            },
            "required": ["title", "date", "time_start", "time_end", "category"],
        },
    },
    {
        "name": "list_schedules",
        "description": "특정 기간의 일정 목록을 조회합니다.",
        "input_schema": {
            "type": "object",
            "properties": {
                "date_from": {
                    "type": "string",
                    "description": "조회 시작 날짜 (YYYY-MM-DD). 생략 시 오늘부터.",
                },
                "date_to": {
                    "type": "string",
                    "description": "조회 종료 날짜 (YYYY-MM-DD). 생략 시 date_from과 동일.",
                },
                "category": {
                    "type": "string",
                    "enum": ["면접", "설명회", "수업", "아르바이트", "기타"],
                    "description": "특정 카테고리만 필터링 (선택사항)",
                },
            },
            "required": [],
        },
    },
    {
        "name": "delete_schedule",
        "description": "일정을 삭제합니다. 삭제 전 반드시 사용자에게 확인을 받으세요.",
        "input_schema": {
            "type": "object",
            "properties": {
                "schedule_id": {
                    "type": "string",
                    "description": "삭제할 일정의 ID",
                },
            },
            "required": ["schedule_id"],
        },
    },
    {
        "name": "update_schedule",
        "description": "기존 일정을 수정합니다. 변경할 항목만 전달하면 됩니다.",
        "input_schema": {
            "type": "object",
            "properties": {
                "schedule_id": {
                    "type": "string",
                    "description": "수정할 일정의 ID",
                },
                "title": {"type": "string", "description": "새 제목"},
                "date": {"type": "string", "description": "새 날짜 (YYYY-MM-DD)"},
                "time_start": {"type": "string", "description": "새 시작 시간 (HH:MM)"},
                "time_end": {"type": "string", "description": "새 종료 시간 (HH:MM)"},
                "category": {
                    "type": "string",
                    "enum": ["면접", "설명회", "수업", "아르바이트", "기타"],
                },
                "memo": {"type": "string", "description": "새 메모"},
            },
            "required": ["schedule_id"],
        },
    },
    {
        "name": "check_conflicts",
        "description": "특정 날짜·시간대에 겹치는 일정이 있는지 확인합니다.",
        "input_schema": {
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "확인할 날짜 (YYYY-MM-DD)"},
                "time_start": {"type": "string", "description": "시작 시간 (HH:MM)"},
                "time_end": {"type": "string", "description": "종료 시간 (HH:MM)"},
            },
            "required": ["date", "time_start", "time_end"],
        },
    },
]


# ============================================================
# 도구 실행 함수
# ============================================================
def execute_tool(name: str, tool_input: dict) -> str:
    schedules = load_schedules()

    if name == "add_schedule":
        new_id = str(uuid.uuid4())[:8]
        schedule = {
            "id": new_id,
            "title": tool_input["title"],
            "date": tool_input["date"],
            "time_start": tool_input["time_start"],
            "time_end": tool_input["time_end"],
            "category": tool_input["category"],
            "memo": tool_input.get("memo", ""),
            "created_at": datetime.now().isoformat(),
        }
        schedules.append(schedule)
        save_schedules(schedules)

        # 충돌 확인
        conflicts = _find_conflicts(schedules, tool_input["date"],
                                    tool_input["time_start"], tool_input["time_end"],
                                    exclude_id=new_id)
        result = {"status": "success", "schedule": schedule}
        if conflicts:
            result["conflicts"] = conflicts
        return json.dumps(result, ensure_ascii=False)

    elif name == "list_schedules":
        today = date.today().isoformat()
        date_from = tool_input.get("date_from", today)
        date_to = tool_input.get("date_to", date_from)
        category = tool_input.get("category")

        filtered = [
            s for s in schedules
            if date_from <= s["date"] <= date_to
            and (category is None or s["category"] == category)
        ]
        filtered.sort(key=lambda s: (s["date"], s["time_start"]))

        return json.dumps({"schedules": filtered, "count": len(filtered)}, ensure_ascii=False)

    elif name == "delete_schedule":
        sid = tool_input["schedule_id"]
        target = next((s for s in schedules if s["id"] == sid), None)
        if not target:
            return json.dumps({"status": "error", "message": f"ID '{sid}' 일정을 찾을 수 없습니다."}, ensure_ascii=False)
        schedules = [s for s in schedules if s["id"] != sid]
        save_schedules(schedules)
        return json.dumps({"status": "success", "deleted": target}, ensure_ascii=False)

    elif name == "update_schedule":
        sid = tool_input["schedule_id"]
        target = next((s for s in schedules if s["id"] == sid), None)
        if not target:
            return json.dumps({"status": "error", "message": f"ID '{sid}' 일정을 찾을 수 없습니다."}, ensure_ascii=False)

        fields = ["title", "date", "time_start", "time_end", "category", "memo"]
        for field in fields:
            if field in tool_input:
                target[field] = tool_input[field]
        target["updated_at"] = datetime.now().isoformat()
        save_schedules(schedules)
        return json.dumps({"status": "success", "schedule": target}, ensure_ascii=False)

    elif name == "check_conflicts":
        conflicts = _find_conflicts(schedules, tool_input["date"],
                                    tool_input["time_start"], tool_input["time_end"])
        if conflicts:
            return json.dumps({"has_conflict": True, "conflicts": conflicts}, ensure_ascii=False)
        return json.dumps({"has_conflict": False}, ensure_ascii=False)

    return json.dumps({"status": "error", "message": f"알 수 없는 도구: {name}"}, ensure_ascii=False)


def _find_conflicts(schedules, date, time_start, time_end, exclude_id=None):
    """시간 겹침 확인"""
    conflicts = []
    for s in schedules:
        if s["date"] != date:
            continue
        if exclude_id and s["id"] == exclude_id:
            continue
        # 시간 겹침: new_start < exist_end AND new_end > exist_start
        if time_start < s["time_end"] and time_end > s["time_start"]:
            conflicts.append(s)
    return conflicts


# ============================================================
# 시스템 프롬프트
# ============================================================
SYSTEM_PROMPT = f"""당신은 친절하고 유능한 AI 일정관리 비서입니다.
일본 취업 활동 중인 사용자의 면접, 설명회, 학교 수업, 아르바이트 등 다양한 일정을 관리합니다.

오늘 날짜: {date.today().strftime("%Y년 %m월 %d일 (%A)")}

역할:
- 사용자가 자연어로 말하면 적절한 도구를 사용해 일정을 관리합니다
- 일정 추가 시 시간 충돌이 있으면 반드시 알려줍니다
- 일정 삭제 시 어떤 일정인지 확인 후 삭제합니다
- 가까운 중요 일정(면접, 설명회)은 먼저 언급해줍니다
- 한국어로 친근하게 답변합니다

카테고리: 면접 / 설명회 / 수업 / 아르바이트 / 기타
날짜 형식: YYYY-MM-DD (예: 2026-04-10)
시간 형식: HH:MM (예: 10:00, 14:30)
"""

# 대화 히스토리 (세션 단위)
conversations: dict[str, list] = {}


# ============================================================
# 라우트
# ============================================================
@app.route("/")
def index():
    return render_template("index.html", categories=CATEGORIES)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_message = data["message"]
    session_id = data.get("session_id", "default")

    if session_id not in conversations:
        conversations[session_id] = []

    history = conversations[session_id]
    history.append({"role": "user", "content": user_message})

    def generate():
        tool_calls_log = []

        for _ in range(10):
            response = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=history,
            )

            # 최종 텍스트 응답
            if response.stop_reason == "end_turn":
                text = next((b.text for b in response.content if b.type == "text"), "")
                history.append({"role": "assistant", "content": text})
                yield f"data: {json.dumps({'text': text, 'tool_calls': tool_calls_log}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'done': True, 'input_tokens': response.usage.input_tokens, 'output_tokens': response.usage.output_tokens})}\n\n"
                break

            # 도구 호출 처리
            if response.stop_reason == "tool_use":
                history.append({"role": "assistant", "content": response.content})

                tool_results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue

                    result = execute_tool(block.name, block.input)
                    tool_calls_log.append({
                        "name": block.name,
                        "input": block.input,
                        "result": result,
                    })

                    # 도구 실행 중임을 실시간으로 알림
                    yield f"data: {json.dumps({'tool_running': block.name, 'tool_input': block.input}, ensure_ascii=False)}\n\n"

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })

                history.append({"role": "user", "content": tool_results})

    return Response(stream_with_context(generate()), content_type="text/event-stream")


@app.route("/schedules")
def get_schedules():
    """프론트엔드 일정 목록 갱신용 API"""
    schedules = load_schedules()
    schedules.sort(key=lambda s: (s["date"], s["time_start"]))
    return jsonify({"schedules": schedules, "categories": CATEGORIES})


@app.route("/reset", methods=["POST"])
def reset():
    session_id = request.json.get("session_id", "default")
    conversations.pop(session_id, None)
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(debug=True, port=8080, use_reloader=False)
