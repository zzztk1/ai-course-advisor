import os

_np = (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "").strip()
for _host in ("127.0.0.1", "localhost", "::1"):
    if _host not in _np:
        _np = f"{_np},{_host}".strip(",").replace(",,", ",") if _np else _host
os.environ["NO_PROXY"] = _np
os.environ["no_proxy"] = _np

import gradio as gr
from dotenv import load_dotenv

from app.api import rag_service, tracker, voice_handler

load_dotenv()


def _render_trace_markdown(response) -> str:
    lines = [
        f"**会话ID**：`{response.conversation_id}`",
        f"**Trace ID**：`{response.retrieval_trace_id}`",
        f"**知识库命中**：`{'是' if response.kb_hit else '否'}`",
        f"**响应耗时**：`{response.response_time_ms} ms`",
        f"**建议动作**：`{'留资回访' if response.recommended_action == 'lead_capture' else '直接回答'}`",
    ]
    if response.fallback_reason:
        lines.append(f"**兜底原因**：`{response.fallback_reason}`")
    if response.lead_capture_fields:
        lines.append(f"**建议补采字段**：`{', '.join(response.lead_capture_fields)}`")
    if response.retrieval_documents:
        lines.append("")
        lines.append("### 检索片段")
        for item in response.retrieval_documents:
            distance = "N/A" if item.distance is None else f"{item.distance:.3f}"
            lines.append(
                f"- `#{item.rank}` 距离 `{distance}`：{item.content[:120].strip()}..."
            )
    return "\n".join(lines)


def text_chat(message, history, conversation_id):
    response = rag_service.text_chat(message=message, conversation_id=conversation_id or None)
    history = history or []
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": response.answer})
    return history, response.conversation_id, _render_trace_markdown(response), ""


def voice_chat(audio_path, conversation_id):
    if not audio_path:
        return "请先录制语音。", None, conversation_id, "暂无检索追踪"

    response = rag_service.voice_session(
        audio_path=audio_path,
        voice_handler=voice_handler,
        conversation_id=conversation_id or None,
    )
    display_text = (
        f"**识别文本**：{response.transcript or '（空）'}\n\n"
        f"**顾问回答**：{response.answer}"
    )
    return (
        display_text,
        response.audio_output_path,
        response.conversation_id,
        _render_trace_markdown(response),
    )


def metrics_dashboard():
    stats = tracker.get_statistics()
    summary = f"""## 数据概览

| 指标 | 数值 |
|------|------|
| 总对话数 | {stats['total_conversations']} |
| 平均响应时间 | {stats['avg_response_time_ms']} ms |
| 知识库命中率 | {stats['kb_hit_rate']}% |
| 今日对话数 | {stats['today_conversations']} |
"""
    recent_lines = ["## 最近对话"]
    for item in stats["recent_conversations"][:10]:
        recent_lines.append(
            f"- `{item.created_at}` [{item.input_mode}] "
            f"{item.user_question[:40]} -> {item.assistant_response[:60]}"
        )
    return summary, "\n".join(recent_lines)


with gr.Blocks() as demo:
    gr.Markdown(
        "# AI 实时语音家教顾问\n"
        "升级版演示台：保留原有问答体验，同时补上可追踪的后端接口与检索证据。"
    )
    with gr.Tabs():
        with gr.TabItem("文字对话"):
            conversation_id_state = gr.State("")
            chatbot = gr.Chatbot(height=520)
            trace_output = gr.Markdown(label="检索追踪")
            user_input = gr.Textbox(
                label="家长问题",
                placeholder="例如：孩子初二数学几何薄弱，适合从哪种课程开始？",
            )
            send_btn = gr.Button("发送", variant="primary")
            clear_btn = gr.Button("清空会话")

            send_btn.click(
                fn=text_chat,
                inputs=[user_input, chatbot, conversation_id_state],
                outputs=[chatbot, conversation_id_state, trace_output, user_input],
            )
            clear_btn.click(
                fn=lambda: ([], "", "暂无检索追踪"),
                outputs=[chatbot, conversation_id_state, trace_output],
            )

        with gr.TabItem("语音对话"):
            voice_conversation_id = gr.State("")
            audio_input = gr.Audio(sources=["microphone"], type="filepath", label="录制语音")
            voice_btn = gr.Button("发送语音", variant="primary")
            voice_text_output = gr.Markdown(label="语音识别与回答")
            voice_audio_output = gr.Audio(label="语音回复", type="filepath")
            voice_trace_output = gr.Markdown(label="语音检索追踪")
            voice_btn.click(
                fn=voice_chat,
                inputs=[audio_input, voice_conversation_id],
                outputs=[
                    voice_text_output,
                    voice_audio_output,
                    voice_conversation_id,
                    voice_trace_output,
                ],
            )

        with gr.TabItem("管理后台"):
            refresh_btn = gr.Button("刷新看板", variant="primary")
            metrics_output = gr.Markdown()
            recent_output = gr.Markdown()
            refresh_btn.click(
                fn=metrics_dashboard,
                outputs=[metrics_output, recent_output],
            )
            demo.load(fn=metrics_dashboard, outputs=[metrics_output, recent_output])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Soft())
