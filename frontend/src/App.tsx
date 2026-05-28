import { useEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart3,
  BookOpen,
  Loader2,
  MessageSquareHeart,
  Mic,
  RefreshCcw,
  Send,
  ShieldCheck,
  Square,
  Star,
} from 'lucide-react';
import {
  fetchAdminDashboard,
  getAudioStreamUrl,
  requestTextToSpeech,
  sendTextChat,
  sendVoiceSession,
  submitFeedback,
} from './api';
import type { AdminDashboardResponse, ChatResponse } from './api';

type ViewMode = 'chat' | 'admin';

interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  transcript?: string;
  audio_output_path?: string;
  audioLoading?: boolean;
  timestamp: Date;
  intent?: string;
  recommended_action?: string;
  fallback_reason?: string | null;
  kb_hit?: boolean;
  retrieval_trace_id?: string;
}

const intentLabelMap: Record<string, string> = {
  course_consult: '课程咨询',
  price_quote: '价格咨询',
  trial_diagnosis: '试听诊断',
  schedule_teacher: '排课老师',
  policy_contract: '政策合同',
  complaint: '投诉升级',
  human_or_contact: '转人工/联系方式',
  chitchat: '闲聊寒暄',
  other: '其他',
};

const feedbackCategoryLabelMap: Record<string, string> = {
  agent_ux: '智能体体验',
  course: '课程相关',
  other: '其他',
};

function App() {
  const [viewMode, setViewMode] = useState<ViewMode>('chat');
  const [messages, setMessages] = useState<Message[]>([]);
  const [inputValue, setInputValue] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [statusText, setStatusText] = useState('');
  const [conversationId, setConversationId] = useState<string | undefined>(undefined);
  const [isRecording, setIsRecording] = useState(false);
  const [feedbackStars, setFeedbackStars] = useState(5);
  const [feedbackText, setFeedbackText] = useState('');
  const [feedbackSubmitting, setFeedbackSubmitting] = useState(false);
  const [feedbackSubmittedMap, setFeedbackSubmittedMap] = useState<Record<string, boolean>>({});
  const [dashboard, setDashboard] = useState<AdminDashboardResponse | null>(null);
  const [dashboardLoading, setDashboardLoading] = useState(false);
  const [dashboardError, setDashboardError] = useState('');

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const latestAssistantMessage = useMemo(() => {
    return [...messages].reverse().find((message) => message.role === 'assistant');
  }, [messages]);

  const feedbackSubmitted = conversationId ? Boolean(feedbackSubmittedMap[conversationId]) : false;

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  useEffect(() => {
    if (viewMode === 'admin') {
      void loadDashboard();
    }
  }, [viewMode]);

  const updateAssistantAudio = (messageId: string, audioPath?: string) => {
    setMessages((prev) =>
      prev.map((msg) =>
        msg.id === messageId
          ? {
              ...msg,
              audio_output_path: audioPath,
              audioLoading: false,
            }
          : msg,
      ),
    );
  };

  const buildAssistantMessage = (res: ChatResponse, overrides?: Partial<Message>): Message => ({
    id: `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`,
    role: 'assistant',
    content: res.answer || '抱歉，我暂时没有理解这个问题。',
    transcript: res.transcript,
    audio_output_path: res.audio_output_path || undefined,
    audioLoading: !res.audio_output_path && !!res.answer && overrides?.audioLoading,
    timestamp: new Date(),
    intent: res.intent,
    recommended_action: res.recommended_action,
    fallback_reason: res.fallback_reason,
    kb_hit: res.kb_hit,
    retrieval_trace_id: res.retrieval_trace_id,
    ...overrides,
  });

  const handleSendText = async () => {
    if (!inputValue.trim() || isLoading) return;

    const userMsg: Message = {
      id: `${Date.now()}-user`,
      role: 'user',
      content: inputValue.trim(),
      timestamp: new Date(),
    };

    setMessages((prev) => [...prev, userMsg]);
    setInputValue('');
    setIsLoading(true);
    setStatusText('正在识别意图...');

    try {
      setTimeout(() => setStatusText('正在检索知识库...'), 400);
      setTimeout(() => setStatusText('正在生成回答...'), 900);

      const res = await sendTextChat(userMsg.content, conversationId);
      if (res.conversation_id) {
        setConversationId(res.conversation_id);
      }

      const assistantMsg = buildAssistantMessage(res);
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (error: any) {
      const errorMessage =
        error.response?.data?.error?.message || error.message || '抱歉，系统暂时不可用，请稍后再试。';
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}-error`,
          role: 'assistant',
          content: errorMessage,
          timestamp: new Date(),
        },
      ]);
    } finally {
      setIsLoading(false);
      setStatusText('');
    }
  };

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      const preferredMimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : MediaRecorder.isTypeSupported('audio/webm')
          ? 'audio/webm'
          : '';
      const mediaRecorder = preferredMimeType
        ? new MediaRecorder(stream, {
            mimeType: preferredMimeType,
            audioBitsPerSecond: 96000,
          })
        : new MediaRecorder(stream);

      mediaRecorderRef.current = mediaRecorder;
      audioChunksRef.current = [];

      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      mediaRecorder.onstop = async () => {
        const audioBlob = new Blob(audioChunksRef.current, {
          type: mediaRecorder.mimeType || 'audio/webm',
        });
        setIsLoading(true);
        setStatusText('正在识别语音...');

        try {
          const res = await sendVoiceSession(audioBlob, conversationId);
          if (res.conversation_id) {
            setConversationId(res.conversation_id);
          }

          const assistantMsg = buildAssistantMessage(res, {
            audioLoading: !res.audio_output_path && !!res.answer,
          });
          setMessages((prev) => [...prev, assistantMsg]);

          if (!res.audio_output_path && res.answer) {
            setStatusText('正在生成语音播报...');
            requestTextToSpeech(res.answer)
              .then((ttsRes) => {
                updateAssistantAudio(assistantMsg.id, ttsRes.audio_output_path);
              })
              .catch(() => {
                updateAssistantAudio(assistantMsg.id);
              })
              .finally(() => {
                setStatusText('');
              });
          }
        } catch (error: any) {
          const errorMessage =
            error.response?.data?.error?.message || error.message || '抱歉，语音处理失败，请稍后再试。';
          setMessages((prev) => [
            ...prev,
            {
              id: `${Date.now()}-voice-error`,
              role: 'assistant',
              content: errorMessage,
              timestamp: new Date(),
            },
          ]);
        } finally {
          setIsLoading(false);
          setStatusText('');
        }
      };

      mediaRecorder.start();
      setIsRecording(true);
    } catch (error) {
      console.error('Error accessing microphone:', error);
      alert('无法访问麦克风，请检查浏览器权限设置。');
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      mediaRecorderRef.current.stream.getTracks().forEach((track) => track.stop());
    }
  };

  const handleSubmitFeedback = async () => {
    if (!conversationId || feedbackSubmitting) return;
    setFeedbackSubmitting(true);
    try {
      await submitFeedback({
        conversation_id: conversationId,
        stars: feedbackStars,
        feedback: feedbackText.trim(),
        trigger: 'chat_panel',
      });
      setFeedbackSubmittedMap((prev) => ({ ...prev, [conversationId]: true }));
      setFeedbackText('');
      setFeedbackStars(5);
      if (viewMode === 'admin') {
        void loadDashboard();
      }
    } catch (error) {
      console.error('Error submitting feedback:', error);
      alert('满意度提交失败，请稍后再试。');
    } finally {
      setFeedbackSubmitting(false);
    }
  };

  const loadDashboard = async () => {
    setDashboardLoading(true);
    setDashboardError('');
    try {
      const data = await fetchAdminDashboard(12);
      setDashboard(data);
    } catch (error: any) {
      setDashboardError(error.response?.data?.error?.message || error.message || '数据后台加载失败。');
    } finally {
      setDashboardLoading(false);
    }
  };

  const renderStars = () => (
    <div className="flex items-center gap-2">
      {[1, 2, 3, 4, 5].map((star) => (
        <button
          key={star}
          type="button"
          onClick={() => setFeedbackStars(star)}
          className={`rounded-full p-1 transition ${
            star <= feedbackStars ? 'text-amber-500' : 'text-gray-300'
          }`}
          title={`${star} 星`}
        >
          <Star size={20} fill="currentColor" />
        </button>
      ))}
      <span className="text-sm text-gray-500">{feedbackStars} 星</span>
    </div>
  );

  const renderChatView = () => (
    <>
      <div className="flex-1 overflow-y-auto px-6 py-6 bg-gray-50/60">
        <div className="mx-auto flex h-full max-w-4xl flex-col gap-6">
          {messages.length === 0 ? (
            <div className="flex flex-1 flex-col items-center justify-center gap-4 text-center text-gray-500">
              <div className="flex h-20 w-20 items-center justify-center rounded-full border border-red-100 bg-red-50 text-4xl font-bold text-red-700 shadow-inner">
                学
              </div>
              <div className="space-y-2">
                <p className="text-lg font-semibold text-gray-700">欢迎咨询学道家教 AI 顾问</p>
                <p className="text-sm text-gray-500">你可以直接问课程、试听、价格、排课，也可以用语音提问。</p>
              </div>
              <div className="flex flex-wrap justify-center gap-2 text-sm">
                <span className="rounded-full border border-gray-200 bg-white px-3 py-1 shadow-sm">初二数学几何薄弱，怎么补？</span>
                <span className="rounded-full border border-gray-200 bg-white px-3 py-1 shadow-sm">一对一和小班怎么选？</span>
                <span className="rounded-full border border-gray-200 bg-white px-3 py-1 shadow-sm">现在有没有试听？</span>
              </div>
            </div>
          ) : (
            messages.map((msg) => (
              <div key={msg.id} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                <div className={`flex max-w-[82%] gap-3 ${msg.role === 'user' ? 'flex-row-reverse' : 'flex-row'}`}>
                  <div
                    className={`flex h-8 w-8 flex-shrink-0 items-center justify-center rounded-full text-sm font-bold ${
                      msg.role === 'user' ? 'bg-gray-900 text-white' : 'bg-red-700 text-white'
                    }`}
                  >
                    {msg.role === 'user' ? '家' : '学'}
                  </div>
                  <div
                    className={`rounded-2xl px-4 py-3 shadow-sm ${
                      msg.role === 'user'
                        ? 'rounded-tr-none bg-gray-900 text-white'
                        : 'rounded-tl-none border border-gray-200 bg-white text-gray-800'
                    }`}
                  >
                    {msg.transcript && (
                      <div className="mb-2 border-b border-gray-100 pb-2 text-sm text-gray-500">
                        <span className="font-semibold text-gray-600">语音转写：</span>
                        {msg.transcript}
                      </div>
                    )}
                    <p className="whitespace-pre-wrap leading-7">{msg.content}</p>
                    {msg.role === 'assistant' && (
                      <div className="mt-3 flex flex-wrap gap-2 text-xs text-gray-500">
                        {msg.intent && (
                          <span className="rounded-full bg-gray-100 px-2 py-1">
                            意图：{intentLabelMap[msg.intent] || msg.intent}
                          </span>
                        )}
                        {msg.recommended_action && (
                          <span className="rounded-full bg-gray-100 px-2 py-1">
                            动作：{msg.recommended_action === 'lead_capture' ? '留资回访' : '直接回答'}
                          </span>
                        )}
                        {typeof msg.kb_hit === 'boolean' && (
                          <span className="rounded-full bg-gray-100 px-2 py-1">
                            知识命中：{msg.kb_hit ? '是' : '否'}
                          </span>
                        )}
                      </div>
                    )}
                    {msg.audio_output_path && (
                      <div className="mt-3 border-t border-gray-100 pt-3">
                        <div className="mb-1 text-xs text-gray-500">语音回复已生成</div>
                        <audio controls className="h-8 w-full" src={getAudioStreamUrl(msg.audio_output_path)} />
                      </div>
                    )}
                    {msg.audioLoading && !msg.audio_output_path && (
                      <div className="mt-3 border-t border-gray-100 pt-3 text-xs text-gray-500">语音播报生成中...</div>
                    )}
                    <span className="mt-2 block text-[10px] text-gray-400">
                      {msg.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                    </span>
                  </div>
                </div>
              </div>
            ))
          )}

          {isLoading && (
            <div className="flex justify-start">
              <div className="flex max-w-[82%] gap-3">
                <div className="flex h-8 w-8 flex-shrink-0 items-center justify-center rounded-full bg-red-700 text-sm font-bold text-white">
                  学
                </div>
                <div className="flex items-center gap-3 rounded-2xl rounded-tl-none border border-gray-200 bg-white px-4 py-3 shadow-sm">
                  <Loader2 className="h-5 w-5 animate-spin text-red-600" />
                  <span className="text-sm font-medium text-gray-600">{statusText || '处理中...'}</span>
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>
      </div>

      {conversationId && latestAssistantMessage && !feedbackSubmitted && (
        <div className="border-t border-gray-200 bg-white px-6 py-4">
          <div className="mx-auto max-w-4xl rounded-2xl border border-amber-100 bg-amber-50/60 p-4">
            <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-amber-700">
              <MessageSquareHeart size={18} />
              本轮咨询体验如何？
            </div>
            <div className="mb-3">{renderStars()}</div>
            <textarea
              value={feedbackText}
              onChange={(event) => setFeedbackText(event.target.value)}
              rows={2}
              placeholder="可选填写：比如语音识别不准、课程建议不错、回答太长等。"
              className="w-full rounded-xl border border-amber-200 bg-white px-3 py-2 text-sm outline-none focus:border-amber-400"
            />
            <div className="mt-3 flex items-center justify-between">
              <p className="text-xs text-gray-500">这份反馈会进入持续运营后台，用于后续 badcase 回流和产品优化。</p>
              <button
                type="button"
                onClick={handleSubmitFeedback}
                disabled={feedbackSubmitting}
                className="rounded-xl bg-amber-500 px-4 py-2 text-sm font-semibold text-white transition hover:bg-amber-600 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {feedbackSubmitting ? '提交中...' : '提交反馈'}
              </button>
            </div>
          </div>
        </div>
      )}

      {conversationId && latestAssistantMessage && feedbackSubmitted && (
        <div className="border-t border-gray-200 bg-white px-6 py-3">
          <div className="mx-auto max-w-4xl rounded-xl border border-green-200 bg-green-50 px-4 py-3 text-sm text-green-700">
            满意度反馈已记录，后续会进入数据后台和 badcase 回流。
          </div>
        </div>
      )}

      <div className="border-t border-gray-200 bg-white px-4 py-4">
        <div className="mx-auto max-w-4xl">
          <div className="flex items-end gap-2 rounded-2xl border border-gray-300 bg-gray-50 p-2 focus-within:border-red-500 focus-within:ring-1 focus-within:ring-red-500">
            <button
              type="button"
              onClick={isRecording ? stopRecording : startRecording}
              className={`flex-shrink-0 rounded-xl p-3 transition ${
                isRecording
                  ? 'bg-red-100 text-red-600 animate-pulse'
                  : 'border border-gray-200 bg-white text-gray-500 hover:bg-red-50 hover:text-red-600'
              }`}
              title={isRecording ? '停止录音' : '语音输入'}
            >
              {isRecording ? <Square size={20} fill="currentColor" /> : <Mic size={20} />}
            </button>

            <textarea
              value={inputValue}
              onChange={(event) => setInputValue(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault();
                  void handleSendText();
                }
              }}
              placeholder={isRecording ? '正在录音...' : '输入你的问题，按 Enter 发送...'}
              className="min-h-[44px] max-h-32 flex-1 resize-none bg-transparent px-2 py-3 text-gray-800 outline-none placeholder:text-gray-400"
              rows={1}
              disabled={isRecording || isLoading}
            />

            <button
              type="button"
              onClick={() => void handleSendText()}
              disabled={!inputValue.trim() || isLoading || isRecording}
              className="flex-shrink-0 rounded-xl bg-red-700 p-3 text-white shadow-sm transition hover:bg-red-800 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Send size={20} />
            </button>
          </div>
          <div className="mt-2 text-center text-xs text-gray-400">
            学道家教 AI 顾问为演示版本，内容仅供咨询参考，复杂问题会建议留资回访。
          </div>
        </div>
      </div>
    </>
  );

  const renderAdminView = () => (
    <div className="flex-1 overflow-y-auto bg-slate-50 px-6 py-6">
      <div className="mx-auto max-w-6xl space-y-6">
        <div className="flex items-center justify-between rounded-3xl bg-white px-6 py-5 shadow-sm border border-slate-200">
          <div>
            <div className="text-xs font-semibold uppercase tracking-[0.2em] text-slate-500">Continuous Ops</div>
            <h2 className="mt-1 text-2xl font-bold text-slate-900">持续运营数据后台</h2>
            <p className="mt-1 text-sm text-slate-500">这里汇总满意度、留资回访、意图分布和最近会话，支持后续 badcase 回流。</p>
          </div>
          <button
            type="button"
            onClick={() => void loadDashboard()}
            disabled={dashboardLoading}
            className="inline-flex items-center gap-2 rounded-xl bg-slate-900 px-4 py-2 text-sm font-semibold text-white transition hover:bg-slate-800 disabled:opacity-60"
          >
            <RefreshCcw size={16} className={dashboardLoading ? 'animate-spin' : ''} />
            刷新数据
          </button>
        </div>

        {dashboardError && (
          <div className="rounded-2xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">{dashboardError}</div>
        )}

        {dashboardLoading && !dashboard ? (
          <div className="flex min-h-[320px] items-center justify-center rounded-3xl border border-slate-200 bg-white">
            <div className="flex items-center gap-3 text-slate-500">
              <Loader2 className="h-5 w-5 animate-spin" />
              正在加载后台数据...
            </div>
          </div>
        ) : (
          dashboard && (
            <>
              <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-5">
                {[
                  { label: '总会话数', value: dashboard.total_conversations },
                  { label: '今日会话', value: dashboard.today_conversations },
                  { label: '平均响应', value: `${dashboard.avg_response_time_ms} ms` },
                  { label: '知识命中率', value: `${dashboard.kb_hit_rate}%` },
                  { label: '满意度均分', value: `${dashboard.satisfaction_avg.toFixed(2)} / 5` },
                ].map((card) => (
                  <div key={card.label} className="rounded-2xl border border-slate-200 bg-white px-4 py-4 shadow-sm">
                    <div className="text-xs font-medium uppercase tracking-wide text-slate-400">{card.label}</div>
                    <div className="mt-2 text-2xl font-bold text-slate-900">{card.value}</div>
                  </div>
                ))}
              </div>

              <div className="grid gap-4 md:grid-cols-3">
                <div className="rounded-2xl border border-slate-200 bg-white px-4 py-4 shadow-sm">
                  <div className="text-sm font-semibold text-slate-900">语音会话</div>
                  <div className="mt-2 text-3xl font-bold text-slate-900">{dashboard.voice_sessions}</div>
                </div>
                <div className="rounded-2xl border border-slate-200 bg-white px-4 py-4 shadow-sm">
                  <div className="text-sm font-semibold text-slate-900">文本会话</div>
                  <div className="mt-2 text-3xl font-bold text-slate-900">{dashboard.text_sessions}</div>
                </div>
                <div className="rounded-2xl border border-slate-200 bg-white px-4 py-4 shadow-sm">
                  <div className="text-sm font-semibold text-slate-900">留资回访</div>
                  <div className="mt-2 text-3xl font-bold text-slate-900">{dashboard.lead_capture_count}</div>
                </div>
              </div>

              <div className="rounded-3xl border border-slate-200 bg-white px-6 py-5 shadow-sm">
                <div className="mb-4 text-lg font-semibold text-slate-900">意图分布</div>
                <div className="flex flex-wrap gap-3">
                  {dashboard.intent_distribution.map((item) => (
                    <div key={item.intent} className="rounded-full bg-slate-100 px-4 py-2 text-sm text-slate-700">
                      {intentLabelMap[item.intent] || item.intent}：<span className="font-semibold">{item.count}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="grid gap-6 xl:grid-cols-2">
                <section className="rounded-3xl border border-slate-200 bg-white px-6 py-5 shadow-sm">
                  <div className="mb-4 text-lg font-semibold text-slate-900">最近满意度反馈</div>
                  <div className="space-y-3">
                    {dashboard.recent_feedback.length === 0 ? (
                      <div className="text-sm text-slate-500">当前还没有满意度反馈数据。</div>
                    ) : (
                      dashboard.recent_feedback.map((item) => (
                        <div key={item.id} className="rounded-2xl border border-slate-100 bg-slate-50 px-4 py-3">
                          <div className="flex items-center justify-between gap-3">
                            <div className="text-sm font-semibold text-slate-800">
                              {item.stars} 星 · {feedbackCategoryLabelMap[item.feedback_category] || item.feedback_category}
                            </div>
                            <div className="text-xs text-slate-400">{new Date(item.created_at).toLocaleString()}</div>
                          </div>
                          <div className="mt-2 text-sm text-slate-600">
                            {item.feedback || '用户未填写文字反馈'}
                          </div>
                          <div className="mt-2 text-xs text-slate-400">
                            会话：{item.conversation_id || '未绑定'} · 触发：{item.trigger}
                          </div>
                        </div>
                      ))
                    )}
                  </div>
                </section>

                <section className="rounded-3xl border border-slate-200 bg-white px-6 py-5 shadow-sm">
                  <div className="mb-4 text-lg font-semibold text-slate-900">最近留资回访</div>
                  <div className="space-y-3">
                    {dashboard.recent_lead_captures.length === 0 ? (
                      <div className="text-sm text-slate-500">当前还没有留资回访样本。</div>
                    ) : (
                      dashboard.recent_lead_captures.map((item) => (
                        <div key={`${item.conversation_id}-${item.created_at}`} className="rounded-2xl border border-slate-100 bg-slate-50 px-4 py-3">
                          <div className="flex items-center justify-between gap-3">
                            <div className="text-sm font-semibold text-slate-800">
                              {intentLabelMap[item.intent || 'other'] || item.intent || '其他'}
                            </div>
                            <div className="text-xs text-slate-400">{new Date(item.created_at).toLocaleString()}</div>
                          </div>
                          <div className="mt-2 text-sm text-slate-600">用户：{item.user_question}</div>
                          <div className="mt-1 text-sm text-slate-500">系统：{item.assistant_response}</div>
                          <div className="mt-2 text-xs text-slate-400">
                            补采字段：{item.lead_capture_fields.length ? item.lead_capture_fields.join(' / ') : '无'}
                          </div>
                        </div>
                      ))
                    )}
                  </div>
                </section>
              </div>

              <section className="rounded-3xl border border-slate-200 bg-white px-6 py-5 shadow-sm">
                <div className="mb-4 text-lg font-semibold text-slate-900">最近会话记录</div>
                <div className="space-y-3">
                  {dashboard.recent_conversations.map((item) => (
                    <div key={`${item.trace_id}-${item.created_at}`} className="rounded-2xl border border-slate-100 bg-slate-50 px-4 py-3">
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <div className="flex flex-wrap gap-2 text-xs text-slate-500">
                          <span className="rounded-full bg-white px-2 py-1">{item.input_mode === 'voice' ? '语音' : '文本'}</span>
                          <span className="rounded-full bg-white px-2 py-1">{intentLabelMap[item.intent || 'other'] || item.intent || '其他'}</span>
                          <span className="rounded-full bg-white px-2 py-1">{item.recommended_action === 'lead_capture' ? '留资回访' : '直接回答'}</span>
                          <span className="rounded-full bg-white px-2 py-1">{item.response_time_ms} ms</span>
                        </div>
                        <div className="text-xs text-slate-400">{new Date(item.created_at).toLocaleString()}</div>
                      </div>
                      <div className="mt-2 text-sm text-slate-700">用户：{item.user_question}</div>
                      {item.transcript && <div className="mt-1 text-sm text-slate-500">转写：{item.transcript}</div>}
                      <div className="mt-1 text-sm text-slate-500">回答：{item.assistant_response}</div>
                    </div>
                  ))}
                </div>
              </section>
            </>
          )
        )}
      </div>
    </div>
  );

  return (
    <div className="flex h-screen w-full overflow-hidden bg-gray-50 font-sans text-gray-900">
      <div className="flex flex-1 flex-col bg-white shadow-xl">
        <header className="border-b border-gray-200 bg-white px-6 py-4">
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-full border-2 border-red-800 bg-red-700 text-xl font-bold text-white shadow-sm">
                学
              </div>
              <div>
                <h1 className="text-xl font-bold tracking-wide text-gray-900">学道家教 AI 顾问</h1>
                <p className="flex items-center gap-1 text-xs font-medium text-gray-500">
                  <ShieldCheck size={14} className="text-green-600" />
                  官方认证 · 值得信赖
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setViewMode('chat')}
                className={`inline-flex items-center gap-2 rounded-full px-4 py-2 text-sm font-medium transition ${
                  viewMode === 'chat' ? 'bg-red-700 text-white' : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
                }`}
              >
                <BookOpen size={16} />
                咨询页
              </button>
              <button
                type="button"
                onClick={() => setViewMode('admin')}
                className={`inline-flex items-center gap-2 rounded-full px-4 py-2 text-sm font-medium transition ${
                  viewMode === 'admin' ? 'bg-slate-900 text-white' : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
                }`}
              >
                <BarChart3 size={16} />
                数据后台
              </button>
            </div>
          </div>
        </header>

        {viewMode === 'chat' ? renderChatView() : renderAdminView()}
      </div>
    </div>
  );
}

export default App;
