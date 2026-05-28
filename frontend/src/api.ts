import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

export interface ChatResponse {
  conversation_id: string;
  intent: string;
  answer: string;
  retrieval_trace_id?: string;
  kb_hit?: boolean;
  recommended_action?: string;
  lead_capture_fields?: string[];
  fallback_reason?: string | null;
  model_variant?: string;
  dense_weight_used?: number;
  transcript?: string;
  audio_output_path?: string | null;
  response_time_ms?: number;
  timing_breakdown?: Record<string, number>;
}

export interface TextToSpeechResponse {
  audio_output_path?: string;
  response_time_ms?: number;
}

export interface FeedbackSubmitRequest {
  conversation_id?: string;
  stars: number;
  feedback?: string;
  trigger?: string;
  feedback_category?: 'agent_ux' | 'course' | 'other';
}

export interface FeedbackSubmitResponse {
  success: boolean;
  feedback_id: number;
  conversation_id?: string;
  feedback_count: number;
  avg_stars: number;
  feedback_category: 'agent_ux' | 'course' | 'other';
}

export interface AdminIntentBucket {
  intent: string;
  count: number;
}

export interface AdminFeedbackItem {
  id: number;
  conversation_id?: string;
  created_at: string;
  stars: number;
  feedback: string;
  trigger: string;
  feedback_category: 'agent_ux' | 'course' | 'other';
}

export interface AdminLeadCaptureItem {
  conversation_id: string;
  created_at: string;
  intent?: string;
  user_question: string;
  assistant_response: string;
  fallback_reason?: string | null;
  lead_capture_fields: string[];
}

export interface AdminConversationItem {
  conversation_id: string;
  created_at: string;
  input_mode: string;
  intent?: string;
  user_question: string;
  transcript?: string | null;
  assistant_response: string;
  kb_hit: boolean;
  response_time_ms: number;
  trace_id: string;
  fallback_reason?: string | null;
  recommended_action: string;
}

export interface AdminDashboardResponse {
  total_conversations: number;
  avg_response_time_ms: number;
  kb_hit_rate: number;
  today_conversations: number;
  satisfaction_count: number;
  satisfaction_avg: number;
  lead_capture_count: number;
  voice_sessions: number;
  text_sessions: number;
  intent_distribution: AdminIntentBucket[];
  recent_feedback: AdminFeedbackItem[];
  recent_lead_captures: AdminLeadCaptureItem[];
  recent_conversations: AdminConversationItem[];
}

export const getAudioStreamUrl = (audioPath: string): string =>
  `${API_BASE_URL}/api/audio?path=${encodeURIComponent(audioPath)}`;

export const sendTextChat = async (message: string, conversationId?: string): Promise<ChatResponse> => {
  const response = await axios.post(`${API_BASE_URL}/api/text-chat`, {
    message,
    conversation_id: conversationId,
  });
  return response.data;
};

export const sendVoiceSession = async (audioBlob: Blob, conversationId?: string): Promise<ChatResponse> => {
  const formData = new FormData();
  formData.append('audio', audioBlob, 'recording.webm');
  formData.append('generate_audio', 'false');
  if (conversationId) {
    formData.append('conversation_id', conversationId);
  }

  const response = await axios.post(`${API_BASE_URL}/api/voice-session`, formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });
  return response.data;
};

export const requestTextToSpeech = async (text: string): Promise<TextToSpeechResponse> => {
  const response = await axios.post(`${API_BASE_URL}/api/text-to-speech`, {
    text,
  });
  return response.data;
};

export const submitFeedback = async (
  payload: FeedbackSubmitRequest,
): Promise<FeedbackSubmitResponse> => {
  const response = await axios.post(`${API_BASE_URL}/api/feedback`, payload);
  return response.data;
};

export const fetchAdminDashboard = async (limit = 12): Promise<AdminDashboardResponse> => {
  const response = await axios.get(`${API_BASE_URL}/api/admin/dashboard`, {
    params: { limit },
  });
  return response.data;
};
