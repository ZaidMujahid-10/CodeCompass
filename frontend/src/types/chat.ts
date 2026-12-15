export interface ChatCitation {
  source_id: string;
  filename: string;
  page_number: number | null;
  chunk_index: number | null;
  document_id: string | null;
  chunk_id: string | null;
}

export interface ChatRequest {
  question: string;
  limit: number;
  conversation_history: ChatHistoryMessage[];
}

export interface ChatResponse {
  answer: string;
  citations: ChatCitation[];
  retrieved_count: number;
  retrieval_method: string;
}

export interface ChatMessageData {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: ChatCitation[];
  retrievedCount?: number;
}

export interface ChatHistoryMessage {
  role: "user" | "assistant";
  content: string;
}