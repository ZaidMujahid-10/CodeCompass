import { API_BASE_URL } from "./apiConfig";
import type { ChatRequest, ChatResponse, ChatHistoryMessage } from "../types/chat";

export async function askQuestion(
  question: string,
  limit: number = 5,
  conversationHistory: ChatHistoryMessage[] = []
): Promise<ChatResponse> {
  const requestBody: ChatRequest = {
    question,
    limit,
    conversation_history: conversationHistory,
  };

  const response = await fetch(`${API_BASE_URL}/api/chat/ask`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(requestBody),
  });

  const data = await response.json();

  if (!response.ok) {
    const errorMessage =
      typeof data.detail === "string"
        ? data.detail
        : "Unable to generate an answer.";

    throw new Error(errorMessage);
  }

  return data as ChatResponse;
}