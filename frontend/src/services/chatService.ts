import type { ChatRequest, ChatResponse } from "../types/chat";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

export async function askQuestion(
  question: string,
  limit: number = 5
): Promise<ChatResponse> {
  const requestBody: ChatRequest = {
    question,
    limit,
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