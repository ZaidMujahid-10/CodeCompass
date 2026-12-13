import type { ChatMessageData } from "../../types/chat";

interface ChatMessageProps {
  message: ChatMessageData;
}

function ChatMessage({ message }: ChatMessageProps) {
  const isAssistant = message.role === "assistant";

  return (
    <div className={`message-row ${message.role}`}>
      <div className="message-avatar">
        {isAssistant ? "C" : "Y"}
      </div>

      <div className="message-body">
        <div className="message-author">
          {isAssistant ? "CodeCompass" : "You"}
        </div>

        <div className="message-content">
          {message.content}
        </div>

        {isAssistant && message.citations && message.citations.length > 0 && (
          <div className="citations-section">
            <div className="citations-heading">
              Sources ({message.citations.length})
            </div>

            <div className="citation-list">
              {message.citations.map((citation) => (
                <div
                  className="citation-card"
                  key={citation.source_id}
                >
                  <span className="citation-id">
                    {citation.source_id}
                  </span>

                  <div className="citation-details">
                    <strong>{citation.filename}</strong>

                    <span>
                      {citation.page_number !== null
                        ? `Page ${citation.page_number}`
                        : "Page unavailable"}
                      {" · "}
                      {citation.chunk_index !== null
                        ? `Chunk ${citation.chunk_index}`
                        : "Chunk unavailable"}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default ChatMessage;