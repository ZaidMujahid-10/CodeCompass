import type { ChatMessageData } from "../../types/chat";
import { API_BASE_URL } from "../../services/apiConfig";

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
              {message.citations.map((citation) => {
                const baseUrl = API_BASE_URL.replace(/\/$/, "");

                const pdfPage =
                  citation.filename.toLowerCase().endsWith(".pdf") &&
                  citation.page_number !== null
                    ? `#page=${citation.page_number}`
                    : "";

                const citationUrl = citation.document_id
                  ? `${baseUrl}/api/documents/${encodeURIComponent(
                      citation.document_id
                    )}/file${pdfPage}`
                  : null;

                const citationContent = (
                  <>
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

                    {citationUrl && (
                      <span className="citation-open-icon" aria-hidden="true">
                        ↗
                      </span>
                    )}
                  </>
                );

                return citationUrl ? (
                  <a
                    className="citation-card"
                    key={citation.source_id}
                    href={citationUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    title={`Open ${citation.filename}`}
                  >
                    {citationContent}
                  </a>
                ) : (
                  <div
                    className="citation-card"
                    key={citation.source_id}
                  >
                    {citationContent}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default ChatMessage;