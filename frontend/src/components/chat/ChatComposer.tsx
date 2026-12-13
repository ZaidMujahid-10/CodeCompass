import { useState } from "react";

interface ChatComposerProps {
  onSend: (question: string) => void;
  loading: boolean;
}

function ChatComposer({ onSend, loading }: ChatComposerProps) {
  const [question, setQuestion] = useState("");

  const handleSubmit = () => {
    const trimmedQuestion = question.trim();

    if (!trimmedQuestion || loading) {
      return;
    }

    onSend(trimmedQuestion);
    setQuestion("");
  };

  return (
    <div className="composer">
      <textarea
        value={question}
        onChange={(event) => setQuestion(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            handleSubmit();
          }
        }}
        placeholder="Ask something about your documents..."
        rows={2}
        disabled={loading}
      />

      <div className="composer-bottom">
        <span>Enter to send · Shift + Enter for a new line</span>

        <button
          className="send-button"
          onClick={handleSubmit}
          disabled={!question.trim() || loading}
          aria-label="Send message"
        >
          {loading ? "..." : "↑"}
        </button>
      </div>
    </div>
  );
}

export default ChatComposer;