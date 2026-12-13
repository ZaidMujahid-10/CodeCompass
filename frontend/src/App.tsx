import { useState } from "react";

import Sidebar from "./components/layout/Sidebar";
import ChatComposer from "./components/chat/ChatComposer";
import ChatMessage from "./components/chat/ChatMessage";

import { askQuestion } from "./services/chatService";

import type { ChatMessageData } from "./types/chat";

import "./App.css";

const suggestedQuestions = [
  {
    title: "Resume and experience",
    question: "Summarize my professional experience and technical skills.",
  },
  {
    title: "Angular migration",
    question:
      "What were my contributions to the Angular 17 to Angular 19 migration?",
  },
  {
    title: "System design",
    question: "Explain the High Level Design topics in my notes.",
  },
  {
    title: "Backend engineering",
    question: "Which backend technologies and databases have I used?",
  },
];

function App() {
  const [messages, setMessages] = useState<ChatMessageData[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSend = async (question: string) => {
    if (loading || !question.trim()) {
      return;
    }

    const userMessage: ChatMessageData = {
      id: `${Date.now()}-user`,
      role: "user",
      content: question,
    };

    setMessages((previous) => [...previous, userMessage]);
    setLoading(true);
    setError(null);

    try {
      const response = await askQuestion(question);

      const assistantMessage: ChatMessageData = {
        id: `${Date.now()}-assistant`,
        role: "assistant",
        content: response.answer,
        citations: response.citations,
        retrievedCount: response.retrieved_count,
      };

      setMessages((previous) => [...previous, assistantMessage]);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Something went wrong. Please try again."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleNewChat = () => {
    setMessages([]);
    setError(null);
  };

  return (
    <div className="app-shell">
      <Sidebar onNewChat={handleNewChat} disabled={loading} />

      <main className="main-panel">
        <header className="topbar">
          <div>
            <h1>Knowledge Assistant</h1>
            <span>Ask questions across your documents</span>
          </div>

          <div className="topbar-status">
            <span className="status-indicator" />
            RAG Engine
          </div>
        </header>

        <section className="chat-area">
          {messages.length === 0 ? (
            <div className="welcome-screen">
              <div className="welcome-icon">✳</div>

              <span className="welcome-eyebrow">
                YOUR PERSONAL DEVELOPER KNOWLEDGE BASE
              </span>

              <h2>
                Your knowledge,
                <br />
                <span>connected.</span>
              </h2>

              <p className="welcome-description">
                Ask questions about your resume, technical notes,
                documentation and projects. Get grounded answers
                with references to your original documents.
              </p>

              <div className="suggestions">
                <div className="suggestions-heading">
                  <span>TRY ASKING</span>
                  <span>Suggested questions</span>
                </div>

                <div className="suggestion-grid">
                  {suggestedQuestions.map((item) => (
                    <button
                      key={item.title}
                      className="suggestion-card"
                      onClick={() => handleSend(item.question)}
                      disabled={loading}
                    >
                      <span>{item.title}</span>
                      <p>{item.question}</p>
                      <span className="suggestion-arrow">↗</span>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="messages-list">
              {messages.map((message) => (
                <ChatMessage key={message.id} message={message} />
              ))}

              {loading && (
                <div className="loading-message">
                  <div className="message-avatar">C</div>

                  <div>
                    <strong>CodeCompass</strong>
                    <p>Searching your documents and generating an answer...</p>
                    <div className="loading-dots">
                      <span />
                      <span />
                      <span />
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        <div className="chat-footer">
          {error && (
            <div className="error-message">
              {error}
            </div>
          )}

          <ChatComposer
            onSend={handleSend}
            loading={loading}
          />

          <p className="footer-disclaimer">
            Answers are generated using your documents. Verify important
            information against the cited sources.
          </p>
        </div>
      </main>
    </div>
  );
}

export default App;