interface SidebarProps {
  onNewChat: () => void;
  disabled: boolean;
}

function Sidebar({ onNewChat, disabled }: SidebarProps) {
  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="brand-icon">C</div>

        <div>
          <h2>CodeCompass</h2>
          <span>Developer Knowledge AI</span>
        </div>
      </div>

      <button className="new-chat-button" onClick={onNewChat} disabled={disabled}>
        <span>＋</span>
        New conversation
      </button>

      <div className="sidebar-section">
        <span className="sidebar-heading">WORKSPACE</span>

        <div className="sidebar-item active">
          <span>⌘</span>
          <span>Chat</span>
        </div>
      </div>

      <div className="sidebar-bottom">
        <div className="knowledge-status">
          <div className="status-indicator" />

          <div>
            <strong>Knowledge base</strong>
            <span>Ready for questions</span>
          </div>
        </div>

        <div className="sidebar-footer">
          Built with React, FastAPI and Gemini
        </div>
      </div>
    </aside>
  );
}

export default Sidebar;