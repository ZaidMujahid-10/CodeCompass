import { useRef, type ChangeEvent } from "react";

import type { DocumentSummary } from "../../types/document";

interface SidebarProps {
  onNewChat: () => void;
  disabled: boolean;

  documents: DocumentSummary[];
  documentsLoading: boolean;

  isUploading: boolean;
  uploadProgress: number;

  documentsError: string | null;
  uploadError: string | null;
  uploadMessage: string | null;

  onUpload: (file: File) => void;
}

function Sidebar({
  onNewChat,
  disabled,
  documents,
  documentsLoading,
  isUploading,
  uploadProgress,
  documentsError,
  uploadError,
  uploadMessage,
  onUpload,
}: SidebarProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileSelection = (
    event: ChangeEvent<HTMLInputElement>
  ) => {
    const file = event.target.files?.[0];

    if (file) {
      onUpload(file);
    }

    // Allows selecting the same file again after an upload failure.
    event.target.value = "";
  };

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

      <section className="sidebar-documents">
        <div className="documents-header">
          <div>
            <span className="sidebar-heading">YOUR DOCUMENTS</span>
            <span className="document-count">
              {documents.length}
            </span>
          </div>

          <button
            className="upload-document-button"
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading}
            title="Upload a document"
          >
            <span className="upload-icon">＋</span>
            <span className="upload-label">Upload</span>
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.md,.txt"
            hidden
            onChange={handleFileSelection}
          />
        </div>

        <div className="document-list">
          {documentsLoading ? (
            <p className="document-empty">Loading documents...</p>
          ) : documents.length === 0 ? (
            <p className="document-empty">
              No documents uploaded yet.
            </p>
          ) : (
            documents.map((document) => (
              <div
                className="document-item"
                key={document.document_id}
                title={document.filename}
              >
                <div className="document-file-icon">
                  {document.file_type.toUpperCase()}
                </div>

                <div className="document-information">
                  <strong>{document.filename}</strong>

                  <span>
                    {document.chunk_count} chunks
                  </span>
                </div>
              </div>
            ))
          )}
        </div>

        {isUploading && (
          <div className="upload-progress-container">
            <div className="upload-progress-text">
              <span>Uploading and processing document...</span>
              <span>{uploadProgress}%</span>
            </div>

            <div
              className="upload-progress-track"
              role="progressbar"
              aria-valuenow={uploadProgress}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <div
                className="upload-progress-fill"
                style={{ width: `${uploadProgress}%` }}
              />
            </div>
          </div>
        )}

        {uploadMessage && (
          <p className="upload-success">{uploadMessage}</p>
        )}

        {uploadError && (
          <p className="upload-error">{uploadError}</p>
        )}

        {documentsError && (
          <p className="upload-error">{documentsError}</p>
        )}
      </section>

      <div className="sidebar-bottom">
        <div className="knowledge-status">
          <div className="status-indicator" />

          <div>
            <strong>Knowledge base</strong>
            <span>
              {documents.length} documents available
            </span>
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