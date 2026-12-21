
import { useState } from "react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

function App() {
  const [file, setFile] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      content:
        "Hello! I'm HiveMind, your AI document assistant. Upload a PDF and ask me anything about its contents.",
    },
  ]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);

  const handleUpload = async () => {
    if (!file) return;

    setUploading(true);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${API_URL}/upload`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Upload failed");
      }

      setDocuments((prev) => [...prev, data.filename]);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Successfully uploaded **${data.filename}**. I processed ${data.total_pages} pages and created ${data.total_chunks} searchable chunks. You can now ask me questions!`,
        },
      ]);

      setFile(null);
    } catch (error) {
      alert(error.message);
    } finally {
      setUploading(false);
    }
  };

  const handleAsk = async (e) => {
    e.preventDefault();

    if (!question.trim() || loading) return;

    const currentQuestion = question.trim();

    setMessages((prev) => [
      ...prev,
      { role: "user", content: currentQuestion },
    ]);

    setQuestion("");
    setLoading(true);

    try {
      const response = await fetch(`${API_URL}/ask`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ question: currentQuestion }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Something went wrong");
      }

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: data.answer,
          references: data.references,
        },
      ]);
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Sorry, I couldn't process that question: ${error.message}`,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">H</div>
          <div>
            <h2>HiveMind</h2>
            <span>DOCUMENT INTELLIGENCE</span>
          </div>
        </div>

        <div className="sidebar-section">
          <p className="section-label">WORKSPACE</p>
          <div className="nav-item active">✦ &nbsp; Document Assistant</div>
        </div>

        <div className="sidebar-section documents">
          <p className="section-label">YOUR DOCUMENTS</p>

          {documents.length === 0 ? (
            <p className="empty-docs">No documents uploaded yet.</p>
          ) : (
            documents.map((doc, index) => (
              <div className="document-item" key={index}>
                <span>▤</span>
                <span className="document-name">{doc}</span>
              </div>
            ))
          )}
        </div>

        <div className="sidebar-bottom">
          <div className="status">
            <span className="status-dot"></span>
            Backend connected
          </div>
          <p>HiveMind AI · v1.0</p>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div>
            <h3>Document Assistant</h3>
            <p>Explore your knowledge, one question at a time.</p>
          </div>
          <div className="topbar-tag">AI POWERED</div>
        </header>

        <section className="chat-area">
          <div className="welcome">
            <div className="welcome-icon">✦</div>
            <h1>Your documents.<br />One intelligent conversation.</h1>
            <p>
              Upload your PDFs and let HiveMind find the answers hidden
              in your documents.
            </p>
          </div>

          <div className="messages">
            {messages.map((message, index) => (
              <div className={`message ${message.role}`} key={index}>
                {message.role === "assistant" && (
                  <div className="avatar">H</div>
                )}

                <div className="message-content">
                  <span className="message-author">
                    {message.role === "assistant" ? "HiveMind" : "You"}
                  </span>
                  <p>{message.content}</p>

                  {message.references?.length > 0 && (
                    <div className="references">
                      <strong>Sources</strong>
                      {message.references.map((ref, i) => (
                        <div className="reference" key={i}>
                          📄 {ref.filename} · Page {ref.page}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}

            {loading && (
              <div className="message assistant">
                <div className="avatar">H</div>
                <div className="message-content">
                  <span className="message-author">HiveMind</span>
                  <p className="typing">Thinking...</p>
                </div>
              </div>
            )}
          </div>
        </section>

        <footer className="composer-area">
          <div className="upload-panel">
            <label className="file-label">
              <span>＋</span>
              Choose PDF
              <input
                type="file"
                accept=".pdf,application/pdf"
                onChange={(e) => setFile(e.target.files[0] || null)}
              />
            </label>

            <span className="selected-file">
              {file ? file.name : "PDF files only"}
            </span>

            <button
              className="upload-button"
              onClick={handleUpload}
              disabled={!file || uploading}
            >
              {uploading ? "Uploading..." : "Upload document"}
            </button>
          </div>

          <form className="chat-input" onSubmit={handleAsk}>
            <input
              type="text"
              placeholder="Ask anything about your documents..."
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
            />
            <button type="submit" disabled={!question.trim() || loading}>
              ↑
            </button>
          </form>

          <p className="disclaimer">
            HiveMind uses your uploaded documents to generate answers.
            Always verify important information against the sources.
          </p>
        </footer>
      </main>
    </div>
  );
}

export default App;
