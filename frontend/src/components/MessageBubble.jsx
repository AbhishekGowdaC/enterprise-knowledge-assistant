
function MessageBubble({
  text,
  sender,
  citations = [],
  isAnswerable = true
}) {
  return (
    <div className={`${sender}-message`}>
      <p>{text}</p>

      {/* Display citations for assistant messages */}
      {sender === 'assistant' && citations.length > 0 && (
        <div className="message-citations">
          <h5>Sources</h5>

          {citations.map((citation, index) => (
            <div
              className="citation-item"
              key={`${citation.source}-${citation.chunk_index}-${index}`}
            >
              <span>📄 {citation.source}</span>
              <small>
                Chunk {citation.chunk_index}
              </small>
            </div>
          ))}
        </div>
      )}

      {/* Display when the answer is not supported by documents */}
      {sender === 'assistant' && !isAnswerable && (
        <div className="answer-status">
          No supporting information found in the available documents.
        </div>
      )}
    </div>
  )
}

export default MessageBubble
