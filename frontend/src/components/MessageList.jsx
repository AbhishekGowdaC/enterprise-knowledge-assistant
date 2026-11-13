
import { useEffect, useRef } from 'react'
import MessageBubble from './MessageBubble'

function MessageList({ messages, isLoading }) {
  const bottomRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: 'smooth'
    })
  }, [messages, isLoading])

  return (
    <div className="message-list">
      {messages.length === 0 ? (
        <div className="empty-chat">
          <h3>Start a conversation</h3>
          <p>Ask a question about your company documents.</p>
        </div>
      ) : (
        messages.map((message) => (
          <MessageBubble
            key={message.id}
            text={message.text}
            sender={message.sender}
            citations={message.citations || []}
            isAnswerable={message.isAnswerable ?? true}
          />
        ))
      )}

      {isLoading && (
        <div className="assistant-message typing-indicator">
          <span></span>
          <span></span>
          <span></span>
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  )
}

export default MessageList
