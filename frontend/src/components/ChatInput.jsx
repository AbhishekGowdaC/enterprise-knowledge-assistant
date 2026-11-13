
import { useState, useRef } from 'react'

function ChatInput({ onSendMessage, isLoading }) {
  const [input, setInput] = useState('')

  // Prevent multiple submissions before React updates
  const requestLock = useRef(false)

  const handleSend = async () => {
    const trimmedInput = input.trim()

    // Prevent empty messages and duplicate requests
    if (!trimmedInput || isLoading || requestLock.current) {
      return
    }

    // Lock immediately
    requestLock.current = true

    try {
      await onSendMessage(trimmedInput)

      setInput('')
    } catch (error) {
      console.error('Failed to send message:', error)
    } finally {
      // Release lock after request finishes
      requestLock.current = false
    }
  }

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      handleSend()
    }
  }

  return (
    <div className="chat-input-container">
      <input
        type="text"
        placeholder="Ask your question..."
        value={input}
        onChange={(event) => setInput(event.target.value)}
        onKeyDown={handleKeyDown}
        disabled={isLoading}
      />

      <button
        className="send-btn"
        onClick={handleSend}
        disabled={isLoading || !input.trim()}
      >
        {isLoading ? 'Sending...' : 'Send'}
      </button>
    </div>
  )
}

export default ChatInput
