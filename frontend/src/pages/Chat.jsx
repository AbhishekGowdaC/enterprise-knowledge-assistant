
import { useEffect, useRef } from 'react'
import { useSearchParams } from 'react-router-dom'

import Sidebar from '../components/Sidebar'
import ChatHeader from '../components/ChatHeader'
import ChatInput from '../components/ChatInput'
import MessageList from '../components/MessageList'

import { useChat } from '../hooks/useChat'

function Chat() {
  const {
    conversations,
    activeConversationId,
    sendMessage,
    getActiveMessages,
    selectConversation,
    loadMessages,
    isLoading,
    error,
    failedMessage
  } = useChat()

  const [searchParams] = useSearchParams()
  const conversationId = searchParams.get('conversation')

  const loadedConversations = useRef(new Set())

  useEffect(() => {
    if (!conversationId) return

    const conversation = conversations.find(
      (item) => String(item.id) === String(conversationId)
    )

    if (!conversation) return

    if (String(activeConversationId) !== String(conversation.id)) {
      selectConversation(conversation.id)
    }

    const id = String(conversation.id)
    const isDraft = id.startsWith('draft-')

    if (!isDraft && !loadedConversations.current.has(id)) {
      const fetchMessages = async () => {
        const success = await loadMessages(conversation.id)

        if (success) {
          loadedConversations.current.add(id)
        }
      }

      fetchMessages()
    }
  }, [
    conversationId,
    conversations,
    activeConversationId,
    selectConversation,
    loadMessages
  ])

  const messages = getActiveMessages()

  return (
    <div className="app-container">
      <Sidebar />

      <main className="chat-container">
        <ChatHeader />

        <section className="chat-content">

          {/* Error message and Retry button */}
          {error && (
            <div className="error-message">
              <span>{error}</span>

              {failedMessage && (
                <button
                  onClick={() =>
                    sendMessage(failedMessage.text, true)
                  }
                  disabled={isLoading}
                >
                  {isLoading ? 'Retrying...' : 'Retry'}
                </button>
              )}
            </div>
          )}

          {/* Chat messages */}
          <MessageList
            messages={messages}
            isLoading={isLoading}
          />

        </section>

        {/* Chat input */}
        <ChatInput
          onSendMessage={sendMessage}
          isLoading={isLoading}
        />
      </main>
    </div>
  )
}

export default Chat
