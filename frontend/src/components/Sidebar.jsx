
import { Link, useNavigate } from 'react-router-dom'
import { useState } from 'react'

import { useChat } from '../hooks/useChat'
import { useAuth } from '../hooks/useAuth'

function Sidebar() {
  const [isOpen, setIsOpen] = useState(false)

  const {
    conversations,
    createConversation,
    activeConversationId,
    selectConversation,
    removeConversation
  } = useChat()

  const { logout } = useAuth()
  const navigate = useNavigate()

  const handleNewChat = () => {
    const newConversationId = createConversation()

    selectConversation(newConversationId)
    navigate(`/chat?conversation=${newConversationId}`)

    setIsOpen(false)
  }

  const handleSelectChat = (id) => {
    selectConversation(id)
    navigate(`/chat?conversation=${id}`)
    setIsOpen(false)
  }

  const handleDeleteChat = async (event, id) => {
    event.stopPropagation()

    const confirmed = window.confirm(
      'Are you sure you want to delete this conversation?'
    )

    if (!confirmed) return

    const isActive =
      String(activeConversationId) === String(id)

    const success = await removeConversation(id)

    if (success && isActive) {
      navigate('/chat')
    }
  }

  const handleLogout = () => {
    logout()
    navigate('/login')
  }

  return (
    <>
      <button
        className="mobile-menu-btn"
        onClick={() => setIsOpen(!isOpen)}
        aria-label="Toggle sidebar"
      >
        ☰
      </button>

      {isOpen && (
        <div
          className="sidebar-overlay"
          onClick={() => setIsOpen(false)}
        />
      )}

      <aside className={`sidebar ${isOpen ? 'sidebar-open' : ''}`}>
        <h2 className="logo">EKA Assistant</h2>

        <button className="new-chat-btn" onClick={handleNewChat}>
          + New Chat
        </button>

        <div className="chat-history">
          <h4>Recent Chats</h4>

          {conversations.map((conversation) => (
            <div
              key={conversation.id}
              className={`chat-item-wrapper ${
                String(activeConversationId) === String(conversation.id)
                  ? 'active'
                  : ''
              }`}
            >
              <button
                className="chat-item"
                onClick={() => handleSelectChat(conversation.id)}
              >
                {conversation.title}
              </button>

              <button
                className="delete-chat-btn"
                onClick={(event) =>
                  handleDeleteChat(event, conversation.id)
                }
                aria-label={`Delete ${conversation.title}`}
                title="Delete conversation"
              >
                🗑
              </button>
            </div>
          ))}
        </div>

        <div className="sidebar-footer">
          <Link to="/documents" onClick={() => setIsOpen(false)}>
            My Documents
          </Link>

          <Link to="/settings" onClick={() => setIsOpen(false)}>
            Settings
          </Link>

          <button onClick={handleLogout}>Logout</button>
        </div>
      </aside>
    </>
  )
}

export default Sidebar
