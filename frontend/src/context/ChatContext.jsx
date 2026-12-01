
import {
  createContext,
  useCallback,
  useState,
  useEffect
} from 'react'

import {
  sendChatMessage,
  getConversations,
  getConversationMessages,
  deleteConversation as deleteConversationAPI
} from '../services/chatService'

import { useAuth } from '../hooks/useAuth'

export const ChatContext = createContext(null)

export function ChatProvider({ children }) {
  const { isAuthenticated, token } = useAuth()

  const [conversations, setConversations] = useState([])
  const [activeConversationId, setActiveConversationId] = useState(null)

  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState(null)
  const [failedMessage, setFailedMessage] = useState(null)

  // Load conversations belonging to the authenticated user
  const loadConversations = useCallback(async () => {
    if (!isAuthenticated || !token) return

    try {
      setError(null)

      const data = await getConversations()

      setConversations(
        data.map((conversation) => ({
          id: conversation.id,
          title: conversation.title,
          messages: []
        }))
      )
    } catch (err) {
      console.error('Failed to load conversations:', err)

      setError(
        err.response?.data?.detail ||
        'Unable to load conversations.'
      )
    }
  }, [isAuthenticated, token])

  // Load conversations after login and clear state after logout
  useEffect(() => {
    if (isAuthenticated && token) {
      setConversations([])
      setActiveConversationId(null)
      setFailedMessage(null)

      loadConversations()
    } else {
      setConversations([])
      setActiveConversationId(null)
      setFailedMessage(null)
      setError(null)
    }
  }, [isAuthenticated, token, loadConversations])

  // Create a temporary conversation
  const createConversation = useCallback(() => {
    if (!isAuthenticated) return null

    const newConversation = {
      id: `draft-${crypto.randomUUID()}`,
      title: 'New conversation',
      messages: []
    }

    setConversations((prev) => [
      newConversation,
      ...prev
    ])

    setActiveConversationId(newConversation.id)

    return newConversation.id
  }, [isAuthenticated])

  // Select a conversation
  const selectConversation = useCallback((id) => {
    setActiveConversationId(id)
    setError(null)
  }, [])

  // Load messages for a selected conversation
  const loadMessages = useCallback(async (conversationId) => {
    if (!isAuthenticated || !token) return false

    try {
      setError(null)

      const data = await getConversationMessages(conversationId)

      const messages = data.map((message) => ({
        id: message.id,
        text: message.content,
        sender: message.role === 'user' ? 'user' : 'assistant',
        citations: message.citations || [],
        isAnswerable: message.is_answerable ?? true
      }))

      setConversations((prev) =>
        prev.map((conversation) =>
          String(conversation.id) === String(conversationId)
            ? { ...conversation, messages }
            : conversation
        )
      )

      return true
    } catch (err) {
      console.error('Failed to load messages:', err)

      setError(
        err.response?.data?.detail ||
        'Unable to load conversation messages.'
      )

      return false
    }
  }, [isAuthenticated, token])

  // Delete a conversation
  const removeConversation = useCallback(async (conversationId) => {
    if (!isAuthenticated || !token) return false

    try {
      setError(null)

      await deleteConversationAPI(conversationId)

      setConversations((prev) =>
        prev.filter(
          (conversation) =>
            String(conversation.id) !== String(conversationId)
        )
      )

      if (
        String(activeConversationId) === String(conversationId)
      ) {
        setActiveConversationId(null)
      }

      if (
        String(failedMessage?.conversationId) === String(conversationId)
      ) {
        setFailedMessage(null)
      }

      return true
    } catch (err) {
      console.error('Failed to delete conversation:', err)

      setError(
        err.response?.data?.detail ||
        'Unable to delete conversation.'
      )

      return false
    }
  }, [
    activeConversationId,
    failedMessage,
    isAuthenticated,
    token
  ])

  // Send a question or retry a failed question
  const sendMessage = useCallback(async (text, isRetry = false) => {
    if (
      !isAuthenticated ||
      !token ||
      !text?.trim() ||
      isLoading
    ) {
      return
    }

    setError(null)
    setIsLoading(true)

    let currentConversationId = isRetry
      ? failedMessage?.conversationId
      : activeConversationId

    const messageText = isRetry
      ? failedMessage?.text || text
      : text

    try {
      const activeConversation = conversations.find(
        (conversation) =>
          String(conversation.id) === String(currentConversationId)
      )

      if (!activeConversation) {
        currentConversationId = `draft-${crypto.randomUUID()}`

        setConversations((prev) => [
          {
            id: currentConversationId,
            title: 'New conversation',
            messages: []
          },
          ...prev
        ])

        setActiveConversationId(currentConversationId)
      } else if (isRetry) {
        setActiveConversationId(currentConversationId)
      }

      // Add user message to the UI
      if (!isRetry) {
        const userMessage = {
          id: crypto.randomUUID(),
          text: messageText,
          sender: 'user'
        }

        setConversations((prev) =>
          prev.map((conversation) =>
            String(conversation.id) === String(currentConversationId)
              ? {
                  ...conversation,
                  messages: [
                    ...conversation.messages,
                    userMessage
                  ],
                  title:
                    conversation.title === 'New conversation'
                      ? messageText.slice(0, 40)
                      : conversation.title
                }
              : conversation
          )
        )
      }

      // Draft conversations are created by the backend
      const backendConversationId =
        String(currentConversationId).startsWith('draft-')
          ? null
          : Number(currentConversationId)

      // JWT is automatically attached by the Axios interceptor
      const response = await sendChatMessage(
        messageText,
        backendConversationId
      )

      const newConversationId = response.conversation_id

      const assistantMessage = {
        id: crypto.randomUUID(),
        text: response.answer,
        sender: 'assistant',
        citations: response.citations,
        isAnswerable: response.is_answerable
      }

      // Replace temporary conversation ID with backend ID
      setConversations((prev) => {
        const updated = prev.map((conversation) =>
          String(conversation.id) === String(currentConversationId)
            ? {
                ...conversation,
                id: newConversationId,
                messages: [
                  ...conversation.messages,
                  assistantMessage
                ]
              }
            : conversation
        )

        return updated.sort((a, b) => {
          if (a.id === newConversationId) return -1
          if (b.id === newConversationId) return 1
          return 0
        })
      })

      setActiveConversationId(newConversationId)

      setFailedMessage(null)
      setError(null)

    } catch (err) {
      console.error('Failed to send message:', err)

      setFailedMessage({
        text: messageText,
        conversationId: currentConversationId
      })

      if (err.response) {
        setError(
          err.response.data?.detail ||
          `Server error: ${err.response.status}`
        )
      } else if (err.request) {
        setError(
          'Unable to connect to the server. Please check your connection.'
        )
      } else {
        setError('Something went wrong. Please try again.')
      }

    } finally {
      setIsLoading(false)
    }
  }, [
    activeConversationId,
    conversations,
    isLoading,
    failedMessage,
    isAuthenticated,
    token
  ])

  // Get messages from the active conversation
  const getActiveMessages = useCallback(() => {
    const activeConversation = conversations.find(
      (conversation) =>
        String(conversation.id) === String(activeConversationId)
    )

    return activeConversation?.messages || []
  }, [conversations, activeConversationId])

  return (
    <ChatContext.Provider
      value={{
        conversations,
        activeConversationId,
        createConversation,
        selectConversation,
        sendMessage,
        getActiveMessages,
        loadMessages,
        loadConversations,
        removeConversation,
        isLoading,
        error,
        failedMessage
      }}
    >
      {children}
    </ChatContext.Provider>
  )
}
