
import api from './api'

// Send a question to the RAG backend
export const sendChatMessage = async (question, conversationId = null) => {
  const response = await api.post('/api/v1/chat', {
    question,
    conversation_id: conversationId
  })

  return response.data
}

// Fetch all conversations
export const getConversations = async () => {
  const response = await api.get('/api/v1/conversations')

  return response.data
}

// Fetch messages for a conversation
export const getConversationMessages = async (conversationId) => {
  const response = await api.get(
    `/api/v1/conversations/${conversationId}/messages`
  )

  return response.data
}

export const testBackend = async () => {
  const response = await api.get('/health')
  return response.data
}

// Delete a conversation
export const deleteConversation = async (conversationId) => {
  const response = await api.delete(
    `/api/v1/conversations/${conversationId}`
  )

  return response.data
}