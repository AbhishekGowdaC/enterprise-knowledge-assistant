import { useState } from 'react'
import ChatHeader from './ChatHeader'
import ChatInput from './ChatInput'
import MessageList from './MessageList'

function ChatWindow() {
  const [messages, setMessages] = useState([
    {
      id: 1,
      text: "What is the company's leave policy?",
      sender: "user"
    },
    {
      id: 2,
      text: "Employees are entitled to annual leave according to company policy.",
      sender: "assistant"
    }
  ])
  const sendMessage = (text) => {
    const newMessage = {
        id: Date.now(),
        text: text,
        sender: 'user'
    }

    setMessages((prevMessages) => [
        ...prevMessages,
        newMessage
    ])
    }

  return (
    <main className="chat-container">
      <ChatHeader />

      <section className="chat-content">
        <MessageList messages={messages} />
      </section>

      <ChatInput onSendMessage={sendMessage} />
    </main>
  )
}

export default ChatWindow