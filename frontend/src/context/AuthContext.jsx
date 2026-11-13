
import { createContext, useState } from 'react'

export const AuthContext = createContext(null)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(() => {
    try {
      const savedUser = localStorage.getItem('eka_user')
      return savedUser ? JSON.parse(savedUser) : null
    } catch {
      localStorage.removeItem('eka_user')
      return null
    }
  })

  const [token, setToken] = useState(
    () => localStorage.getItem('eka_token')
  )

  const login = (userData, accessToken) => {
    localStorage.setItem('eka_user', JSON.stringify(userData))
    localStorage.setItem('eka_token', accessToken)

    setUser(userData)
    setToken(accessToken)
  }

  const logout = () => {
    localStorage.removeItem('eka_user')
    localStorage.removeItem('eka_token')

    setUser(null)
    setToken(null)
  }

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        isAuthenticated: Boolean(user && token),
        login,
        logout
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}
