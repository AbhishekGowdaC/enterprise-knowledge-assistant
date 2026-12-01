
import axios from 'axios'

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000',
  headers: {
    'Content-Type': 'application/json'
  }
})

// Automatically attach JWT to protected API requests
api.interceptors.request.use((config) => {
  const token = localStorage.getItem('eka_token')

  if (token) {
    config.headers.Authorization = `Bearer ${token}`
  }

  return config
})

// Access tokens expire. When the server rejects one, clear the session and
// send the user to the login page instead of leaving a broken screen.
// Login and register are excluded: a 401 there just means bad credentials.
api.interceptors.response.use(
  (response) => response,
  (error) => {
    const url = error.config?.url || ''
    const isCredentialRequest =
      url.startsWith('/api/v1/auth/login') ||
      url.startsWith('/api/v1/auth/register')

    if (
      error.response?.status === 401 &&
      !isCredentialRequest &&
      localStorage.getItem('eka_token')
    ) {
      localStorage.removeItem('eka_token')
      localStorage.removeItem('eka_user')

      if (window.location.pathname !== '/login') {
        window.location.assign('/login')
      }
    }

    return Promise.reject(error)
  }
)

export default api
