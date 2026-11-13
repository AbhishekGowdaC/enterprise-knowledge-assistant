
import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useAuth } from '../hooks/useAuth'
import { loginUser, getCurrentUser } from '../services/authService'

function Login() {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const { login } = useAuth()
  const navigate = useNavigate()

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')
    setLoading(true)

    let accessToken = null

    try {
      // 1. Authenticate with FastAPI
      const response = await loginUser({
        email,
        password
      })

      accessToken = response.access_token

      // 2. Temporarily store token so Axios can call /me
      localStorage.setItem('eka_token', accessToken)

      // 3. Fetch authenticated user details
      const user = await getCurrentUser()

      // 4. Update React authentication state
      login(user, accessToken)

      navigate('/chat', { replace: true })

    } catch (err) {
      if (accessToken) {
        localStorage.removeItem('eka_token')
      }

      setError(
        err.response?.data?.detail ||
        'Login failed. Please check your credentials.'
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="auth-page">
      <form className="auth-card" onSubmit={handleSubmit}>
        <h1>Welcome Back</h1>
        <p>Login to your Enterprise Knowledge Assistant</p>

        {error && <p role="alert" className="error-message">{error}</p>}

        <label>Email</label>
        <input
          type="email"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          placeholder="Enter your email"
          required
        />

        <label>Password</label>
        <input
          type="password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          placeholder="Enter your password"
          required
        />

        <button type="submit" disabled={loading}>
          {loading ? 'Logging in...' : 'Login'}
        </button>

        <p>
          Don't have an account? <Link to="/register">Register</Link>
        </p>
      </form>
    </div>
  )
}

export default Login
