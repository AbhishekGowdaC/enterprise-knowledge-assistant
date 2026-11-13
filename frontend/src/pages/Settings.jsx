import { Link } from 'react-router-dom'
import { useAuth } from '../hooks/useAuth'

function Settings() {
  const { user } = useAuth()

  return (
    <div className="settings-page">
      <header className="settings-header">
        <h1>Settings</h1>
        <Link to="/">Back to Chat</Link>
      </header>

      <section className="settings-card">
        <h2>Profile Information</h2>

        <div className="setting-item">
          <label>Name</label>
          <p>{user?.name || 'Not provided'}</p>
        </div>

        <div className="setting-item">
          <label>Email</label>
          <p>{user?.email}</p>
        </div>
      </section>

      <section className="settings-card">
        <h2>Application</h2>
        <p>Enterprise Knowledge Assistant</p>
        <p>AI-powered enterprise document assistant.</p>
      </section>
    </div>
  )
}

export default Settings