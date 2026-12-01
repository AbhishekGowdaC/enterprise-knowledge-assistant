import { formatFileSize, statusLabel } from '../utils/documents'

function formatDate(value) {
  const date = new Date(value)

  return Number.isNaN(date.getTime())
    ? ''
    : date.toLocaleDateString(undefined, {
        year: 'numeric',
        month: 'short',
        day: 'numeric'
      })
}

function DocumentList({ documents, isLoading, onDelete, onReindex }) {
  if (isLoading) {
    return <p className="documents-empty">Loading your documents…</p>
  }

  if (documents.length === 0) {
    return (
      <p className="documents-empty">
        You haven&apos;t uploaded any documents yet. Add one above to start
        asking questions about it.
      </p>
    )
  }

  const handleDelete = (document) => {
    const confirmed = window.confirm(
      `Delete "${document.filename}"? It will no longer be searchable.`
    )

    if (confirmed) onDelete(document.id)
  }

  return (
    <ul className="document-list" aria-live="polite">
      {documents.map((document) => {
        const isProcessing = document.status === 'processing'

        return (
          <li key={document.id} className="document-item">
            <div className="document-info">
              <span className="document-name" title={document.filename}>
                {document.filename}
              </span>

              <span className="document-meta">
                {document.file_type.toUpperCase()} ·{' '}
                {formatFileSize(document.file_size)} ·{' '}
                {formatDate(document.created_at)}
              </span>

              {document.status === 'failed' && document.error_message && (
                <span className="document-error">
                  {document.error_message}
                </span>
              )}
            </div>

            <span className={`status-badge status-${document.status}`}>
              {statusLabel(document.status)}
            </span>

            <div className="document-actions">
              <button
                type="button"
                className="secondary-button"
                onClick={() => onReindex(document.id)}
                disabled={isProcessing}
              >
                Re-index
              </button>

              <button
                type="button"
                className="danger-button"
                onClick={() => handleDelete(document)}
                disabled={isProcessing}
                aria-label={`Delete ${document.filename}`}
              >
                Delete
              </button>
            </div>
          </li>
        )
      })}
    </ul>
  )
}

export default DocumentList
