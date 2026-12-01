import { Link } from 'react-router-dom'

import Sidebar from '../components/Sidebar'
import UploadDropzone from '../components/UploadDropzone'
import DocumentList from '../components/DocumentList'

import { useDocuments } from '../hooks/useDocuments'

function Documents() {
  const {
    documents,
    isLoading,
    error,
    addDocument,
    removeDocument,
    reindex
  } = useDocuments()

  return (
    <div className="app-container">
      <Sidebar />

      <main className="chat-container">
        <header className="chat-header">
          <div>
            <h2>My Documents</h2>
            <p>
              Upload documents to ask questions about them. Your uploads are
              private to you; company-wide documents are searchable by
              everyone.
            </p>
          </div>
        </header>

        <section className="chat-content">
          <div className="documents-page">
            <UploadDropzone onUploaded={addDocument} />

            {error && (
              <p role="alert" className="error-message documents-error">
                {error}
              </p>
            )}

            <h3 className="documents-heading">Your documents</h3>

            <DocumentList
              documents={documents}
              isLoading={isLoading}
              onDelete={removeDocument}
              onReindex={reindex}
            />

            <p className="documents-footer">
              <Link to="/chat">Back to chat</Link>
            </p>
          </div>
        </section>
      </main>
    </div>
  )
}

export default Documents
