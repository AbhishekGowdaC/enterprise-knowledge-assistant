import api from './api'

// Upload a file. The server answers 202 straight away with the document in
// the "processing" state; indexing finishes in the background.
export const uploadDocument = async (file, onProgress) => {
  const formData = new FormData()
  formData.append('file', file)

  const response = await api.post('/api/v1/documents/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: (event) => {
      if (onProgress && event.total) {
        onProgress(Math.round((event.loaded * 100) / event.total))
      }
    }
  })

  return response.data
}

// The trailing slash matters: without it FastAPI answers with a redirect.
export const getDocuments = async () => {
  const response = await api.get('/api/v1/documents/')

  return response.data
}

export const deleteDocument = async (documentId) => {
  await api.delete(`/api/v1/documents/${documentId}`)
}

export const reindexDocument = async (documentId) => {
  const response = await api.post(
    `/api/v1/documents/${documentId}/reindex`
  )

  return response.data
}
