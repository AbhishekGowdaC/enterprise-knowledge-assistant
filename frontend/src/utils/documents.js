// Pure helpers for the documents UI. Kept free of React and the DOM so they
// can be unit tested with `npm test`.

export const ALLOWED_EXTENSIONS = ['.pdf', '.docx', '.txt']
export const MAX_FILE_SIZE_MB = 10

// Mirrors the server's limits (backend/app/core/storage.py). The server is
// still the authority; this only gives instant feedback.
const MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

export function getExtension(filename = '') {
  const dot = filename.lastIndexOf('.')

  return dot === -1 ? '' : filename.slice(dot).toLowerCase()
}

// Returns a message describing why the file cannot be uploaded, or null.
export function validateFile(file) {
  if (!ALLOWED_EXTENSIONS.includes(getExtension(file.name))) {
    return 'Only PDF, DOCX and TXT files are supported.'
  }

  if (file.size === 0) {
    return 'This file is empty.'
  }

  if (file.size > MAX_FILE_SIZE_BYTES) {
    return `This file is larger than ${MAX_FILE_SIZE_MB} MB.`
  }

  return null
}

export function formatFileSize(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return ''
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`

  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

// FastAPI returns `detail` as a string for HTTP errors but as a list of
// objects for validation errors, so only trust it when it is a string.
export function errorMessage(error, fallback) {
  const detail = error?.response?.data?.detail

  if (typeof detail === 'string' && detail) return detail

  if (error?.request && !error?.response) {
    return 'Unable to reach the server. Please check your connection.'
  }

  return fallback
}

export const STATUS_LABELS = {
  uploaded: 'Not indexed',
  processing: 'Indexing…',
  indexed: 'Ready',
  failed: 'Failed'
}

export function statusLabel(status) {
  return STATUS_LABELS[status] || status
}
