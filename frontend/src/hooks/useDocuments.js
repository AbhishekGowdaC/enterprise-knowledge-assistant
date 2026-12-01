import { useCallback, useEffect, useState } from 'react'

import {
  getDocuments,
  deleteDocument,
  reindexDocument
} from '../services/documentService'
import { errorMessage } from '../utils/documents'

const POLL_INTERVAL_MS = 2000

// Loads the signed-in user's documents and keeps them fresh while any are
// still being indexed.
export function useDocuments() {
  const [documents, setDocuments] = useState([])
  const [isLoading, setIsLoading] = useState(true)
  const [error, setError] = useState(null)

  // Bumped after every refresh so polling continues even when a refresh
  // fails or returns data that looks identical.
  const [refreshCount, setRefreshCount] = useState(0)

  const refresh = useCallback(async () => {
    try {
      setDocuments(await getDocuments())
      setError(null)
    } catch (err) {
      setError(errorMessage(err, 'Unable to load your documents.'))
    } finally {
      setIsLoading(false)
      setRefreshCount((count) => count + 1)
    }
  }, [])

  // Initial load. The request is started here, but state is only set after
  // it resolves, and a cancelled flag stops a late reply from updating an
  // unmounted page.
  useEffect(() => {
    let cancelled = false

    getDocuments()
      .then((data) => {
        if (!cancelled) {
          setDocuments(data)
          setError(null)
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(errorMessage(err, 'Unable to load your documents.'))
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoading(false)
          setRefreshCount((count) => count + 1)
        }
      })

    return () => {
      cancelled = true
    }
  }, [])

  const hasProcessing = documents.some(
    (document) => document.status === 'processing'
  )

  useEffect(() => {
    if (!hasProcessing) return undefined

    const timer = setTimeout(refresh, POLL_INTERVAL_MS)

    return () => clearTimeout(timer)
  }, [hasProcessing, refreshCount, refresh])

  // Show a just-uploaded document immediately; polling takes it from there.
  const addDocument = useCallback((document) => {
    setDocuments((current) => [
      document,
      ...current.filter((item) => item.id !== document.id)
    ])
  }, [])

  const removeDocument = useCallback(async (documentId) => {
    try {
      await deleteDocument(documentId)
      setDocuments((current) =>
        current.filter((document) => document.id !== documentId)
      )
      setError(null)
      return true
    } catch (err) {
      setError(errorMessage(err, 'Unable to delete the document.'))
      return false
    }
  }, [])

  const reindex = useCallback(async (documentId) => {
    try {
      const updated = await reindexDocument(documentId)
      setDocuments((current) =>
        current.map((document) =>
          document.id === updated.id ? updated : document
        )
      )
      setError(null)
      return true
    } catch (err) {
      setError(errorMessage(err, 'Unable to re-index the document.'))
      return false
    }
  }, [])

  return {
    documents,
    isLoading,
    error,
    refresh,
    addDocument,
    removeDocument,
    reindex
  }
}
