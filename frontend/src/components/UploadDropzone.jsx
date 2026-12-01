import { useRef, useState } from 'react'

import { uploadDocument } from '../services/documentService'
import {
  ALLOWED_EXTENSIONS,
  MAX_FILE_SIZE_MB,
  errorMessage,
  validateFile
} from '../utils/documents'

// Drag-and-drop or click-to-choose uploader. Files are sent one at a time;
// each shows its own progress or error. Successful uploads hand the new
// document to `onUploaded`, and the list below takes over from there.
function UploadDropzone({ onUploaded }) {
  const [isDragging, setIsDragging] = useState(false)
  const [uploads, setUploads] = useState([])

  const inputRef = useRef(null)
  const nextKey = useRef(0)

  const updateUpload = (key, changes) => {
    setUploads((current) =>
      current.map((upload) =>
        upload.key === key ? { ...upload, ...changes } : upload
      )
    )
  }

  const dismissUpload = (key) => {
    setUploads((current) => current.filter((upload) => upload.key !== key))
  }

  const uploadOne = async (file) => {
    const key = nextKey.current++
    const validationError = validateFile(file)

    if (validationError) {
      setUploads((current) => [
        ...current,
        { key, name: file.name, progress: null, error: validationError }
      ])
      return
    }

    setUploads((current) => [
      ...current,
      { key, name: file.name, progress: 0, error: null }
    ])

    try {
      const document = await uploadDocument(file, (progress) =>
        updateUpload(key, { progress })
      )

      onUploaded(document)
      dismissUpload(key)
    } catch (err) {
      updateUpload(key, {
        progress: null,
        error: errorMessage(err, 'Upload failed. Please try again.')
      })
    }
  }

  const handleFiles = async (fileList) => {
    for (const file of Array.from(fileList)) {
      await uploadOne(file)
    }
  }

  const handleDrop = (event) => {
    event.preventDefault()
    setIsDragging(false)
    handleFiles(event.dataTransfer.files)
  }

  const handleChoose = (event) => {
    handleFiles(event.target.files)
    // Allow choosing the same file again after fixing a problem.
    event.target.value = ''
  }

  return (
    <section aria-label="Upload documents">
      <div
        className={`dropzone ${isDragging ? 'dropzone-active' : ''}`}
        onDragEnter={(event) => {
          event.preventDefault()
          setIsDragging(true)
        }}
        onDragOver={(event) => event.preventDefault()}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
      >
        <p className="dropzone-title">Drag and drop files here</p>
        <p className="dropzone-hint">
          {ALLOWED_EXTENSIONS.map((ext) => ext.slice(1).toUpperCase()).join(
            ', '
          )}{' '}
          · up to {MAX_FILE_SIZE_MB} MB each
        </p>

        <button
          type="button"
          className="dropzone-button"
          onClick={() => inputRef.current?.click()}
        >
          Choose files
        </button>

        <input
          ref={inputRef}
          type="file"
          multiple
          accept={ALLOWED_EXTENSIONS.join(',')}
          onChange={handleChoose}
          className="visually-hidden"
          aria-label="Choose files to upload"
          tabIndex={-1}
        />
      </div>

      {uploads.length > 0 && (
        <ul className="upload-list">
          {uploads.map((upload) => (
            <li key={upload.key} className="upload-item">
              <div className="upload-row">
                <span className="upload-name" title={upload.name}>
                  {upload.name}
                </span>

                {upload.error ? (
                  <button
                    type="button"
                    className="link-button"
                    onClick={() => dismissUpload(upload.key)}
                    aria-label={`Dismiss ${upload.name}`}
                  >
                    Dismiss
                  </button>
                ) : (
                  <span className="upload-percent">
                    {upload.progress >= 100
                      ? 'Processing…'
                      : `${upload.progress}%`}
                  </span>
                )}
              </div>

              {upload.error ? (
                <p role="alert" className="error-message upload-error">
                  {upload.error}
                </p>
              ) : (
                <progress
                  max="100"
                  value={upload.progress}
                  aria-label={`Uploading ${upload.name}`}
                />
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

export default UploadDropzone
