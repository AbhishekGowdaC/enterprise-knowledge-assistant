import test from 'node:test'
import assert from 'node:assert/strict'

import {
  errorMessage,
  formatFileSize,
  getExtension,
  statusLabel,
  validateFile
} from './documents.js'

const MB = 1024 * 1024

test('accepts supported types regardless of case', () => {
  for (const name of ['a.pdf', 'b.DOCX', 'notes.Txt']) {
    assert.equal(validateFile({ name, size: 10 }), null, name)
  }
})

test('rejects unsupported or missing extensions', () => {
  for (const name of ['a.exe', 'archive.zip', 'noextension', 'notes.md']) {
    assert.match(validateFile({ name, size: 10 }), /PDF, DOCX and TXT/, name)
  }
})

test('rejects empty files', () => {
  assert.match(validateFile({ name: 'a.txt', size: 0 }), /empty/)
})

test('enforces the 10 MB limit exactly', () => {
  assert.equal(validateFile({ name: 'a.pdf', size: 10 * MB }), null)
  assert.match(validateFile({ name: 'a.pdf', size: 10 * MB + 1 }), /10 MB/)
})

test('extension is taken from the last dot only', () => {
  assert.equal(getExtension('report.final.PDF'), '.pdf')
  assert.equal(getExtension('.hidden'), '.hidden')
  assert.equal(getExtension(''), '')
})

test('formats file sizes', () => {
  assert.equal(formatFileSize(0), '0 B')
  assert.equal(formatFileSize(1023), '1023 B')
  assert.equal(formatFileSize(1536), '1.5 KB')
  assert.equal(formatFileSize(5 * MB), '5.0 MB')
  assert.equal(formatFileSize(-1), '')
  assert.equal(formatFileSize(undefined), '')
})

test('uses the server message when it is a string', () => {
  const error = { response: { data: { detail: 'Maximum file size is 10 MB.' } } }
  assert.equal(errorMessage(error, 'fallback'), 'Maximum file size is 10 MB.')
})

test('ignores validation-error arrays and uses the fallback', () => {
  const error = { response: { data: { detail: [{ msg: 'bad', loc: ['body'] }] } } }
  assert.equal(errorMessage(error, 'fallback'), 'fallback')
})

test('reports a connection problem when there was no response', () => {
  assert.match(errorMessage({ request: {} }, 'fallback'), /Unable to reach/)
})

test('falls back for unknown errors', () => {
  assert.equal(errorMessage(new Error('boom'), 'fallback'), 'fallback')
  assert.equal(errorMessage(undefined, 'fallback'), 'fallback')
})

test('labels every known status and passes unknown ones through', () => {
  assert.equal(statusLabel('processing'), 'Indexing…')
  assert.equal(statusLabel('indexed'), 'Ready')
  assert.equal(statusLabel('failed'), 'Failed')
  assert.equal(statusLabel('uploaded'), 'Not indexed')
  assert.equal(statusLabel('mystery'), 'mystery')
})
