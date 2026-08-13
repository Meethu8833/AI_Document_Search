/**
 * Documents the frontend knows about without asking the backend.
 *
 * The backend exposes no document-listing endpoint, so the sidebar cannot be
 * populated from the server on load — this seed list stands in for it. Once
 * a real listing endpoint exists, delete this file and have
 * `src/data/documents.js` fetch the initial list instead; nothing else changes.
 */

import { createDocument } from './documents'

/** @type {import('./documents').DocumentSummary[]} */
export const knownDocuments = [
  createDocument({
    // The one document genuinely ingested into the vector store, so this is the
    // only seed entry that returns real answers.
    id: 'b8e51a8f-eb13-4f52-bc24-d81656ddb8cd',
    filename: 'handbook.pdf',
    origin: 'known',
  }),
  createDocument({
    id: 'placeholder-employee-policy',
    filename: 'employee_policy.pdf',
    origin: 'known',
    isPlaceholder: true,
  }),
  createDocument({
    id: 'placeholder-company-rules',
    filename: 'company_rules.pdf',
    origin: 'known',
    isPlaceholder: true,
  }),
]
