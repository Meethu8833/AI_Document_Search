/**
 * Client-side checks for the authentication forms.
 *
 * These exist to catch obvious mistakes before a round trip — an empty field, a
 * typo'd confirmation — and nothing more. The backend remains the authority:
 * it re-validates everything, and its password rules are not mirrored here,
 * because guessing them would mean rejecting passwords the server would have
 * accepted (and silently drifting the day they change).
 */

/**
 * Deliberately permissive: something before an `@`, something after it, and a
 * dot in the domain. Addresses are far stranger than any practical pattern
 * admits, so the only real check is whether the backend can deliver to it —
 * this just catches the missing `@`.
 */
const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/

/**
 * @param {string} email Raw input; trimmed before checking.
 * @returns {string|null} User-facing message, or `null` when acceptable.
 */
export function validateEmail(email) {
  const trimmed = email.trim()
  if (trimmed === '') return 'Enter your email address.'
  if (!EMAIL_PATTERN.test(trimmed)) return 'Enter a valid email address.'
  return null
}

/**
 * Presence only — length and complexity are the backend's to enforce.
 *
 * The password is not trimmed: leading and trailing spaces are legitimate
 * characters in a password and removing them would silently change it. A value
 * that is *only* whitespace is still refused, since that is a mistake rather
 * than a choice.
 *
 * @param {string} password
 * @returns {string|null}
 */
export function validatePassword(password) {
  if (password.trim() === '') return 'Enter your password.'
  return null
}

/**
 * @param {string} password
 * @param {string} confirmation
 * @returns {string|null}
 */
export function validateConfirmation(password, confirmation) {
  if (confirmation === '') return 'Re-enter your password.'
  if (password !== confirmation) return 'Passwords do not match.'
  return null
}
