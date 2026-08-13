import Markdown from 'react-markdown'

/**
 * Renders an answer as light markdown.
 *
 * Models routinely reply with paragraphs, bullet lists and bold runs; rendering
 * them keeps the answer readable instead of showing raw syntax. Only inline
 * elements and simple blocks are styled — no images or raw HTML pass through,
 * since `react-markdown` disables HTML by default.
 */
const components = {
  p: (props) => <p className="mb-4 last:mb-0" {...props} />,
  ul: (props) => (
    <ul className="mb-4 list-disc space-y-1.5 pl-5 last:mb-0 marker:text-slate-400" {...props} />
  ),
  ol: (props) => (
    <ol
      className="mb-4 list-decimal space-y-1.5 pl-5 last:mb-0 marker:text-slate-400"
      {...props}
    />
  ),
  li: (props) => <li className="pl-1" {...props} />,
  strong: (props) => (
    <strong className="font-semibold text-slate-900" {...props} />
  ),
  em: (props) => <em className="italic" {...props} />,
  h1: (props) => (
    <h4
      className="mt-5 mb-2 text-base font-semibold text-slate-900 first:mt-0"
      {...props}
    />
  ),
  h2: (props) => (
    <h4
      className="mt-5 mb-2 text-base font-semibold text-slate-900 first:mt-0"
      {...props}
    />
  ),
  h3: (props) => (
    <h4
      className="mt-4 mb-1.5 text-[15px] font-semibold text-slate-900 first:mt-0"
      {...props}
    />
  ),
  blockquote: (props) => (
    <blockquote
      className="mb-4 border-l-2 border-slate-200 pl-3.5 text-slate-600 last:mb-0"
      {...props}
    />
  ),
  code: (props) => (
    <code
      className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[0.85em] break-anywhere text-slate-800"
      {...props}
    />
  ),
  pre: (props) => (
    <pre
      className="mb-4 overflow-x-auto rounded-xl bg-slate-900 p-3.5 text-xs leading-relaxed text-slate-100 last:mb-0 [&_code]:bg-transparent [&_code]:p-0 [&_code]:text-inherit"
      {...props}
    />
  ),
  a: (props) => (
    <a
      className="font-medium text-indigo-600 underline decoration-indigo-300 underline-offset-2 break-anywhere hover:text-indigo-700 hover:decoration-indigo-500"
      target="_blank"
      rel="noreferrer noopener"
      {...props}
    />
  ),
  hr: () => <hr className="my-5 border-slate-200" />,
}

export default function MarkdownAnswer({ children }) {
  return <Markdown components={components}>{children}</Markdown>
}
