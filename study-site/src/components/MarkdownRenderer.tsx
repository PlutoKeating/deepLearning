import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import { Table } from '../reader'

interface MarkdownRendererProps {
  content: string
  chapter?: boolean
}

export default function MarkdownRenderer({ content, chapter }: MarkdownRendererProps) {
  return (
    <div className="lesson prose-content">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[[rehypeKatex, { throwOnError: false, strict: false }]]}
        components={{
          h1: ({ children }) => chapter ? <small className="guide">{children}</small> : <h1>{children}</h1>,
          table: Table,
          a: ({ href, children }) => (
            <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>
          ),
          img: ({ src, alt }) => <img src={src} alt={alt || ''} loading="lazy" />,
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  )
}
