import { useState, useEffect } from 'react';
import MarkdownRenderer from '../components/MarkdownRenderer';
import type { Chapter } from '../data/chapters';

interface ChapterPageProps {
  chapter: Chapter;
}

export default function ChapterPage({ chapter }: ChapterPageProps) {
  const [content, setContent] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    setLoading(true);
    setError('');
    fetch(`/references/wiki/${chapter.file}`)
      .then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const text = await res.text();
        if (!text || text.trim().length < 10) throw new Error('Empty content');
        setContent(text);
        setLoading(false);
      })
      .catch(() => {
        setError(`第 ${chapter.id} 章内容正在努力加载或同步中，请稍后刷新重试... Chapter content is syncing.`);
        setLoading(false);
      });
  }, [chapter.file, chapter.id]);

  return (
    <>
      <h1>{chapter.title}</h1>
      <dl className="brief">
        <dt>第 {chapter.id} 章 Chapter {chapter.id}</dt>
        <dd>{chapter.subtitle}</dd>
      </dl>

      {loading && <p aria-busy="true" role="status">正在加载内容... Loading content...</p>}
      {error && (
        <aside role="alert">
          <p><b>⏳ 正在同步内容 Content Syncing</b></p>
          <p>{error}</p>
          <button className="cta" onClick={() => window.location.reload()}>重新加载</button>
        </aside>
      )}

      {!loading && !error && (
        <>
          <MarkdownRenderer content={content} chapter />
          <div className="sources">
            <p>📖 内容源自课程讲义、学术经典论文与标准深度学习参考资料。 Sourced from course lecture slides and academic references.</p>
            <p>🟢 来自资料 · 🟡 AI补充 · ⚠️ AI生成答案</p>
          </div>
        </>
      )}
    </>
  );
}
