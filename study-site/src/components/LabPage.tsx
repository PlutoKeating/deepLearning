import { useState, useEffect } from 'react';
import MarkdownRenderer from '../components/MarkdownRenderer';

interface LabPageProps {
  name: string;
  file: string;
}

export default function LabPage({ name, file }: LabPageProps) {
  const [content, setContent] = useState('');
  const [loading, setLoading] = useState(true);
  const [unavailable, setUnavailable] = useState(false);

  useEffect(() => {
    setLoading(true);
    setUnavailable(false);
    fetch(`/references/wiki/${file}`)
      .then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const text = await res.text();
        setUnavailable(!text.trim());
        setContent(text.trim() ? text : `# ${name}\n\n内容加载中... Content pending.`);
        setLoading(false);
      })
      .catch(() => {
        setUnavailable(true);
        setContent(`# ${name}\n\n实验回顾内容正在同步加载中，请稍后刷新重试... Lab content is syncing.`);
        setLoading(false);
      });
  }, [file, name]);

  if (loading) {
    return <p aria-busy="true" role="status">正在加载实验内容... Loading lab content...</p>;
  }

  return (
    <div className="lab" role={unavailable ? 'alert' : undefined}>
      <MarkdownRenderer content={content} />
      {unavailable && <button className="cta" onClick={() => window.location.reload()}>重新加载</button>}
    </div>
  );
}
