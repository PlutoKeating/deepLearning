import { BrowserRouter, Routes, Route, Navigate, useParams } from 'react-router-dom'
import { chapters, labs } from './data/chapters'
import ChapterPage from './components/ChapterPage'
import LabPage from './components/LabPage'
import { Reader } from './reader'

const groups = [
  {
    title: '章节精讲 (Chapters)',
    lessons: chapters.map(ch => ({
      path: '/chapter/' + ch.id,
      title: ch.title + ' · ' + ch.subtitle,
    })),
  },
  {
    title: '实验回顾 (Labs)',
    lessons: labs.map(lab => ({ path: '/lab/' + lab.id, title: lab.name })),
  },
]

function ChapterRoute() {
  const { id } = useParams()
  const chapter = chapters.find(ch => ch.id === parseInt(id || '1'))
  if (!chapter) return <Navigate to="/chapter/1" replace />
  if (String(chapter.id) !== id) return <Navigate to={'/chapter/' + chapter.id} replace />
  return <ChapterPage chapter={chapter} />
}

function LabRoute() {
  const { id } = useParams()
  const lab = labs.find(item => item.id === parseInt(id || '1'))
  if (!lab) return <Navigate to="/lab/1" replace />
  if (String(lab.id) !== id) return <Navigate to={'/lab/' + lab.id} replace />
  return <LabPage name={lab.name} file={lab.file} />
}

export default function App() {
  return (
    <BrowserRouter>
      <Reader
        brand="深度学习"
        groups={groups}
        shortcuts={() => [
          { path: '/chapter/1', title: '章节精讲', top: true },
          { path: '/lab/1', title: '实验回顾', top: true },
        ]}
        note={<small>SCUT · 2026 Final Exam<br />Deep Learning &amp; Computer Vision</small>}
      >
        <Routes>
          <Route path="/chapter/:id" element={<ChapterRoute />} />
          <Route path="/lab/:id" element={<LabRoute />} />
          <Route path="/lab/*" element={<Navigate to="/lab/1" replace />} />
          <Route path="*" element={<Navigate to="/chapter/1" replace />} />
        </Routes>
      </Reader>
    </BrowserRouter>
  )
}
