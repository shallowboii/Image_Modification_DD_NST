import { useEffect, useState } from 'react'
import { formatClock } from '../util'

interface Props {
  jobId: number
  /** Date.now() when Generate was pressed, for the elapsed clock. */
  startedAt: number
  onDone: (url: string) => void
  onError: (msg: string) => void
}

const SPINNER = ['|', '/', '-', '\\']
const REDUCED_MOTION = window.matchMedia('(prefers-reduced-motion: reduce)').matches
const TICK_MS = REDUCED_MOTION ? 1000 : 150

async function pollJob(jobId: number): Promise<{ status: string; output_path?: string }> {
  const res = await fetch(`/job/${jobId}`)
  if (!res.ok) throw new Error('Network error')
  return res.json()
}

export default function ProgressViewer({ jobId, startedAt, onDone, onError }: Props) {
  const [queued, setQueued] = useState(false)
  const [now, setNow] = useState(startedAt)

  // Clock and spinner
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), TICK_MS)
    return () => clearInterval(id)
  }, [])

  // Job polling
  useEffect(() => {
    let cancelled = false

    async function tick() {
      try {
        const data = await pollJob(jobId)
        if (cancelled) return

        if (data.status === 'pending') {
          setQueued(true)
        } else if (data.status === 'running') {
          setQueued(false)
        } else if (data.status === 'done' && data.output_path) {
          // output_path is stored as a relative path from the results dir,
          // e.g. "42/abc123_image.jpg" → served at /results/42/abc123_image.jpg
          const relPath = data.output_path.replace(/\\/g, '/')
          onDone(`/results/${relPath}`)
          return
        } else if (data.status === 'failed') {
          onError('The job failed on the server. The backend log has the details.')
          return
        }
      } catch {
        if (!cancelled) onError('Lost connection to the backend while the job was running.')
        return
      }

      if (!cancelled) {
        id = window.setTimeout(tick, 3000)
      }
    }

    // Fire immediately, then every 3 s
    let id = window.setTimeout(tick, 0)

    return () => {
      cancelled = true
      clearTimeout(id)
    }
  }, [jobId, onDone, onError])

  const elapsed = Math.max(0, Math.floor((now - startedAt) / 1000))
  const frame = REDUCED_MOTION ? '*' : SPINNER[Math.floor(now / TICK_MS) % SPINNER.length]

  return (
    <div className="status-line">
      <span className="spinner" aria-hidden="true">{frame}</span>
      <span role="status">
        <span className="status-state">{queued ? 'queued' : 'running'}</span>
        {' '}job {jobId}.{' '}
        <span className="dim">
          {queued ? 'Waiting for the previous job to finish.' : 'This can take a few minutes.'}
        </span>
      </span>
      <span className="status-end">{formatClock(elapsed)}</span>
    </div>
  )
}
