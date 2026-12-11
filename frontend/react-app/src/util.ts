import { useEffect, useState } from 'react'

/** Image types the backend accepts (see _ALLOWED_TYPES in backend/app/main.py). */
const IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp']
export const IMAGE_ACCEPT = IMAGE_TYPES.join(',')

/** First supported image in a FileList (from a file picker or a drop), or null. */
export function pickImage(files: FileList | null | undefined): File | null {
  if (!files) return null
  return Array.from(files).find(f => IMAGE_TYPES.includes(f.type)) ?? null
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${Math.round(n / 1024)} KB`
  return `${(n / 1024 / 1024).toFixed(1)} MB`
}

/** 75 -> "1:15" */
export function formatClock(totalSeconds: number): string {
  const m = Math.floor(totalSeconds / 60)
  const s = totalSeconds % 60
  return `${m}:${String(s).padStart(2, '0')}`
}

/** Turn a FastAPI error response into one readable sentence. */
export async function describeError(res: Response): Promise<string> {
  try {
    const detail = (await res.json())?.detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail) && detail.length > 0) {
      // 422 validation errors: [{ loc: ['body', 'lr'], msg: '...' }, ...]
      return detail
        .map((item: { loc?: unknown[]; msg?: string }) => {
          const field = item.loc?.[item.loc.length - 1]
          return field ? `${String(field)}: ${item.msg}` : item.msg
        })
        .join('; ')
    }
  } catch {
    // body was not JSON, fall through
  }
  return `The server answered with HTTP ${res.status}.`
}

/** Pixel size of an image URL (e.g. an object URL from a picked file). */
export function useImageSize(url: string): { w: number; h: number } | null {
  const [size, setSize] = useState<{ url: string; w: number; h: number } | null>(null)

  useEffect(() => {
    if (!url) return
    const img = new Image()
    img.onload = () => setSize({ url, w: img.naturalWidth, h: img.naturalHeight })
    img.src = url
    return () => { img.onload = null }
  }, [url])

  return size && size.url === url ? size : null
}
