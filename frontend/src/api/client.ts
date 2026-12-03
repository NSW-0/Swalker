// Typed calls to the Swalker backend (backend/app/api). In development Vite proxies /api to
// http://localhost:8000, see vite.config.ts.

export const FEATURE_DIM = 4096

export interface Suspect {
  personId: string
  distance: number
  // Relative between the suspects shown (they add up to 100). Not a probability.
  confidence: number
  clipCount: number // how many clips this person has in the Archive
  matchedClip: string // which of them was closest (its file name)
  thumbnailUrl: string | null
  silhouetteUrls: string[] // of that closest clip
}

export interface VerdictResult {
  caseId: string
  queryId: string
  clipName: string
  framesTotal: number
  framesWithPerson: number
  framesUsed: number
  gallerySize: number
  threshold: number
  thresholdCalibrated: boolean
  isMatch: boolean
  suspects: Suspect[] // closest first, at most 3
  querySilhouettes: string[] // PNG data URLs
}

// Identify runs as a job on the server; the Verdict page polls its status (HANDOFF §7.3).
export type JobStage = 'queued' | 'detecting' | 'silhouettes' | 'embedding' | 'searching' | 'done' | 'error'

export interface JobStatus {
  jobId: string
  status: JobStage
  progress: number // 0..1 over the whole investigation
  result?: VerdictResult
  error?: { error: string; message: string }
}

// Filming with the phone: the PC opens a session, the phone (routes/Film.tsx) sends the clip to it.
export interface CaptureSession {
  captureId: string
  status: 'waiting' | 'connected' | 'recording' | 'received'
  clipName: string | null
  jobId: string | null // the identify job, once the clip is in
}

export interface NewCaptureSession extends CaptureSession {
  phoneUrl: string // what the QR code holds
  phoneServerUp: boolean // whether `npm run phone` is running
}

// Where the walker is in a preview picture: x1, y1, x2, y2 as fractions of its width and height.
export type WalkerBox = [number, number, number, number]

// A person in the Archive. videoPath, the vector fields and the thumbnail are their first clip's.
export interface CaseFile {
  personId: string
  videoPath: string
  addedAt: string
  clipCount: number
  vectorPreview: number[]
  l2Norm: number
  featureDim: number
  thumbnailUrl: string | null
}

// One clip of a person: its own gait signature and silhouettes.
export interface ClipInfo {
  clipId: string
  videoPath: string
  addedAt: string
  vectorPreview: number[]
  l2Norm: number
  featureDim: number
  silhouetteUrls: string[]
}

export interface CaseFileDetail extends CaseFile {
  silhouetteUrls: string[]
  clips: ClipInfo[]
}

export interface Health {
  modelLoaded: boolean
  loadError: string | null
  device: string
  gallerySize: number
  galleryCompatible: boolean
  threshold: number
  thresholdCalibrated: boolean
  maxUploadMb: number
  videoExtensions: string[]
}

// What the UI says for each backend error code. Anything else falls back to the server's message.
const FRIENDLY: Record<string, string> = {
  no_person: 'No one walks through this clip. Try a video where the whole body is in view.',
  too_few_frames: 'The walker is only on screen for a moment. Use a clip with a few seconds of walking.',
  unreadable_video: "This file couldn't be opened as a video.",
  unsupported_type: "That file type isn't a video we can read.",
  file_too_large: 'That video is too large.',
  model_not_loaded: "The detective isn't in yet: the model hasn't loaded on the server.",
  gallery_incompatible: 'The Archive was built with different settings and has to be rebuilt.',
  query_expired: 'This investigation has gone cold. Investigate the clip again to save it.',
  name_taken: 'A case file with this name already exists.',
  last_clip: 'This is their only clip. Delete the case file instead.',
  job_not_found: 'This investigation was lost (the server may have restarted). Investigate the clip again.',
  capture_expired: 'This filming session has ended. Scan a new QR code from the Crime Scene.',
  already_sent: 'This session already has its clip. Scan a new QR code to film again.',
  no_network: "This computer isn't on a Wi-Fi network, so the phone can't reach it.",
  server_error: 'Something went wrong on the server while investigating this clip.',
  network: "Can't reach the Swalker server. Is the backend running?",
}

export class ApiError extends Error {
  readonly code: string
  readonly status: number

  constructor(code: string, message: string, status: number) {
    super(FRIENDLY[code] ?? message)
    this.code = code
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(path, init)
  } catch {
    throw new ApiError('network', 'Network error', 0)
  }
  const body = await res.json().catch(() => null)
  if (!res.ok) {
    throw new ApiError(body?.error ?? 'server_error', body?.message ?? `Server error (${res.status})`, res.status)
  }
  return body as T
}

function videoForm(video: File, extra: Record<string, string> = {}) {
  const form = new FormData()
  for (const [k, v] of Object.entries(extra)) form.append(k, v)
  form.append('video', video)
  return form
}

export const api = {
  health: () => request<Health>('/api/health'),
  // Closes the website and its terminal windows. The header keeps other websites from doing it.
  shutDown: () => request<{ status: string }>('/api/shutdown', { method: 'POST', headers: { 'X-Swalker': 'shutdown' } }),
  gallery: () => request<{ entries: CaseFile[]; compatible: boolean }>('/api/gallery'),
  caseFile: (personId: string) => request<CaseFileDetail>(`/api/gallery/${encodeURIComponent(personId)}`),
  startIdentify: (video: File) =>
    request<{ jobId: string; status: JobStage }>('/api/identify', { method: 'POST', body: videoForm(video) }),
  identifyStatus: (jobId: string) => request<JobStatus>(`/api/identify/${encodeURIComponent(jobId)}/status`),
  openCapture: () => request<NewCaptureSession>('/api/capture', { method: 'POST' }),
  captureStatus: (id: string) => request<CaptureSession>(`/api/capture/${encodeURIComponent(id)}`),
  closeCapture: (id: string) => request<null>(`/api/capture/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  // The phone's calls: the only three vite.phone.config.ts passes on.
  tellCapture: (id: string, status: 'connected' | 'recording') =>
    request<{ status: CaptureSession['status'] }>(`/api/capture/${encodeURIComponent(id)}/status`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status }),
    }),
  findWalker: (id: string, picture: Blob) => {
    const form = new FormData()
    form.append('frame', picture, 'frame.jpg')
    return request<{ box: WalkerBox | null }>(`/api/capture/${encodeURIComponent(id)}/frame`, { method: 'POST', body: form })
  },
  sendClip: (id: string, video: File) =>
    request<{ status: CaptureSession['status'] }>(`/api/capture/${encodeURIComponent(id)}/video`, {
      method: 'POST',
      body: videoForm(video),
    }),
  saveQuery: (name: string, queryId: string) =>
    request<CaseFileDetail>('/api/gallery', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, queryId }),
    }),
  addFromVideo: (name: string, video: File) =>
    request<CaseFileDetail>('/api/gallery/from-video', { method: 'POST', body: videoForm(video, { name }) }),
  renameCaseFile: (personId: string, name: string) =>
    request<CaseFileDetail>(`/api/gallery/${encodeURIComponent(personId)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    }),
  deleteCaseFile: (personId: string) =>
    request<null>(`/api/gallery/${encodeURIComponent(personId)}`, { method: 'DELETE' }),
  // More clips of someone already in the Archive (another day, a bag, a coat).
  addClipFromQuery: (personId: string, queryId: string) =>
    request<CaseFileDetail>(`/api/gallery/${encodeURIComponent(personId)}/clips`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ queryId }),
    }),
  addClipFromVideo: (personId: string, video: File) =>
    request<CaseFileDetail>(`/api/gallery/${encodeURIComponent(personId)}/clips/from-video`, {
      method: 'POST',
      body: videoForm(video),
    }),
  removeClip: (personId: string, clipId: string) =>
    request<CaseFileDetail>(`/api/gallery/${encodeURIComponent(personId)}/clips/${encodeURIComponent(clipId)}`, {
      method: 'DELETE',
    }),
}

// Same limits the backend enforces; used to warn before uploading.
export const DEFAULT_LIMITS = { maxUploadMb: 100, videoExtensions: ['.mp4', '.mov', '.avi', '.mkv', '.webm'] }

export function checkVideo(file: File, limits = DEFAULT_LIMITS): string | null {
  const dot = file.name.lastIndexOf('.')
  const ext = dot >= 0 ? file.name.slice(dot).toLowerCase() : ''
  if (!limits.videoExtensions.includes(ext)) {
    return `${file.name} isn't a supported video (${limits.videoExtensions.join(', ')}).`
  }
  if (file.size > limits.maxUploadMb * 1024 * 1024) {
    return `${file.name} is larger than ${limits.maxUploadMb} MB.`
  }
  return null
}

export function formatSize(bytes: number) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

// The distance scale runs from 0 (identical) to scaleEnd: at least twice the match line, and far
// enough that every suspect fits. Real clips often land at 10-20, well past twice the line, and
// a fixed end would pile them all up against it.
export function scaleEnd(threshold: number, distances: number[]) {
  return Math.max(2 * threshold, Math.ceil(Math.max(0, ...distances) * 1.1))
}

// Where a distance sits on that scale, 0..1.
export function scalePosition(distance: number, end: number) {
  return Math.max(0, Math.min(1, distance / end))
}
